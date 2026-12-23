"""The reranker's loss, metric and set model (scripts/train_rerank.py). No model download."""

import importlib.util
import math
from argparse import Namespace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_spec = importlib.util.spec_from_file_location(
    "train_rerank", Path(__file__).resolve().parents[1] / "scripts" / "train_rerank.py")
tr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tr)


def _args(unknown="mask"):
    return Namespace(unknown=unknown, soft_weight=0.3, soft_tau=1.0)


def test_masked_icons_get_no_gradient():
    s = torch.randn(2, 5, requires_grad=True)
    g = torch.tensor([[3., 0., -1., 1., -1.], [2., -1., 0., -1., -1.]])
    valid = torch.tensor([[True] * 5, [True, True, True, True, False]])
    ln, bce = tr.list_loss(s, g, valid, None, _args())
    (ln + bce).backward()
    unknown = (g < 0)
    assert torch.all(s.grad[unknown] == 0)
    assert torch.all(s.grad[~unknown & valid] != 0)


def test_soft_targets_reach_unknown_icons_but_not_padding():
    s = torch.randn(1, 4, requires_grad=True)
    g = torch.tensor([[3., -1., 0., -1.]])
    valid = torch.tensor([[True, True, True, False]])
    soft = torch.tensor([[10., 9., 1., 0.]])
    ln, _ = tr.list_loss(s, g, valid, soft, _args("soft"))
    ln.backward()
    assert s.grad[0, 1] != 0 and s.grad[0, 3] == 0


def test_listnet_prefers_the_graded_order():
    g = torch.tensor([[3., 2., 0.]])
    valid = torch.ones(1, 3, dtype=torch.bool)
    good, _ = tr.list_loss(torch.tensor([[5., 3., 0.]]), g, valid, None, _args())
    bad, _ = tr.list_loss(torch.tensor([[0., 3., 5.]]), g, valid, None, _args())
    assert good < bad


def test_ndcg5():
    assert tr.ndcg5([1, 2, 3], {1: 3, 2: 2}) == (1.0, 1)
    v, hit = tr.ndcg5([3, 1, 2], {1: 3, 2: 2})
    ideal = 3 + 2 / math.log2(3)
    assert hit == 0 and v == pytest.approx((3 / math.log2(3) + 2 / 2) / ideal)
    assert tr.ndcg5([5], {}) == (0.0, 0)


def _lists(n, k=6, d=8, seed=0):
    gen = torch.Generator().manual_seed(seed)
    qt = torch.nn.functional.normalize(torch.randn(n, d, generator=gen), dim=-1)
    E = torch.nn.functional.normalize(torch.randn(n, k, d, generator=gen), dim=-1)
    st = (E * qt[:, None]).sum(-1)
    s = torch.stack([st, st, st], -1)
    g = torch.randint(0, 4, (n, k), generator=gen).float()
    return qt, qt.clone(), E, s, torch.ones(n, k, dtype=torch.bool), g


def test_untrained_set_model_ranks_as_the_first_stage():
    qt, qp, E, s, valid, _ = _lists(4)
    for attend in (True, False):
        m = tr.SetReranker(8, hidden=16, layers=1, heads=2, attend=attend, k=6).eval()
        out = m(qt, qp, E, s, valid)
        assert torch.allclose(out, 20.0 * s[..., 2], atol=1e-6)


@pytest.mark.parametrize("attend", [True, False])
def test_set_model_fits_a_few_lists(attend):
    torch.manual_seed(0)
    qt, qp, E, s, valid, g = _lists(8)
    m = tr.SetReranker(8, hidden=32, layers=1, heads=2, attend=attend, k=6, dropout=0.0)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first, _ = tr.list_loss(m(qt, qp, E, s, valid), g, valid, None, _args())
    for _ in range(300):
        ln, _ = tr.list_loss(m(qt, qp, E, s, valid), g, valid, None, _args())
        opt.zero_grad()
        ln.backward()
        opt.step()
    assert ln.item() < 0.8 * first.item()


def test_group_keeps_a_best_icon_and_only_known_ones_when_masking():
    L = {"cands": list(range(20)), "grades": [-1.0] * 10 + [0.0] * 7 + [1.0, 3.0, 2.0],
         "soft": [float(i) for i in range(20)], "zsoft": [i / 10 for i in range(20)]}
    import random
    for seed in range(20):
        g = tr.group(L, Namespace(group=8, unknown="mask"), random.Random(seed))
        assert len(g["cands"]) == 8 and 18 in g["cands"]
        assert all(x >= 0 for x in g["grades"])
        assert all(L["grades"][c] == x for c, x in zip(g["cands"], g["grades"]))
        assert all(L["zsoft"][c] == z for c, z in zip(g["cands"], g["zsoft"]))
    g = tr.group(L, Namespace(group=8, unknown="soft"), random.Random(0))
    assert len(g["cands"]) == 8 and 18 in g["cands"]
    short = {"cands": [1, 2], "grades": [3.0, 0.0], "soft": [1.0, 0.0]}
    assert tr.group(short, Namespace(group=8, unknown="mask"), random.Random(0)) == short
    none = {"cands": [1, 2, 3], "grades": [-1.0] * 3, "soft": [0.0] * 3, "zsoft": [0.0] * 3}
    assert len(tr.group(none, Namespace(group=8, unknown="mask"), random.Random(0))["cands"]) == 2


# --- session G: residual training, out-of-fold vectors ------------------------------------

def test_residual_beta_gets_a_gradient_and_starts_as_the_first_stage():
    """score = CE + β · z(first stage): with the CE at zero, the loss is ListNet of the first
    stage's z-scores, and β learns from it."""
    g = torch.tensor([[3., 0., 1., 0.]])
    valid = torch.ones(1, 4, dtype=torch.bool)
    zs = torch.tensor([[1.5, -1.0, 0.3, -0.8]])
    ce = torch.zeros(1, 4, requires_grad=True)
    beta = torch.nn.Parameter(torch.tensor(1.0))
    ln, _ = tr.list_loss(ce + beta * zs, g, valid, None, _args())
    ref, _ = tr.list_loss(zs, g, valid, None, _args())
    assert torch.allclose(ln, ref)
    ln.backward()
    assert beta.grad is not None and beta.grad.item() != 0 and torch.all(ce.grad != 0)


def test_fold_keeps_every_form_of_a_task_together_and_matches_train_f1():
    spec = importlib.util.spec_from_file_location(
        "train_f1", Path(__file__).resolve().parents[1] / "scripts" / "train_f1.py")
    f1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f1)
    rows = [{"task_id": f"t{i}"} for i in range(400)]
    folds = [tr.fold_of(q) for q in rows]
    assert folds == [f1.fold_of(q) for q in rows]
    assert 150 < folds.count("A") < 250 and set(folds) == {"A", "B"}
    for q in rows[:50]:   # a rewrite / minimal pair / translation follows its source task
        assert tr.fold_of({"task_id": "para-x-" + q["task_id"], "orig_task_id": q["task_id"]}) == tr.fold_of(q)
        assert tr.fold_of({"task_id": q["task_id"], "orig_task_id": None}) == tr.fold_of(q)


def test_set_data_reads_each_rows_own_icon_matrix():
    """Out-of-fold vectors: row 7 comes from model 1, so its candidates and their vectors are
    model 1's (whose icon 2 is the query's closest), not model 0's."""
    d, n = 4, 30
    gen = torch.Generator().manual_seed(0)
    I0 = torch.nn.functional.normalize(torch.randn(n, d, generator=gen), dim=-1)
    I1 = torch.nn.functional.normalize(torch.randn(n, d, generator=gen), dim=-1)
    q = torch.nn.functional.normalize(torch.randn(2, d, generator=gen), dim=-1)
    I1[2] = q[1]                                   # model 1's best icon for row 7
    vec = {"rows": [5, 7], "qt": q.numpy(), "qp": q.numpy(),
           "icons": torch.stack([I0, I1]).numpy(), "which": [0, 1]}

    class _Lists:
        @staticmethod
        def known(q):
            return {}

    data = tr.SetData(_Lists(), vec, "cpu")
    qt, qp, E, s, valid, g, cands = data.batch([{"_i": 5}, {"_i": 7}])
    assert cands[1, 0].item() == 2
    assert torch.allclose(E[1], I1[cands[1]]) and torch.allclose(E[0], I0[cands[0]])
    assert torch.allclose(s[1, 0, 2], torch.tensor(1.0), atol=1e-5)
    one = tr.SetData(_Lists(), {"rows": [5], "qt": q[:1].numpy(), "qp": q[:1].numpy(), "icons": I0.numpy()}, "cpu")
    assert torch.equal(one.batch([{"_i": 5}])[6], cands[:1])


# --- session H2: every exit leaves a record; fp16 failures ---------------------------------

def _loop_args(**kw):
    a = dict(max_steps=0, epochs=1, evals_per_epoch=2, patience=10, max_minutes=0, bce_weight=0.0,
             smoke=False, kind="ce")
    a.update(kw)
    return Namespace(**a)


def _toy_loop(tmp_path, nan_from=None, term_at=None, steps=400, scorer=None):
    """_loop over a one-parameter model: losses turn nan from step `nan_from`; SIGTERM
    reaches the process at step `term_at`."""
    import json
    import os
    import signal
    p = torch.nn.Parameter(torch.tensor(1.0))
    opt = torch.optim.AdamW([p], lr=1e-2)
    calls = {"n": 0}
    evals = iter([0.30, 0.40, 0.35, 0.20, 0.20])

    def step_fn(epoch, b):
        calls["n"] += 1
        if term_at is not None and calls["n"] == term_at:
            os.kill(os.getpid(), signal.SIGTERM)
        ln = (p - 2) ** 2
        if nan_from is not None and calls["n"] >= nan_from:
            ln = ln * float("nan")
        return ln, ln * 0, torch.tensor([3.0, -5.0])

    def eval_fn():
        v = next(evals, 0.1)
        return {"all": {"ndcg5": v, "hit1": v}}

    def save_fn(path, st, m):
        path.mkdir(parents=True, exist_ok=True)
        (path / "m.json").write_text(json.dumps(m))

    return lambda: tr._loop("RR@toy", _loop_args(), tmp_path, 10, steps, step_fn, eval_fn, save_fn,
                            [p], opt, "cpu", scorer=scorer)


def test_a_diverged_run_writes_failed_json_and_keeps_best(tmp_path):
    import json
    # evaluations at steps 200 (0.40, saved) and ... nan from call 300: 201 finite steps in
    # the last 200 window until 51 nan accumulate
    with pytest.raises(tr.Diverged):
        tr._guarded("RR@toy", tmp_path, _toy_loop(tmp_path, nan_from=300))
    f = json.loads((tmp_path / "failed.json").read_text())
    assert f["status"] == "failed" and f["reason"].startswith("Diverged")
    assert f["nan_steps"] == 51 and f["has_best_checkpoint"]
    assert f["best"]["all"]["ndcg5"] == 0.40 and (tmp_path / "best" / "m.json").exists()
    assert not (tmp_path / "done.json").exists()


def test_scattered_non_finite_losses_do_not_stop_a_run(tmp_path):
    """Session H's rule counted 50 in all; now it is more than 50 in the last 200 steps."""
    p = torch.nn.Parameter(torch.tensor(1.0))
    opt = torch.optim.AdamW([p], lr=1e-2)
    n = {"i": 0}

    def step_fn(epoch, b):
        n["i"] += 1
        ln = (p - 2) ** 2
        return (ln * float("nan") if n["i"] % 5 == 0 else ln), ln * 0

    tr._loop("RR@toy", _loop_args(), tmp_path, 10, 600, step_fn,
             lambda: {"all": {"ndcg5": 0.1, "hit1": 0.1}},
             lambda path, st, m: path.mkdir(parents=True, exist_ok=True), [p], opt, "cpu")
    import json
    d = json.loads((tmp_path / "done.json").read_text())
    assert d["nan_steps"] > 100 and d["steps"] == 600


def test_sigterm_writes_failed_json(tmp_path):
    import json
    import signal
    old = signal.signal(signal.SIGTERM, tr._on_sigterm)
    try:
        with pytest.raises(tr.Terminated):
            tr._guarded("RR@toy", tmp_path, _toy_loop(tmp_path, term_at=250))
    finally:
        signal.signal(signal.SIGTERM, old)
    f = json.loads((tmp_path / "failed.json").read_text())
    assert f["reason"].startswith("Terminated") and f["best"]["all"]["ndcg5"] == 0.40


def test_zero_bce_weight_ignores_a_non_finite_bce(tmp_path):
    p = torch.nn.Parameter(torch.tensor(1.0))
    opt = torch.optim.AdamW([p], lr=1e-2)
    tr._loop("RR@toy", _loop_args(bce_weight=0.0), tmp_path, 10, 50,
             lambda e, b: ((p - 2) ** 2, torch.tensor(float("nan"))),
             lambda: {"all": {"ndcg5": 0.1, "hit1": 0.1}},
             lambda path, st, m: path.mkdir(parents=True, exist_ok=True), [p], opt, "cpu")
    import json
    assert json.loads((tmp_path / "done.json").read_text())["nan_steps"] == 0


def _bare_scorer(fail):
    """A PairScorer without a model: its fp16 path returns inf while `fail` says so."""
    sc = tr.PairScorer.__new__(tr.PairScorer)
    sc.amp, sc.retries = True, 0
    import collections
    sc.recent = collections.deque(maxlen=200)
    sc.calls = []

    def _score(texts, icons, amp):
        sc.calls.append(amp)
        v = torch.ones(len(texts))
        return v * float("inf") if amp and fail["now"] else v
    sc._score = _score
    return sc


def test_a_batch_that_overflows_fp16_is_scored_again_in_fp32():
    fail = {"now": True}
    sc = _bare_scorer(fail)
    s = sc(["a", "b"], [0, 1])
    assert torch.isfinite(s).all() and sc.calls == [True, False] and sc.retries == 1
    fail["now"] = False
    sc(["a"], [0])
    assert sc.retries == 1 and list(sc.recent) == [1, 0]
    with torch.no_grad():               # evaluation retries too, but is not counted
        fail["now"] = True
        sc(["a"], [0])
    assert sc.retries == 1


def test_the_loop_switches_to_fp32_when_fp16_keeps_failing(tmp_path):
    fail = {"now": True}
    sc = _bare_scorer(fail)
    p = torch.nn.Parameter(torch.tensor(1.0))
    opt = torch.optim.AdamW([p], lr=1e-2)

    def step_fn(epoch, b):
        s = sc(["a"], [0])
        return (p - 2) ** 2 + 0 * s.sum(), torch.tensor(0.0), s

    tr._loop("RR@toy", _loop_args(), tmp_path, 10, 40, step_fn,
             lambda: {"all": {"ndcg5": 0.1, "hit1": 0.1}},
             lambda path, st, m: path.mkdir(parents=True, exist_ok=True), [p], opt, "cpu", scorer=sc)
    assert sc.amp is False and sc.retries == 21


# --- session I: glyphs ------------------------------------------------------------------------

def test_derangement_moves_every_icon_and_is_fixed():
    for n in (2, 7, 2862):
        p = tr.derangement(n, seed=0)
        assert sorted(p.tolist()) == list(range(n))
        assert (p != range(n)).all()
    assert (tr.derangement(50, 0) == tr.derangement(50, 0)).all()
    assert (tr.derangement(50, 0) != tr.derangement(50, 1)).any()


def test_align_rows_follows_names_and_fills_missing_with_zeros():
    import numpy as np
    m = np.arange(6, dtype=np.float32).reshape(3, 2)
    out, miss = tr.align_rows(["a", "b", "c"], m, ["c", "x", "a"])
    assert miss == 1
    assert out.tolist() == [[4, 5], [0, 0], [0, 1]]


_MINI_ID = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


def _tiny_ce_scorer(k=3, glyph_dim=8):
    """A PairScorer with picture tokens on a tiny random XLM-R (mMiniLM's tokenizer, from
    the local HF cache; skipped without it)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, XLMRobertaConfig
    try:
        tok = AutoTokenizer.from_pretrained(_MINI_ID, local_files_only=True)
    except OSError:
        pytest.skip("mMiniLM's tokenizer is not in the local HF cache")
    cfg = XLMRobertaConfig(vocab_size=len(tok), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                           intermediate_size=32, max_position_embeddings=300, num_labels=1,
                           pad_token_id=tok.pad_token_id)
    torch.manual_seed(0)
    sc = tr.PairScorer.__new__(tr.PairScorer)
    sc.kind, sc.device, sc.amp, sc.tok = "ce", "cpu", False, tok
    sc.a = Namespace(max_len=64, glyph_lr=1e-3, glyph_shuffle=False)
    sc.model = AutoModelForSequenceClassification.from_config(cfg).eval()
    sc.docs = ["Shows: a phone. Means: call.", "Shows: a cart. Means: shop."]
    sc.G = torch.randn(2, glyph_dim)
    d = cfg.hidden_size
    sc.proj = torch.nn.Sequential(torch.nn.Linear(glyph_dim, d), torch.nn.GELU(), torch.nn.Linear(d, k * d))
    torch.nn.init.zeros_(sc.proj[2].weight)
    torch.nn.init.zeros_(sc.proj[2].bias)
    sc.k, sc.d, sc.names = k, d, ["phone", "cart"]
    sc.mask_id, sc.ph = tok.mask_token_id, tok.mask_token * k + " "
    sc.retries, sc.recent = 0, __import__("collections").deque(maxlen=200)
    return sc


def test_untrained_picture_tokens_equal_the_plain_ce_reading_mask_tokens():
    sc = _tiny_ce_scorer()
    texts, icons = ["call mom", "buy milk"], [0, 1]
    with torch.no_grad():
        s = sc(texts, icons)
        enc = sc.tok(texts, [sc.ph + sc.docs[i] for i in icons], padding=True, return_tensors="pt")
        ref = sc.model(**enc).logits.squeeze(-1)
    assert torch.allclose(s, ref, atol=1e-5)


def test_picture_tokens_carry_the_glyph_and_get_a_gradient():
    sc = _tiny_ce_scorer()
    s = sc(["call mom <mask>"], [0])          # a mask in the task text is not a picture token
    s.sum().backward()
    assert sc.proj[2].weight.grad.abs().sum() > 0
    sc.docs = [sc.docs[0], sc.docs[0]]         # two icons alike but for their glyphs
    with torch.no_grad():
        sc.proj[2].weight.normal_()
        a, b = sc(["call mom", "call mom"], [0, 1])
        sc.G[1] = sc.G[0]
        a2, b2 = sc(["call mom", "call mom"], [0, 1])
    assert not torch.isclose(a, b) and torch.isclose(a2, b2, atol=1e-6)


def test_glyph_scorer_scores_each_pair_as_its_texts_cosine():
    sc = tr.GlyphScorer.__new__(tr.GlyphScorer)
    sc.device, sc.amp, sc.tail = "cpu", False, None
    sc.G = torch.nn.functional.normalize(torch.randn(5, 4), dim=-1)
    vec = {"a": torch.randn(4), "b": torch.randn(4)}
    sc.encode_text = lambda texts, amp: torch.nn.functional.normalize(torch.stack([vec[t] for t in texts]), dim=-1)
    sc.logit_scale = torch.nn.Parameter(torch.tensor(2.0))
    sc.retries, sc.recent = 0, __import__("collections").deque(maxlen=200)
    s = sc(["a", "b", "a"], [0, 3, 4])
    for j, (t, i) in enumerate([("a", 0), ("b", 3), ("a", 4)]):
        want = torch.exp(torch.tensor(2.0)) * torch.dot(torch.nn.functional.normalize(vec[t], dim=0), sc.G[i])
        assert torch.isclose(s[j], want, atol=1e-5)


def _glyph_scorer(monkeypatch, **kw):
    """GlyphScorer.__init__ without a download: a stub text tower and tokenizer, glyph vectors
    0..n-1 along their first axis."""
    import numpy as np
    import transformers

    class Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = torch.nn.Module()
            self.embeddings.token_embedding = torch.nn.Embedding(4, 2)

    G = np.zeros((7, 3), np.float32)
    G[:, 0] = np.arange(7)
    monkeypatch.setattr(tr, "siglip_text", lambda hf_id: Text())
    monkeypatch.setattr(tr, "glyph_vectors", lambda *a, **k: G.copy())
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda *a, **k: None))
    a = Namespace(model="stub", init=None, max_len=64, glyph_vectors="", vision_layers=0, seed=0, **kw)
    return tr.GlyphScorer(a, [f"i{j}" for j in range(7)], "cpu", train=False), G


def test_glyph_scorer_shuffles_fixed_vectors_only_for_the_control(monkeypatch):
    sc, G = _glyph_scorer(monkeypatch, glyph_shuffle=True)
    assert sc.G[:, 0].tolist() == G[tr.derangement(7, 0), 0].tolist()
    assert (sc.G[:, 0] != torch.arange(7)).all()
    sc, G = _glyph_scorer(monkeypatch, glyph_shuffle=False)
    assert sc.G[:, 0].tolist() == list(range(7))
    sc, G = _glyph_scorer(monkeypatch)              # rerank_eval's Namespace has no glyph_shuffle
    assert sc.G[:, 0].tolist() == list(range(7))


def test_glyph_shuffle_refuses_a_trained_vision_tail():
    with pytest.raises(SystemExit):
        tr.GlyphScorer(Namespace(model="stub", init=None, max_len=64, glyph_shuffle=True, vision_layers=4), [], "cpu")


def test_glyph_tail_checkpointing_matches_the_plain_tail():
    from transformers import SiglipVisionConfig, SiglipVisionModel
    cfg = SiglipVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=3, num_attention_heads=2,
                             image_size=32, patch_size=16)
    torch.manual_seed(0)
    m = SiglipVisionModel(cfg)
    vision = getattr(m, "vision_model", m)      # nested in transformers 4, flat in 5
    h = torch.randn(3, 4, 16)
    outs, grads = [], []
    for ckpt in (False, True):
        tail = tr.GlyphTail(vision, 2, ckpt=ckpt).train()
        tail.zero_grad()
        v = tail(h)
        v.pow(2).sum().backward()
        outs.append(v.detach())
        grads.append(torch.cat([p.grad.flatten() for p in tail.parameters() if p.grad is not None]))
    assert outs[0].shape == (3, 16)
    assert torch.allclose(outs[0], outs[1], atol=1e-6)
    assert torch.allclose(grads[0], grads[1], atol=1e-6)


# --- session L: other text sides, distillation, late interaction --------------------------------

def test_maxsim_matches_brute_force_and_ignores_padding():
    torch.manual_seed(0)
    norm = torch.nn.functional.normalize
    H, P = norm(torch.randn(3, 5, 8), dim=-1), norm(torch.randn(3, 6, 8), dim=-1)
    M = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=torch.bool)
    s = tr.maxsim(H, M, P)
    for i in range(3):
        n = int(M[i].sum())
        want = sum(max(float(H[i, t] @ P[i, p]) for p in range(6)) for t in range(n)) / n
        assert abs(float(s[i]) - want) < 1e-5
    H2 = H.clone()
    H2[1, 2:], H2[2, 1:] = 9.0, 9.0                # whatever stands in the padding
    assert torch.allclose(tr.maxsim(H2, M, P), s)


def test_pool_patches_averages_square_blocks():
    h = torch.randn(2, 16, 3)
    assert tr.pool_patches(h, 4) is h
    assert torch.allclose(tr.pool_patches(h, 1)[:, 0], h.mean(1), atol=1e-6)
    x = h.reshape(2, 4, 4, 3)
    p = tr.pool_patches(h, 2)
    assert torch.allclose(p[:, 1], x[:, 0:2, 2:4].mean((1, 2)), atol=1e-6)      # top right
    assert torch.allclose(p[:, 2], x[:, 2:4, 0:2].mean((1, 2)), atol=1e-6)      # bottom left
    with pytest.raises(ValueError):
        tr.pool_patches(h, 3)


def test_fit_map_orthogonal_keeps_cosines_and_ridge_recovers_a_map():
    import numpy as np
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5)).astype(np.float32)
    Q = np.linalg.qr(rng.normal(size=(8, 8)))[0][:5].astype(np.float32)          # 5-d into 8-d
    Y = X @ Q
    Y[3] = 0                                        # an icon without a vector is left out
    W, fit = tr.fit_map(X, Y, orthogonal=True)
    assert np.allclose(W @ W.T, np.eye(5), atol=1e-5) and np.allclose(W, Q, atol=1e-4) and fit > 0.999
    W, fit = tr.fit_map(X, X @ rng.normal(size=(5, 8)).astype(np.float32), orthogonal=False, ridge=1e-8)
    assert fit > 0.999
    with pytest.raises(ValueError):
        tr.fit_map(Y, X, orthogonal=True)


def _bare_glyph(n=6, d=4):
    sc = tr.GlyphScorer.__new__(tr.GlyphScorer)
    sc.device, sc.amp, sc.tail, sc.li = "cpu", False, None, False
    sc.G = torch.nn.functional.normalize(torch.randn(n, d), dim=-1)
    sc.logit_scale = torch.nn.Parameter(torch.tensor(2.0))
    sc.retries, sc.recent = 0, __import__("collections").deque(maxlen=200)
    return sc


def test_kd_loss_is_zero_for_the_teacher_itself_and_positive_otherwise():
    torch.manual_seed(1)
    sc = _bare_glyph()
    sc.a = Namespace(kd_tau=0.25)
    vec = {t: torch.nn.functional.normalize(torch.randn(4), dim=0) for t in "abc"}
    sc.encode_text = lambda texts, amp: torch.stack([vec[t] for t in texts])
    V = torch.stack([vec[t] for t in "abc"]).numpy()
    sc.set_teacher(list("abc"), V, 2.0, sc.G.numpy())
    sc(["a", "a", "b"], [0, 1, 2])
    assert abs(float(sc.kd_loss(["c"]).detach())) < 1e-6
    sc.set_teacher(list("abc"), V[::-1].copy(), 2.0, sc.G.numpy())
    assert float(sc.kd_loss([]).detach()) > 1e-3
    with pytest.raises(SystemExit):                 # a teacher in another glyph space
        sc.set_teacher(list("abc"), V, 2.0, sc.G.numpy() + 0.1)


class _Tok:
    """Words -> ids, right-padded with 0; the end token is 1."""
    pad_token_id = 0

    def __call__(self, texts, padding=None, max_length=8, truncation=True, return_tensors="pt"):
        ids = [[2 + sum(map(ord, w)) % 29 for w in t.split()][:max_length - 1] + [1] for t in texts]
        L = max_length if padding == "max_length" else max(map(len, ids))
        x = torch.tensor([i + [0] * (L - len(i)) for i in ids])
        return __import__("transformers").BatchEncoding({"input_ids": x, "attention_mask": (x != 0).long()})

    def save_pretrained(self, path):
        pass


def _tiny_siglip(monkeypatch):
    """AutoModel / tokenizer / glyph files replaced by a tiny random SigLIP (32 px, 4 patches)."""
    import numpy as np
    import transformers
    from transformers import SiglipConfig, SiglipModel
    kw = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2)
    torch.manual_seed(0)
    full = SiglipModel(SiglipConfig(text_config=dict(vocab_size=40, max_position_embeddings=8, projection_size=16, **kw),
                                    vision_config=dict(image_size=32, patch_size=16, **kw)))
    full = full.eval()
    state = {k: v.clone() for k, v in full.state_dict().items()}

    def fresh(*a, **k):
        full.load_state_dict(state)
        return __import__("copy").deepcopy(full)

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", staticmethod(fresh))
    monkeypatch.setattr(tr, "siglip_text", lambda hf: getattr(fresh().text_model, "text_model", fresh().text_model))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda *a, **k: _Tok()))
    px = torch.randn(5, 3, 32, 32)
    monkeypatch.setattr(tr, "glyph_images", lambda root, names: [int(n[1:]) for n in names])
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", staticmethod(
        lambda *a, **k: lambda images, return_tensors: transformers.BatchEncoding({"pixel_values": px[images]})))
    real = tr.glyph_vectors
    G = np.random.default_rng(0).normal(size=(5, 16)).astype(np.float32)
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    monkeypatch.setattr(tr, "glyph_vectors", lambda hf, names, dev, root=None, out=None, given="":
                        real(hf, names, dev, root, out, given) if given else G.copy())
    return [f"i{j}" for j in range(5)]


def _gly_args(**kw):
    base = {**tr.DEFAULTS, "model": "tiny", "init": None, "max_len": 8, "seed": 0, "models": "", "smoke": False}
    return Namespace(**{**base, **kw})


@pytest.mark.parametrize("kw", [dict(li=True, li_grid=2), dict(li=True, li_grid=1), dict(li=True, li_only=True, li_grid=2),
                                dict(li=True, li_grid=2, vision_layers=1)])
def test_late_interaction_run_saves_and_loads_with_the_same_scores(monkeypatch, tmp_path, kw):
    names = _tiny_siglip(monkeypatch)
    sc = tr.GlyphScorer(_gly_args(**kw), names, "cpu", root=tmp_path)
    texts, icons = ["call mom", "call mom", "buy milk and eggs now"], [0, 3, 4]
    s = sc(texts, icons)
    s.sum().backward()
    for k in ("li_t", "li_v"):
        assert sc.extra[k].weight.grad.abs().sum() > 0
    if kw.get("vision_layers"):
        assert all(p.grad is not None for p in sc.tail.parameters())
    if kw.get("li_only"):
        assert sc.logit_scale.grad is None
    sc.text.eval()
    L = sc.score_lists([{"text": "call mom", "cands": [0, 3]}, {"text": texts[2], "cands": [4]}])
    assert torch.allclose(torch.tensor([*L[0], *L[1]]), s.detach(), atol=2e-2)     # patches in fp16
    sc.save(tmp_path / "best")
    back = tr.GlyphScorer(_gly_args(init=str(tmp_path / "best")), names, "cpu", train=False)
    back.text.eval()
    with torch.no_grad():
        assert torch.allclose(back(texts, icons), s.detach(), atol=2e-2)
    assert back.li_grid == kw["li_grid"] and back.P.shape == (5, kw["li_grid"] ** 2, 128)


def _taught_root(tmp_path, names, d=24):
    import numpy as np
    G = np.random.default_rng(1).normal(size=(5, d)).astype(np.float32)
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    (tmp_path / "i1").mkdir()
    np.savez(tmp_path / "i1" / "taught.npz", names=np.array(names), matrix=G)
    return G


def test_siglip_text_mapped_into_another_runs_glyph_space_round_trips(monkeypatch, tmp_path):
    names = _tiny_siglip(monkeypatch)
    G = _taught_root(tmp_path, names)
    sc = tr.GlyphScorer(_gly_args(glyph_from="taught"), names, "cpu", root=tmp_path)
    W = sc.extra["proj"].weight.detach()                  # (24, 16): keeps dot products
    assert torch.allclose(W.T @ W, torch.eye(16), atol=1e-4)
    assert torch.allclose(sc.G, torch.tensor(G))
    s = sc(["call mom", "buy milk"], [0, 2])
    s.sum().backward()
    assert W.shape == sc.extra["proj"].weight.grad.shape
    sc.save(tmp_path / "best")
    back = tr.GlyphScorer(_gly_args(init=str(tmp_path / "best")), names, "cpu", train=False)
    back.text.eval()
    with torch.no_grad():
        assert torch.allclose(back(["call mom", "buy milk"], [0, 2]), s.detach(), atol=1e-4)


def test_first_stage_head_starts_at_the_linear_fit_and_round_trips(tmp_path):
    import numpy as np
    names = [f"i{j}" for j in range(5)]
    _taught_root(tmp_path, names)
    X = np.random.default_rng(2).normal(size=(5, 6)).astype(np.float32)
    (tmp_path / "F1-x").mkdir()
    np.savez(tmp_path / "F1-x" / "icon_matrix.npz", names=np.array(names[::-1]), matrix=X[::-1])
    kw = dict(model="F1-x", text_tower="first", scale0=2.0, models=str(tmp_path))
    sc = tr.GlyphScorer(_gly_args(glyph_from="taught", **kw), names, "cpu", root=tmp_path)
    W, _ = tr.fit_map(X, sc.G.numpy(), orthogonal=False)
    q = np.random.default_rng(3).normal(size=(2, 6)).astype(np.float32)
    sc.set_vectors(["a", "b"], q)
    sc.text.eval()
    want = torch.nn.functional.normalize(torch.tensor(q @ W), dim=-1)
    with torch.no_grad():
        assert torch.allclose(sc.encode_text(["b", "a"], False), want[[1, 0]], atol=1e-5)
        torch.nn.init.normal_(sc.text.mlp[3].weight, std=0.1)
        s = sc(["a", "b"], [1, 4])
        sc.save(tmp_path / "best")
        back = tr.GlyphScorer(_gly_args(init=str(tmp_path / "best"), models=str(tmp_path)), names, "cpu", train=False)
        back.set_vectors(["a", "b"], q)
        back.text.eval()
        assert back.tower == "first" and torch.allclose(back(["a", "b"], [1, 4]), s, atol=1e-5)


def test_text_sides_without_a_glyph_space_or_with_patches_are_refused():
    for kw in (dict(text_tower="e5"), dict(glyph_from="x", li=True), dict(glyph_from="x", vision_layers=4)):
        with pytest.raises(SystemExit):
            tr.GlyphScorer(_gly_args(**kw), [], "cpu")
