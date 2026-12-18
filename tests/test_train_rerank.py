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
         "soft": [float(i) for i in range(20)]}
    import random
    for seed in range(20):
        g = tr.group(L, Namespace(group=8, unknown="mask"), random.Random(seed))
        assert len(g["cands"]) == 8 and 18 in g["cands"]
        assert all(x >= 0 for x in g["grades"])
        assert all(L["grades"][c] == x for c, x in zip(g["cands"], g["grades"]))
    g = tr.group(L, Namespace(group=8, unknown="soft"), random.Random(0))
    assert len(g["cands"]) == 8 and 18 in g["cands"]
    short = {"cands": [1, 2], "grades": [3.0, 0.0], "soft": [1.0, 0.0]}
    assert tr.group(short, Namespace(group=8, unknown="mask"), random.Random(0)) == short
    none = {"cands": [1, 2, 3], "grades": [-1.0] * 3, "soft": [0.0] * 3}
    assert len(tr.group(none, Namespace(group=8, unknown="mask"), random.Random(0))["cands"]) == 2
