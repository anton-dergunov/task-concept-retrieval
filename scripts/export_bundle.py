"""Export a matcher as a standalone bundle for the agenda (see tcr/bundle.py).

    python scripts/export_bundle.py --method M3 --out DIR [--check] [--keep-rejected]
    python scripts/export_bundle.py --method F1 --run all-large-all3k --out DIR [--check]
        [--precision fp16|fp32|int8] [--min-prob 0.2] [--hf-repo USER/NAME] [--revision REV]
    python scripts/export_bundle.py --method F1 --run all-large-para-all3k-vkd2 --rerank RR@mini-soft
        --out DIR [--check] [--check-n 1000] [--rerank-precision fp16|fp32] [--rerank-revision REV]
    python scripts/export_bundle.py --method F1 --run all-large-para-all3k-vkd2 --rerank GLY@sb-tkd ...

DIR is typically agentic-org-planner's `icons/task-matcher/`. With --check, the
exported bundle is compared with the in-repo method on the Realistic tasks: top-1
agreement, gate agreement, and latency.

The bundle leaves out every glyph the manual icon review rejected (the production hard
rule; evaluation does not filter, see tcr/silver.py), unless --keep-rejected.

F1 (a fine-tuned dual encoder, docs/f1-dual-encoder.md; docs/deployment.md "F1 bundles"):
- the checkpoint `.cache/models/F1-<run>/` is exported to ONNX in `--onnx-dir` (default
  `.cache/onnx/F1-<run>/`, the folder to upload to Hugging Face as --hf-repo), and the
  files are linked where the agenda's runner and this repo's `fetch` look for them, so
  neither downloads a file that is not uploaded yet;
- the gate: P(the shown top-1 is acceptable | z-signal) is fitted on the silver dev
  split (the stored rankings of `F1@<run>.v2+parent`, gold with extra grades g1–g4),
  and the threshold is the z where it equals --min-prob;
- --check compares the bundle (ONNX query side) with those stored PyTorch rankings.

F1 + a reranker (--rerank RR@<x>; format 2, docs/deployment.md "Format 2"): the title and
parent views fused by max, the cross-encoder over the top k, the z-blend, and the gate, all
fitted by `scripts/rerank_eval.py deploy` (results/rerank/deploy_fit.json, which must name
this run and reranker). The cross-encoder is exported to ONNX in `.cache/onnx/RR-<x>/` (to
upload as --rerank-repo). --check compares the ONNX cross-encoder with the PyTorch pair
scores on 200 dev tasks, then the bundle with the stored reference ranking
`<rerank>.v2+pfuse-max~bw<w>` on a fixed subset of --check-n dev tasks.

F1 + a glyph tower (--rerank GLY@<x>; format 3, docs/deployment.md "Format 3"): the same,
with the run's text tower in `.cache/onnx/GLY-<x>/` and its fixed glyph vectors in the
bundle. --check compares the ONNX tower's scores with the cached PyTorch ones on all of dev.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from tcr import bundle, config, datasets, silver  # noqa: E402
from tcr.data import load_icons, rejected_names  # noqa: E402
from tcr.datasets import read_jsonl, split_of  # noqa: E402
from tcr.methods import build_method  # noqa: E402
from tcr.org_tasks import query_text  # noqa: E402

SILVER_RANKINGS = config.PRIVATE_DIR / "silver"
SILVER_TAG = "2026-11-22-extra"          # holds every current F1 run's +parent rankings
EXTRA_GRADES = ("g1", "g2", "g3", "g4")
RUNNER_CACHE = Path.home() / ".cache" / "ps-task-icons"     # the agenda runner's CACHE_DIR
HF_USER = "AntonDergunov"
BLEND_ENCODER_REPO = f"{HF_USER}/task-icon-encoder-e5-large-v2"     # format 2 (author, 2026-12-19)
RERANK_REPO = f"{HF_USER}/task-icon-reranker-mminilm"
GLYPH_REPO = f"{HF_USER}/task-icon-glyph-text-siglip2-base"         # format 3


def _git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def export_icons(keep_rejected: bool = False, version: str = None) -> tuple:
    """The icons a production bundle may show."""
    icons = load_icons(version=version)
    if keep_rejected:
        return icons
    rej = rejected_names()
    return tuple(ic for ic in icons if ic.name not in rej)


def check(method: str, out: Path, dataset: str, keep_rejected: bool = False) -> None:
    tasks = datasets.load(dataset)
    exported = bundle.BundleMatcher(out)
    reference = build_method(method, export_icons(keep_rejected))
    same_top1 = same_gate = shown = 0
    lat = []
    disagreements = []
    for t in tasks:
        ref = reference.match_one(query_text(t["title"]))
        t0 = time.perf_counter()
        got = exported.match_one(exported.query_for(t))
        lat.append((time.perf_counter() - t0) * 1000)
        same_top1 += ref.icon == got.icon
        same_gate += ref.shown == got.shown
        shown += got.shown
        if ref.icon != got.icon:
            disagreements.append((t["title"], ref.icon, got.icon))
    n = len(tasks)
    print(f"\n{dataset}: {n} tasks, bundle vs {method}")
    print(f"  top-1 agreement  {same_top1 / n:.1%}")
    print(f"  gate agreement   {same_gate / n:.1%}   (bundle shows an icon for {shown / n:.1%})")
    print(f"  latency p50 {statistics.median(lat):.1f} ms, "
          f"p95 {sorted(lat)[int(0.95 * (n - 1))]:.1f} ms")
    for title, a, b in disagreements[:10]:
        print(f"    {title!r}: {a} -> {b}")


# --- F1 ----------------------------------------------------------------------------

def stored_rankings(run: str, tag: str = SILVER_TAG) -> list:
    """silver_eval.py's stored +parent rankings of F1@RUN on the dev split (PyTorch fp32,
    all v2 icons: rejected glyphs are still in `top`)."""
    p = SILVER_RANKINGS / tag / f"F1@{run}.v2+parent.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"no stored rankings at {p} (scripts/silver_eval.py)")
    return [r for r in read_jsonl(p) if split_of(r["task_id"]) == "dev"]


def gate_from_silver(run: str, min_prob: float, tag: str = SILVER_TAG):
    """The z-threshold where P(shown top-1 is acceptable) = MIN_PROB, fitted on silver.

    "Acceptable" is silver's hit@1 (the judge's grade ≥ 2) of the top-1 the bundle shows,
    i.e. the first glyph not rejected by the manual review. The z-signal is the stored
    standardized confidence. Returns (threshold, gate record, table rows)."""
    from sklearn.linear_model import LogisticRegression

    rows = stored_rankings(run, tag)
    ds = sorted({r["dataset"] for r in rows})
    golds = silver.with_extra({d: silver.eval_gold(d) for d in ds}, EXTRA_GRADES)
    x, y = [], []
    for r in rows:
        g = golds[r["dataset"]].get(r["task_id"])
        if g is not None:
            x.append(r["signal"])
            y.append(silver.task_metrics(g, r["top"])["hit1_served"])
    x, y = np.array(x), np.array(y)
    lr = LogisticRegression().fit(x.reshape(-1, 1), y)
    a, b = float(lr.coef_[0][0]), float(lr.intercept_[0])

    def z_at(p: float) -> float:
        if p <= 0 or a <= 0:
            return 0.0                    # z is never negative: the top-1 is ≥ the mean
        return max(0.0, (math.log(p / (1 - p)) - b) / a)

    table = []
    for p in sorted({0.0, 0.1, 0.2, 0.3, 0.5, 0.7, min_prob}):
        z = z_at(p)
        shown = x >= z
        table.append({"min_prob": p, "z": round(z, 3), "coverage": round(float(shown.mean()), 3),
                      "precision": round(float(y[shown].mean()), 3) if shown.any() else None})
    z = z_at(min_prob)
    row = next(t for t in table if t["min_prob"] == min_prob)
    gate = {"min_prob": min_prob, "fitted_on": f"silver dev {tag}, F1@{run}.v2+parent, "
            f"{len(x)} tasks, acceptable = judge grade >= 2",
            "platt": [round(a, 4), round(b, 4)], "coverage": row["coverage"],
            "precision": row["precision"]}
    return z, gate, table


def check_f1(run: str, out: Path, dataset_keys: list, tag: str = SILVER_TAG) -> None:
    """The bundle (ONNX query side, as the agenda runs it) against the stored PyTorch
    rankings on the dev tasks of DATASET_KEYS."""
    exported = bundle.BundleMatcher(out)
    want = set(dataset_keys)
    rows = [r for r in stored_rankings(run, tag) if r["dataset"] in want]
    by_id = {t["id"]: t for d in want for t in silver.eval_tasks(d)}
    rej = silver.rejected_canonical()
    golds = silver.with_extra({d: silver.eval_gold(d) for d in want}, EXTRA_GRADES)
    same = shown = 0
    dz, lat, diffs = [], [], []
    quality = {"bundle": [], "stored": []}       # (ndcg5_served, hit1_served) per task
    for r in rows:
        t = by_id[r["task_id"]]
        ref = next((n for n in (silver.canonical(n) for n in r["top"]) if n not in rej), None)
        q = exported.query_for(t)
        t0 = time.perf_counter()
        ranked, conf = exported.rank_and_signal(q, top_k=10)
        d = exported.gate.decide(ranked, conf)
        lat.append((time.perf_counter() - t0) * 1000)
        g = golds[r["dataset"]].get(r["task_id"])
        if g is not None:
            for side, top in (("bundle", [n for n, _ in ranked]), ("stored", r["top"])):
                m = silver.task_metrics(g, top)
                quality[side].append((m["ndcg5_served"], m["hit1_served"]))
        same += silver.canonical(d.icon) == ref
        shown += d.shown
        dz.append(abs(d.confidence - r["signal"]))
        if silver.canonical(d.icon) != ref:
            diffs.append((q, ref, d.icon))
    n = len(rows)
    print(f"\n{'+'.join(dataset_keys)} dev: {n} tasks, bundle (ONNX) vs stored F1@{run} (PyTorch)")
    print(f"  top-1 agreement  {same / n:.1%}")
    print(f"  shown            {shown / n:.1%}   (threshold z ≥ {exported.gate.threshold})")
    print(f"  |Δz| median {statistics.median(dz):.3f}, max {max(dz):.3f}")
    for side, label in (("bundle", "bundle (ONNX)"), ("stored", "stored (PyTorch)")):
        q_ = np.array(quality[side])
        print(f"  silver {label:17s} nDCG@5 {q_[:, 0].mean():.3f}  hit@1 {q_[:, 1].mean():.3f}"
              f"  ({len(q_)} tasks, served: rejected glyphs removed)")
    print(f"  latency p50 {statistics.median(lat):.1f} ms, p95 {sorted(lat)[int(0.95 * (n - 1))]:.1f} ms")
    for q, a, b in diffs[:10]:
        print(f"    {q!r}: {a} -> {b}")


def export_f1_bundle(args) -> dict:
    from tcr.finetune import FineTunedMatcher, model_dir

    path = model_dir(args.run)
    meta = json.loads((path / "f1_meta.json").read_text())
    size = meta["base_model"].rsplit("-", 1)[-1]                      # large / small / base
    repo = args.hf_repo or f"{HF_USER}/task-icon-encoder-e5-{size}-interim"
    onnx_dir = args.onnx_dir or (config.ROOT / ".cache" / "onnx" / f"F1-{args.run}")
    t0 = time.time()
    spec = bundle.export_f1_onnx(path, onnx_dir, args.precision, hf_repo=repo,
                                 revision=args.revision)
    print(f"ONNX encoder in {onnx_dir} ({spec['model']['size'] / 1e6:.0f} MB, "
          f"{time.time() - t0:.0f} s)")
    # where this repo's OnnxEncoder looks, and the agenda runner's cache when the bundle
    # leaves this repo (hard links: no extra disk)
    caches = [config.CACHE_DIR / "onnx"]
    if not args.out.resolve().is_relative_to(config.ROOT):
        caches.append(RUNNER_CACHE)
    for key, fname in (("model", spec["model"]["url"].rsplit("/", 1)[-1]), ("tokenizer", "tokenizer.json")):
        for cache in caches:
            bundle.place_in_cache(spec[key], onnx_dir / fname, cache)

    icons = export_icons(args.keep_rejected, version="v2")
    names = [ic.name for ic in icons]
    full = FineTunedMatcher(load_icons(version="v2"), path, name=f"F1@{args.run}")
    row = {n: i for i, n in enumerate(full.names)}
    matrix = full.matrix[[row[n] for n in names]]
    del full

    z, gate, table = gate_from_silver(args.run, args.min_prob)
    print("gate on silver dev (shown = z ≥ threshold; precision = judge grade ≥ 2 among shown):")
    for t in table:
        mark = "  <-" if t["min_prob"] == args.min_prob else ""
        print(f"  P ≥ {t['min_prob']:.1f}: z ≥ {t['z']:.2f}  shown {t['coverage']:.1%}  "
              f"precision {t['precision']:.1%}{mark}")
    return bundle.export_f1(args.out, names, matrix, spec, z, gate,
                            source=f"task-concept-retrieval@{_git_rev()}")


# --- F1 + a second stage (format 2: cross-encoder, format 3: glyph tower) -----------------------------------------------------

def _rerank_eval():
    sys.path.insert(0, str(config.ROOT / "scripts"))
    import rerank_eval
    return rerank_eval


def glyph_tower(model: str):
    """The text side of glyph run MODEL as one torch module: input_ids -> the vector in the
    glyph space, before normalization. Loaded by GlyphScorer, so with training's weights."""
    import torch

    sc = _rerank_eval().Reranker(model, "cpu", 4).scorer
    if sc.tower != "siglip" or sc.li:
        sys.exit(f"{model}: only a SigLIP text tower without patches (--li) can be exported")

    class _Tower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.text = sc.text
            self.proj = sc.extra["proj"] if "proj" in sc.extra else torch.nn.Identity()

        def forward(self, input_ids):
            return self.proj(self.text(input_ids=input_ids).pooler_output)

    return _Tower().eval()


def glyph_matrix(path: Path, names: list) -> np.ndarray:
    """Glyph run PATH's fixed glyph vectors in NAMES order; every icon must have one."""
    with np.load(path / "glyph_vectors.npz") as z:
        at = {str(n): i for i, n in enumerate(z["names"])}
        missing = [n for n in names if n not in at]
        if missing:
            sys.exit(f"{path}: no glyph vector for {len(missing)} icons ({', '.join(missing[:5])})")
        return z["matrix"][[at[n] for n in names]].astype(np.float32)


def export_blend_bundle(args) -> dict:
    from tcr.finetune import MODELS_DIR, FineTunedMatcher, icon_doc, model_dir

    re_ = _rerank_eval()
    if not re_.DEPLOY_FIT.exists():
        sys.exit(f"no {re_.DEPLOY_FIT}: run `rerank_eval.py deploy --model {args.rerank}` first")
    fit = json.loads(re_.DEPLOY_FIT.read_text())
    if fit["first"] != f"F1@{args.run}" or fit["model"] != args.rerank:
        sys.exit(f"{re_.DEPLOY_FIT} was fitted for {fit['first']} + {fit['model']}, "
                 f"not F1@{args.run} + {args.rerank}")
    path = model_dir(args.run)
    rr_path = MODELS_DIR / args.rerank.replace("@", "-")
    onnx_dir = args.onnx_dir or (config.ROOT / ".cache" / "onnx" / f"F1-{args.run}")
    rr_dir = config.ROOT / ".cache" / "onnx" / args.rerank.replace("@", "-")
    t0 = time.time()
    spec = bundle.export_f1_onnx(path, onnx_dir, args.precision, hf_repo=args.hf_repo or BLEND_ENCODER_REPO,
                                 revision=args.revision)
    print(f"ONNX encoder in {onnx_dir} ({spec['model']['size'] / 1e6:.0f} MB, {time.time() - t0:.0f} s)")
    t0 = time.time()
    rr_meta = json.loads((rr_path / "rr_meta.json").read_text())
    is_glyph = rr_meta["kind"] == "glyph"
    where = {"hf_repo": args.rerank_repo or (GLYPH_REPO if is_glyph else RERANK_REPO),
             "revision": args.rerank_revision}
    if is_glyph:
        rr_spec = bundle.export_glyph_onnx(lambda: glyph_tower(args.rerank), rr_path, rr_dir,
                                           args.rerank_precision, **where)
    else:
        rr_spec = bundle.export_ce_onnx(rr_path, rr_dir, args.rerank_precision, **where,
                                        max_length=rr_meta["max_len"])
    print(f"ONNX second stage in {rr_dir} ({rr_spec['model']['size'] / 1e6:.0f} MB, {time.time() - t0:.0f} s)")
    caches = [config.CACHE_DIR / "onnx"]
    if not args.out.resolve().is_relative_to(config.ROOT):
        caches.append(RUNNER_CACHE)
    for s_, d in ((spec, onnx_dir), (rr_spec, rr_dir)):
        for key in ("model", "tokenizer"):
            fname = Path(s_[key]["url"]).name if s_[key]["url"] else (
                f"model_{args.precision if d == onnx_dir else args.rerank_precision}.onnx"
                if key == "model" else "tokenizer.json")
            for cache in caches:
                bundle.place_in_cache(s_[key], d / fname, cache)

    icons = export_icons(args.keep_rejected, version="v2")
    names = [ic.name for ic in icons]
    full = FineTunedMatcher(load_icons(version="v2"), path, name=f"F1@{args.run}")
    row = {n: i for i, n in enumerate(full.names)}
    matrix = full.matrix[[row[n] for n in names]]
    del full
    g = fit["gates"][fit["signal"]]
    print(f"blend w {fit['weight']}; gate on {fit['signal']} ≥ {g['threshold']} (P ≥ {fit['min_prob']}; "
          f"silver dev nDCG@5 {fit['ndcg5']}, hit@1 {fit['hit1']})")
    for t in g["table"]:
        mark = "  <-" if t["min_prob"] == fit["min_prob"] else ""
        print(f"  P ≥ {t['min_prob']:.1f}: {fit['signal']} ≥ {t['threshold']}  shown {t['coverage']:.1%}  "
              f"precision {t['precision']}{mark}")
    return bundle.export_blend(args.out, names, matrix, None if is_glyph else [icon_doc(ic) for ic in icons],
                               spec, rr_spec, fit, source=f"task-concept-retrieval@{_git_rev()}",
                               glyphs=glyph_matrix(rr_path, names) if is_glyph else None)


def check_ce(out: Path, n: int = 200) -> None:
    """The ONNX cross-encoder against the PyTorch pair scores (rerank_eval.py's cache, MPS) on
    N dev tasks' first-stage lists: max |Δ logit|, the cross-encoder's own top-1 / top-5 order,
    and the blended top-1."""
    re_ = _rerank_eval()
    m = bundle.load_bundle(out)
    fit = json.loads(re_.DEPLOY_FIT.read_text())
    rows, _ = re_.load_first(fit["first"])
    cache = re_.load_cache(fit["model"])
    rng = np.random.default_rng(0)
    sample = [rows[i] for i in rng.choice(len(rows), min(n, len(rows)), replace=False)]
    at = {nm: i for i, nm in enumerate(m.names)}
    diff, same1, same5, sameb, lat = [], 0, 0, 0, []
    for r in sample:
        t0 = time.perf_counter()
        got = m.second_scores(r["parent"] or r["title"], [at[c] for c in r["top"]])
        lat.append((time.perf_counter() - t0) * 1000)
        ref = np.array([cache[r["task_id"]][c] for c in r["top"]])
        diff.append(float(np.abs(got - ref).max()))
        same1 += int(np.argmax(got) == np.argmax(ref))
        same5 += list(np.argsort(-got)[:5]) == list(np.argsort(-ref)[:5])
        f = np.array(r["fused"])
        sameb += int(np.argmax(re_.blend(got, f, fit["weight"])) == np.argmax(re_.blend(ref, f, fit["weight"])))
    k = len(sample)
    print(f"\ncross-encoder ONNX vs PyTorch (MPS) on {k} dev tasks' top {fit['k']}:")
    print(f"  max |Δ logit| median {statistics.median(diff):.4f}, max {max(diff):.4f}")
    print(f"  same CE top-1 {same1 / k:.1%}, same CE top-5 order {same5 / k:.1%}, "
          f"same blended top-1 {sameb / k:.1%}")
    print(f"  latency per task (its {fit['k']} pairs in one batch) p50 {statistics.median(lat):.0f} ms")


def check_glyph(out: Path, n: int = 0) -> None:
    """The ONNX glyph tower against the PyTorch pair scores (rerank_eval.py's cache, MPS) on
    N dev tasks' first-stage lists (0: all of dev): max |Δ cos|, its own and the blended
    top-1, and silver with the ONNX scores in the blend."""
    from tcr.finetune import MODELS_DIR
    re_ = _rerank_eval()
    fit = json.loads(re_.DEPLOY_FIT.read_text())
    m = bundle.load_bundle(out, encoder=object())      # the first stage's encoder is not used here
    rows, _ = re_.load_first(fit["first"])
    rows = re_.subset(rows, n) if n else rows
    _, golds = re_.dev_tasks()
    cache = re_.load_cache(fit["model"])
    # the cached scores carry the learnt temperature
    scale = math.exp(json.loads((MODELS_DIR / fit["model"].replace("@", "-") / "glyph.json").read_text())["logit_scale"])
    at = {nm: i for i, nm in enumerate(m.names)}
    w = m.manifest["rerank"]["weight"]
    diff, lat, same1, sameb, quality = [], [], 0, 0, {"ONNX": [], "PyTorch": []}
    for r in rows:
        icons = [at[c] for c in r["top"]]
        t0 = time.perf_counter()
        got = m.second_scores(r["parent"] or r["title"], icons)
        lat.append((time.perf_counter() - t0) * 1000)
        ref = np.array([cache[r["task_id"]][c] for c in r["top"]]) / scale
        diff.append(float(np.abs(got - ref).max()))
        same1 += int(np.argmax(got) == np.argmax(ref))
        f, best = np.array(r["fused"]), []
        for side, x in (("ONNX", got), ("PyTorch", ref)):
            order = np.argsort(-re_.blend(x, f, w), kind="stable")
            best.append(order[0])
            mm = silver.task_metrics(golds[r["dataset"]][r["task_id"]], [r["top"][i] for i in order])
            quality[side].append((mm["ndcg5"], mm["hit1"]))
        sameb += int(best[0] == best[1])
    k = len(rows)
    print(f"\nglyph tower ONNX vs PyTorch (MPS) on {k} dev tasks' top {fit['k']}:")
    print(f"  max |Δ cos| median {statistics.median(diff):.5f}, max {max(diff):.5f}")
    print(f"  same tower top-1 {same1 / k:.2%}, same blended top-1 {sameb / k:.2%}")
    for side, q in quality.items():
        q = np.array(q)
        print(f"  silver, blended, {side:8s} nDCG@5 {q[:, 0].mean():.4f}  hit@1 {q[:, 1].mean():.4f}")
    print(f"  latency per task p50 {statistics.median(lat):.0f} ms, p95 {sorted(lat)[int(0.95 * (k - 1))]:.0f} ms")


def check_blend(out: Path, n: int = 1000) -> None:
    """The bundle (ONNX, as the agenda runs it) against the stored PyTorch reference
    `<rerank>.v2+pfuse-max~bw<w>` on a fixed subset of N dev tasks (all with N = 0)."""
    from grade_unjudged import stored as stored_label
    re_ = _rerank_eval()
    fit = json.loads(re_.DEPLOY_FIT.read_text())
    m = bundle.load_bundle(out)
    label = f"{fit['model']}.v2+pfuse-max~bw{fit['weight']}"
    first_rows, _ = re_.load_first(fit["first"])
    want = {(r["dataset"], r["task_id"]) for r in (re_.subset(first_rows, n) if n else first_rows)}
    first = {(r["dataset"], r["task_id"]): r for r in first_rows}
    ref = [r for r in read_jsonl(stored_label(label)) if (r["dataset"], r["task_id"]) in want]
    sets = sorted({r["dataset"] for r in ref})
    by_id = {(d, t["id"]): t for d in sets for t in silver.eval_tasks(d)}
    golds = silver.with_extra({d: silver.eval_gold(d) for d in sets}, list(re_.EXTRA))
    gate = m.manifest["gate"]
    same1 = same20 = shown = 0
    dz, lat, diffs = [], [], []
    quality = {"bundle": [], "stored": []}
    t_start = time.time()
    for i, r in enumerate(ref):
        key = (r["dataset"], r["task_id"])
        t0 = time.perf_counter()
        d = m.decide_task(by_id[key])
        lat.append((time.perf_counter() - t0) * 1000)
        same1 += d["top"][0] == r["top"][0]
        same20 += set(d["top"]) == set(first[key]["top"])
        shown += d["icon"] is not None
        dz.append(abs(d["signals"]["first_z"] - r["signals"]["first_z"]))
        g = golds[r["dataset"]][r["task_id"]]
        for side, top in (("bundle", d["top"]), ("stored", r["top"])):
            mm = silver.task_metrics(g, top)
            quality[side].append((mm["ndcg5"], mm["hit1"]))
        if d["top"][0] != r["top"][0]:
            diffs.append((r["dataset"], r["task_id"], r["top"][0], d["top"][0]))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(ref)} in {(time.time() - t_start) / 60:.1f} min", file=sys.stderr, flush=True)
    k = len(ref)
    print(f"\n{k} dev tasks: bundle (ONNX) vs stored {label} (PyTorch)")
    print(f"  top-1 agreement {same1 / k:.1%}; same first-stage top {fit['k']} set {same20 / k:.1%}")
    print(f"  shown {shown / k:.1%} (gate {gate['signal']} ≥ {gate['threshold']}); "
          f"|Δ first_z| median {statistics.median(dz):.4f}, max {max(dz):.4f}")
    for side, lab in (("bundle", "bundle (ONNX)"), ("stored", "stored (PyTorch)")):
        q_ = np.array(quality[side])
        print(f"  silver {lab:17s} nDCG@5 {q_[:, 0].mean():.4f}  hit@1 {q_[:, 1].mean():.4f}")
    print(f"  latency per task p50 {statistics.median(lat):.0f} ms, p95 {sorted(lat)[int(0.95 * (k - 1))]:.0f} ms "
          f"(second stage loaded {m.second_loads}x)")
    for ds, tid, a, b in diffs[:10]:      # ids and icon names only: dev text may be private
        print(f"    {ds}/{tid}: {a} -> {b}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="M3", choices=["M1", "M3", "F1"])
    ap.add_argument("--run", help="F1 run tag, e.g. all-large-all3k (.cache/models/F1-<run>/)")
    ap.add_argument("--out", type=Path, default=config.BUNDLE_DIR)
    ap.add_argument("--check", action="store_true", help="compare the bundle with the in-repo method")
    ap.add_argument("--dataset", default="realistic",
                    help="dataset(s) used by --check (F1: comma-separated eval sets, dev split)")
    ap.add_argument("--keep-rejected", action="store_true",
                    help="also export the glyphs the manual icon review rejected")
    ap.add_argument("--precision", default="fp16", choices=bundle.F1_PRECISIONS, help="F1's ONNX encoder")
    ap.add_argument("--min-prob", type=float, default=0.2,
                    help="F1 gate: show the top-1 when P(acceptable) on silver is at least this")
    ap.add_argument("--onnx-dir", type=Path, default=None)
    ap.add_argument("--hf-repo", default=None,
                    help=f"Hugging Face repo the encoder is uploaded to (default {HF_USER}/task-icon-encoder-e5-<size>-interim)")
    ap.add_argument("--revision", default="main", help="the repo revision the manifest's URLs pin")
    ap.add_argument("--rerank", default=None, help="F1 + this run over its top k: a cross-encoder (RR@<x>, format 2) or a "
                         "glyph tower (GLY@<x>, format 3)")
    ap.add_argument("--rerank-precision", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--rerank-repo", default=None,
                    help=f"Hugging Face repo of the second stage (default {RERANK_REPO}, a glyph tower: {GLYPH_REPO})")
    ap.add_argument("--rerank-revision", default="main")
    ap.add_argument("--check-n", type=int, default=1000,
                    help="--rerank --check: dev tasks in the fixed subset (0: all of dev)")
    ap.add_argument("--check-only", nargs="?", const="all", choices=["all", "second", "bundle"],
                    help="run --check on the bundle in --out, no export; `second` (the second stage alone) "
                         "and `bundle` (the whole) are separate processes' work when memory is short")
    args = ap.parse_args(argv)

    if args.rerank:
        if args.method != "F1" or not args.run:
            ap.error("--rerank needs --method F1 --run <tag>")
        if not args.check_only:
            manifest = export_blend_bundle(args)
            size = sum(p.stat().st_size for p in args.out.iterdir()) / 1e6
            print(f"wrote {args.out} ({manifest['tag']}, {size:.1f} MB)")
        if args.check or args.check_only:
            part = args.check_only or "all"
            if part != "bundle":
                (check_glyph if args.rerank.startswith("GLY") else check_ce)(args.out)
            if part != "second":
                check_blend(args.out, args.check_n)
        return
    if args.method == "F1":
        if not args.run:
            ap.error("--method F1 needs --run")
        manifest = export_f1_bundle(args)
    else:
        manifest = bundle.export(args.out, export_icons(args.keep_rejected), bundle.OnnxEncoder(),
                                 method=args.method, source=f"task-concept-retrieval@{_git_rev()}")
    size = sum(p.stat().st_size for p in args.out.iterdir()) / 1e6
    print(f"wrote {args.out} ({manifest['tag']}, {size:.1f} MB)")
    if args.check:
        if args.method == "F1":
            check_f1(args.run, args.out, args.dataset.split(","))
        else:
            check(args.method, args.out, args.dataset, args.keep_rejected)


if __name__ == "__main__":
    main()
