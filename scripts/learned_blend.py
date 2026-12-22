#!/usr/bin/env python3
"""Round 7, reranker-plan.md §10 item 3 (§13): a learned blend of the first stage and the
second stages, in place of the grid-searched weights of `rerank_eval.py sweep` / `sweep3`.

Each dev task has the first stage's top 20 (rerank_eval.py `first`). Every candidate gets a
row of scalars: the first stage's cosines and their z-scores within the list, its rank, which
view won, the list's full-catalog confidence, the icon's usefulness prior, and the rerankers'
z-scores (their pair caches, rerank_eval.py `score`). A per-candidate scorer, linear or a
small MLP, is trained listwise (ListNet against the silver grades) on one half of dev and
scores the other half, then the halves swap: the same halves as `sweep`, so the numbers are
held out and comparable with `~bcv` and `~bcv3`.

    python scripts/learned_blend.py                       # every variant, full dev
    python scripts/learned_blend.py --variants lin2,mlp --gly GLY@so
    python scripts/learned_blend.py --report-only         # rewrite the report from lblend.jsonl

Variants (VARIANTS below): lin2 / lin3 reproduce the grid blends (a check of the pipeline),
mlp-first reorders with the first stage's own features only, mlp adds mini-soft and a GLY
arm, lin-all / mlp-all every full-dev reranker, and lin-sub1k / mlp-sub1k add bge-soft and
qwen-soft on the 1,000-task subset where those were scored.

A variant that uses the GLY arm is named after it (lin3-so for --gly GLY@so). Stores each
as a silver ranking LB@<variant>.v2+pfuse-max~cf next to the first stage's, a line
in results/rerank/lblend.jsonl, and the report results/rerank/<date>-lblend.md (aggregates
only). Private: dev includes Personal text; nothing leaves the Mac. CPU, seconds.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from tcr import silver  # noqa: E402
from tcr.datasets import write_jsonl  # noqa: E402

FIRST_FEATS = ["z_fused", "z_st", "z_sp", "fused", "gap_top1", "rank", "parent_won", "view_gap",
               "has_parent", "first_z", "prior"]
MINI = "RR@mini-soft"
ALL_FULL = ["RR@mini", "RR@mini-vlm", "RR@mini-res", "RR@mini-soft", "RR@mini-soft-gly",
            "GLY@sb", "GLY@sb-img", "GLY@sb-vlm", "GLY@so"]
SLOW = ["RR@bge-soft", "RR@qwen-soft"]


def VARIANTS(gly: str) -> dict:
    """name -> (feature columns, hidden width (0 = linear), subset size (0 = full dev))."""
    z = lambda m: f"z:{m}"  # noqa: E731
    return {
        "lin2": (["z_fused", z(MINI)], 0, 0),
        "lin3": (["z_fused", z(MINI), z(gly)], 0, 0),
        "mlp-first": (FIRST_FEATS, 32, 0),
        "mlp": (FIRST_FEATS + [z(MINI), z(gly)], 32, 0),
        "lin-all": (["z_fused"] + [z(m) for m in ALL_FULL], 0, 0),
        "mlp-all": (FIRST_FEATS + [z(m) for m in ALL_FULL], 32, 0),
        "lin-sub1k": (["z_fused", z(MINI), z(gly)] + [z(m) for m in SLOW], 0, 1000),
        "mlp-sub1k": (FIRST_FEATS + [z(MINI), z(gly)] + [z(m) for m in SLOW], 32, 1000),
    }


# --- the model and its training (plain PyTorch; no project imports) -----------------------

class Scorer(nn.Module):
    """One score per candidate from its feature row: linear, or a 2-layer MLP."""

    def __init__(self, d: int, hidden: int = 0, dropout: float = 0.1):
        super().__init__()
        if hidden:
            self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, 1))
        else:
            self.net = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (lists, 20, d) -> (lists, 20)
        return self.net(x).squeeze(-1)


def listnet(scores: torch.Tensor, grades: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Cross-entropy between softmax(grades / tau) and softmax(scores), per list, averaged."""
    target = torch.softmax(grades / tau, dim=-1)
    return -(target * torch.log_softmax(scores, dim=-1)).sum(-1).mean()


def ndcg5_in_list(scores: np.ndarray, grades: np.ndarray) -> float:
    """Mean nDCG@5 with the ideal taken within the list (for early stopping only; the
    reported numbers use the silver metric, whose ideal also counts gold outside the 20)."""
    disc = 1 / np.log2(np.arange(2, 7))
    order = np.argsort(-scores, axis=1, kind="stable")[:, :5]
    gain = (2.0 ** np.take_along_axis(grades, order, 1) - 1) @ disc
    best = np.sort(grades, axis=1)[:, ::-1][:, :5]
    ideal = (2.0 ** best - 1) @ disc
    ok = ideal > 0
    return float((gain[ok] / ideal[ok]).mean()) if ok.any() else 0.0


def fit(X: np.ndarray, G: np.ndarray, hidden: int, seed: int, max_steps: int = 400,
        inner: float = 0.15, lr: float | None = None, wd: float = 1e-4) -> tuple:
    """Train on lists X (n, 20, d) with grades G (n, 20). An inner split picks the number of
    full-batch steps; the model is then retrained on all n lists for that many. Lists with
    no positive grade carry no listwise signal and are left out. Returns (model, mean, std,
    steps): the features are standardized with the training lists' statistics."""
    keep = G.max(1) > 0
    X, G = X[keep], G[keep]
    mu = X.reshape(-1, X.shape[-1]).mean(0)
    sd = X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    Xs = (X - mu) / sd
    lr = lr or (3e-3 if hidden else 1e-2)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(Xs))
    n_in = max(1, int(len(Xs) * inner))
    tr, va = perm[n_in:], perm[:n_in]

    def train(idx, steps, val=None):
        torch.manual_seed(seed)
        m = Scorer(X.shape[-1], hidden)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
        xt, gt = torch.tensor(Xs[idx], dtype=torch.float32), torch.tensor(G[idx], dtype=torch.float32)
        curve = []
        for step in range(1, steps + 1):
            m.train()
            opt.zero_grad()
            listnet(m(xt), gt).backward()
            opt.step()
            if val is not None and step % 10 == 0:
                m.eval()
                with torch.no_grad():
                    s = m(torch.tensor(Xs[val], dtype=torch.float32)).numpy()
                curve.append((ndcg5_in_list(s, G[val]), step))
        return m, curve

    _, curve = train(tr, max_steps, va)
    best = max(curve, key=lambda c: (round(c[0], 4), -c[1]))[1]
    model, _ = train(np.arange(len(Xs)), best)
    model.eval()
    return model, mu, sd, best


def predict(model: Scorer, mu: np.ndarray, sd: np.ndarray, X: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model(torch.tensor((X - mu) / sd, dtype=torch.float32)).numpy()


def zrows(s: np.ndarray) -> np.ndarray:
    return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)


def cross_fit(X: np.ndarray, G: np.ndarray, half: np.ndarray, hidden: int, seeds: int = 5) -> dict:
    """Train on one half, score the other, swap. Each half's score is the mean of `seeds`
    models' within-list z-scores. Returns the held-out scores (n, 20), the models per half,
    and the indices each half's models trained on (never the ones they scored)."""
    S = np.zeros(G.shape)
    models, trained_on = {}, {}
    for h in (0, 1):
        tr, te = np.where(half != h)[0], np.where(half == h)[0]
        ms = [fit(X[tr], G[tr], hidden, seed) for seed in range(seeds)]
        S[te] = np.mean([zrows(predict(m, mu, sd, X[te])) for m, mu, sd, _ in ms], axis=0)
        models[h], trained_on[h] = ms, tr
    return {"scores": S, "models": models, "trained_on": trained_on}


# --- dev lists and their features ----------------------------------------------------------

def _rerank_eval():
    import rerank_eval
    return rerank_eval


def build(rerankers: list, n_subset: int = 0) -> tuple:
    """Every dev task's top 20 with all features (FIRST_FEATS + z:<reranker>), the grades of
    the 20 (silver gold + g1-g6; unseen = 0, as the metric counts them), and its Gold.
    Tasks missing any reranker's pair scores are left out (the count is printed)."""
    rr = _rerank_eval()
    from tcr.data import load_icons
    rows, z = rr.load_first(rr.FIRST)
    if n_subset:
        rows = rr.subset(rows, n_subset)
    _, golds = rr.dev_tasks()
    caches = {m: rr.load_cache(m) for m in rerankers}
    infos = {m: rr.model_info(m) for m in rerankers}
    at = {str(t): j for j, t in enumerate(z["task_id"])}
    full = np.maximum(z["icons"] @ z["qt"].T, z["icons"] @ z["qp"].T)        # (icons, tasks)
    first_z = (full.max(0) - full.mean(0)) / full.std(0)
    prior = {ic.name: ic.usefulness for ic in load_icons(version="v2")}
    names = FIRST_FEATS + [f"z:{m}" for m in rerankers]
    lists, X, G, missing = [], [], [], 0
    for r in rows:
        tid, cand = r["task_id"], r["top"]
        g = golds[r["dataset"]].get(tid)
        if g is None:
            continue
        if any(c not in caches[m].get(tid, {}) for m in rerankers for c in cand):
            missing += 1
            continue
        st, sp, f = (np.array(r[k], float) for k in ("st", "sp", "fused"))
        cols = {
            "z_fused": rr.zscore(f), "z_st": rr.zscore(st), "z_sp": rr.zscore(sp), "fused": f,
            "gap_top1": f - f.max(), "rank": np.arange(len(cand)) / (len(cand) - 1),
            "parent_won": (sp > st).astype(float), "view_gap": np.abs(st - sp),
            "has_parent": np.full(len(cand), float(bool(r.get("parent")))),
            "first_z": np.full(len(cand), first_z[at[tid]]),
            "prior": np.array([prior.get(c, 0.5) for c in cand]),
        }
        for m in rerankers:
            raw = np.array([caches[m][tid][c] for c in cand], float)
            cols[f"z:{m}"] = rr.zscore(rr.final_scores(infos[m], raw, f))
        X.append(np.stack([cols[n] for n in names], -1))
        G.append([g.grades.get(silver.canonical(c), 0) for c in cand])
        lists.append({"task_id": tid, "dataset": r["dataset"], "top": cand, "gold": g})
    if missing:
        print(f"  {missing} tasks left out: some reranker has no pair scores for them", file=sys.stderr)
    return lists, np.array(X), np.array(G, float), names


# --- evaluation against the grid blends -----------------------------------------------------

def stored_metrics(label: str, keys: set) -> dict:
    """Per-task silver metrics of a stored ranking, on the tasks in `keys`."""
    from grade_unjudged import stored
    from tcr.datasets import read_jsonl
    rr = _rerank_eval()
    folder = stored(f"{rr.FIRST}.v2+pfuse-max").parent
    p = folder / f"{label}.jsonl"
    if not p.exists():
        p = stored(label)
    _, golds = rr.dev_tasks()
    out = {}
    for r in read_jsonl(p):
        k = f"{r['dataset']}/{r['task_id']}"
        if k in keys:
            out[k] = silver.task_metrics(golds[r["dataset"]][r["task_id"]], r["top"])
    return out


def best_bcv3(gly: str) -> str:
    rr = _rerank_eval()
    return f"{rr.label_of(gly, 'first')}+{MINI}~bcv3"


def permutation_importance(lists, X, G, half, res, names, rounds: int = 3) -> dict:
    """The drop in held-out nDCG@5 when one feature is shuffled across lists (rows of the
    same half), averaged over `rounds` shuffles. Within-list nDCG (a ranking signal only)."""
    def held_out(Xp):
        S = np.zeros(G.shape)
        for h, ms in res["models"].items():
            te = half == h
            S[te] = np.mean([zrows(predict(m, mu, sd, Xp[te])) for m, mu, sd, _ in ms], axis=0)
        return ndcg5_in_list(S, G)
    base = held_out(X)
    rng = np.random.default_rng(0)
    out = {}
    for j, n in enumerate(names):
        drops = []
        for _ in range(rounds):
            Xp = X.copy()
            for h in (0, 1):
                idx = np.where(half == h)[0]
                Xp[idx, :, j] = X[rng.permutation(idx), :, j]
            drops.append(base - held_out(Xp))
        out[n] = round(float(np.mean(drops)), 4)
    return out


def run_variant(name: str, cols: list, hidden: int, n_subset: int, gly: str, seeds: int) -> dict:
    rr = _rerank_eval()
    from grade_unjudged import stored
    t0 = time.time()
    rerankers = sorted({c[2:] for c in cols if c.startswith("z:")})
    lists, Xall, G, names = build(rerankers, n_subset)
    X = Xall[:, :, [names.index(c) for c in cols]]
    half = np.array([rr.half_of(lst["task_id"]) for lst in lists])
    res = cross_fit(X, G, half, hidden, seeds)
    for h in (0, 1):   # the guarantee the numbers rest on
        assert not set(res["trained_on"][h]) & set(np.where(half == h)[0])
    per, out = {}, []
    for lst, s in zip(lists, res["scores"]):
        order = np.argsort(-s, kind="stable")
        top = [lst["top"][i] for i in order]
        per[f"{lst['dataset']}/{lst['task_id']}"] = silver.task_metrics(lst["gold"], top)
        out.append({"task_id": lst["task_id"], "dataset": lst["dataset"], "top": top[:10],
                    "scores": [round(float(s[i]), 4) for i in order[:10]], "signal": float(s.max())})
    suffix = f"~sub{len(lists)}" if n_subset else ""
    label = f"LB@{name}.v2+pfuse-max~cf{suffix}"
    write_jsonl(stored(f"{rr.FIRST}.v2+pfuse-max").parent / f"{label}.jsonl", out)
    keys = set(per)
    refs = {"first": stored_metrics(f"{rr.FIRST}.v2+pfuse-max", keys),
            "mini~bcv": stored_metrics(f"{rr.label_of(MINI, 'first')}~bcv", keys)}
    try:
        refs["gly~bcv3"] = stored_metrics(best_bcv3(gly), keys)
    except SystemExit:
        pass
    agg = silver.aggregate(per)
    rec = {"variant": name, "label": label, "cols": cols, "hidden": hidden, "n": agg["n"],
           "ndcg5": agg["ndcg5"], "hit1": agg["hit1"], "hit1_ub": agg.get("hit1_ub"),
           "judged1": agg.get("judged1"), "seeds": seeds, "gly": gly,
           "steps": [[m[3] for m in res["models"][h]] for h in (0, 1)], "vs": {}, "per_dataset": {},
           "date": date.today().isoformat()}
    for ref, pm in refs.items():
        if pm:
            rec["vs"][ref] = {**silver.paired(per, pm), "ref_ndcg5": silver.aggregate(pm)["ndcg5"]}
    for d in sorted({lst["dataset"] for lst in lists}):
        a = {k: v for k, v in per.items() if k.startswith(d + "/")}
        b = {k: v for k, v in refs["mini~bcv"].items() if k.startswith(d + "/")}
        rec["per_dataset"][d] = {"n": len(a), "ndcg5": silver.aggregate(a)["ndcg5"],
                                 "vs_mini~bcv": silver.paired(a, b) if b else {}}
    if hidden == 0:   # weights in standardized units, averaged over seeds and halves
        W = np.mean([m.net.weight.detach().numpy()[0] for h in (0, 1) for m, *_ in res["models"][h]], 0)
        rec["weights"] = {c: round(float(w), 3) for c, w in zip(cols, W)}
    else:
        rec["importance"] = permutation_importance(lists, X, G, half, res, cols)
    rec["seconds"] = round(time.time() - t0, 1)
    v = rec["vs"]
    print(f"{label}: nDCG@5 {rec['ndcg5']:.4f} hit@1 {rec['hit1']:.4f} over {rec['n']} tasks; "
          + "; ".join(f"vs {r} {x['d_ndcg5']:+.4f} [{x['d_ndcg5_ci'][0]:+.4f}, {x['d_ndcg5_ci'][1]:+.4f}]"
                      for r, x in v.items()) + f" ({rec['seconds']} s)", file=sys.stderr)
    return rec


# --- the report -----------------------------------------------------------------------------

def report(recs: list) -> str:
    def ci(x):
        return (f"{x['d_ndcg5']:+.4f} [{x['d_ndcg5_ci'][0]:+.4f}, {x['d_ndcg5_ci'][1]:+.4f}]"
                f" ({x['hit1_only_a']} / {x['hit1_only_b']})") if x else ""
    lines = [f"# The learned blend, {date.today().isoformat()}", "",
             "Silver dev (gold + g1–g6), the first stage's top 20, cross-fitted on the halves of "
             "`rerank_eval.py sweep` (held out). Δ nDCG@5 with a bootstrap 95% interval and hit@1 "
             "wins / losses, against: the first stage; RR@mini-soft's two-way grid blend (`~bcv`, "
             "the deployed recipe); the GLY arm added to it (`~bcv3`). Aggregates only.", "",
             "| variant | n | nDCG@5 | hit@1 | judged@1 | vs first stage | vs mini-soft ~bcv | vs ~bcv3 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in recs:
        v = r["vs"]
        lines.append(f"| {r['variant']} | {r['n']} | {r['ndcg5']:.4f} | {r['hit1']:.4f} | {r.get('judged1', 0):.3f} | "
                     f"{ci(v.get('first'))} | {ci(v.get('mini~bcv'))} | {ci(v.get('gly~bcv3'))} |")
    lines += ["", "Per dataset, Δ against mini-soft's `~bcv`:", "",
              "| variant | " + " | ".join(sorted(recs[0]["per_dataset"])) + " |",
              "|---|" + "---:|" * len(recs[0]["per_dataset"])]
    for r in recs:
        lines.append(f"| {r['variant']} | " + " | ".join(
            f"{x['vs_mini~bcv']['d_ndcg5']:+.4f} [{x['vs_mini~bcv']['d_ndcg5_ci'][0]:+.3f}, "
            f"{x['vs_mini~bcv']['d_ndcg5_ci'][1]:+.3f}]" if x.get("vs_mini~bcv") else ""
            for _, x in sorted(r["per_dataset"].items())) + " |")
    lines += ["", "Linear weights (standardized features) and MLP permutation importance (drop in "
              "held-out within-list nDCG@5 when the feature is shuffled across lists):", ""]
    for r in recs:
        d = r.get("weights") or r.get("importance") or {}
        top = sorted(d.items(), key=lambda kv: -abs(kv[1]))
        lines.append(f"- **{r['variant']}** ({'weights' if 'weights' in r else 'importance'}; "
                     f"steps {r['steps']}): " + ", ".join(f"{k} {v:+.3f}" for k, v in top))
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default="", help="comma-separated (default: all)")
    ap.add_argument("--gly", default="GLY@so", help="the GLY arm in lin3 / mlp / sub1k")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    rr = _rerank_eval()
    log = rr.OUT / "lblend.jsonl"
    if not a.report_only:
        V = VARIANTS(a.gly)
        names = a.variants.split(",") if a.variants else list(V)
        rr.OUT.mkdir(parents=True, exist_ok=True)
        for n in names:
            cols, hidden, sub = V[n]
            if f"z:{a.gly}" in cols:     # the GLY arm is part of the variant's name
                n = f"{n}-{a.gly.split('@')[1]}"
            rec = run_variant(n, cols, hidden, sub, a.gly, a.seeds)
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
    recs = {}
    for line in log.read_text().splitlines():   # the newest record per variant
        r = json.loads(line)
        recs[r["variant"]] = r
    out = rr.OUT / f"{date.today().isoformat()}-lblend.md"
    out.write_text(report(list(recs.values())))
    print(f"-> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
