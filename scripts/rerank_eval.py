#!/usr/bin/env python3
"""Round 7 on the Mac: rerank the first stage's top 20 on silver dev with a second stage
(docs/reranker-plan.md "Round 7"), and store the result as a silver method.

    python scripts/rerank_eval.py first [--first F1@all-large-para-all3k-vkd2]   # top 20 per dev task
    python scripts/rerank_eval.py check --model RR0@bge [--n 30]       # MPS scores = CPU scores?
    python scripts/rerank_eval.py score --model RR@bge [--cands first|vlm] [--device mps]
    python scripts/rerank_eval.py sweep [--model RR@bge]               # blend weight, chosen on held-out halves
    python scripts/rerank_eval.py latency --model RR@bge [--n 30] [--device cpu]
    python scripts/rerank_eval.py report                               # results/rerank/<date>.md

Models (--model):
  RR@<x>, SET@<x>, PW@<x>   a trained run, imported to .cache/models/<RR-x> by f1_data.py import
  RR0@mini, RR0@bge, RR0@qwen   the untrained base models (zero-shot)
  ID                        the first stage itself (a check: must equal its stored ranking)
Candidates (--cands):
  first   the first stage's top 20 by max(title view, parent view), as silver's pfuse-max;
          stored as <model>.v2+pfuse-max. A set / pw model always uses its own first stage
          (rr_meta.json "first"); --first picks the cross-encoders' (default the big model).
  vlm     the 20 icons the VLM reranked on dev (F1@all-large-all3k.v2+parent's top 20,
          data/private/vlm/topk/dev.jsonl): the same lists, for a direct comparison with
          VLM@all-large-all3k; stored as <model>.v2+vlm20.

The stored rankings go next to the first stage's own (the newest silver folder holding it),
so silver_eval.py merges them and grade_unjudged.py can grade their unjudged picks. Pair
scores are cached per model in .cache/rerank/<model>.jsonl (resumable: a stopped run goes
on where it was). Private: dev tasks include Personal text, which never leaves the Mac.

Scoring runs a task's 20 pairs as one batch, as the agenda would. On CPU a base-size model
takes seconds per task, so `score` defaults to MPS (inference only; never train on MPS),
after `check` has shown that MPS and CPU agree on a sample. `latency` measures CPU time per
task, the deployment cost.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from argparse import Namespace
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from tcr import config, silver  # noqa: E402
from tcr.data import load_icons  # noqa: E402
from tcr.datasets import read_jsonl, write_jsonl  # noqa: E402
from tcr.finetune import MODELS_DIR, icon_doc  # noqa: E402
from tcr.org_tasks import query_text  # noqa: E402

WORK = config.PRIVATE_DIR / "rerank"
CACHE = config.CACHE_DIR / "rerank"
OUT = config.RESULTS_DIR / "rerank"
FIRST = "F1@all-large-para-all3k-vkd2"
VLM_FIRST = "F1@all-large-all3k.v2+parent"
VLM_LABEL = "VLM@all-large-all3k.v2+parent"
K = 20
EXTRA = ("g1", "g2", "g3", "g4", "g5", "g6")
ZERO_SHOT = {"RR0@mini": ("ce", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"),
             "RR0@bge": ("ce", "BAAI/bge-reranker-v2-m3"),
             "RR0@qwen": ("qwen", "Qwen/Qwen3-Reranker-0.6B")}


def _train_rerank():
    spec = importlib.util.spec_from_file_location("train_rerank", ROOT / "scripts" / "train_rerank.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dev_tasks() -> tuple:
    """Every dev task with gold (judge + g1-g6), and its gold, per dataset."""
    from silver_eval import dev_tasks as _dev
    golds = silver.with_extra({d: silver.eval_gold(d) for d in silver.EVAL_RUNS}, list(EXTRA))
    tasks = {d: _dev(d, golds[d]) for d in silver.EVAL_RUNS}
    return tasks, golds


def first_path(first: str) -> Path:
    return WORK / "first" / f"{first}.jsonl"


# --- the first stage -------------------------------------------------------------------

def cmd_first(a) -> None:
    """Each dev task's title and parent query vectors and the first stage's top K by max of
    the two views' cosines (silver's pfuse-max), batch-encoded."""
    from tcr.finetune import MAX_QUERY_LEN, QUERY_PREFIX
    from tcr.methods import build_method
    os.environ.setdefault("TCR_F1_THREADS", str(a.threads))
    tasks, golds = dev_tasks()
    m = build_method(a.first, load_icons(version="v2"))
    rows, texts = [], []
    for d, ts in tasks.items():
        for t in ts:
            title = query_text(t["title"])
            parent = query_text(t["title"], parents=t["parents"]) if t.get("parents") else None
            rows.append({"dataset": d, "task_id": t["id"], "title": title, "parent": parent})
            texts += [title] + ([parent] if parent else [])
    t0 = time.time()
    V = m.enc.encode([QUERY_PREFIX + x for x in texts], MAX_QUERY_LEN, batch=32)
    print(f"{a.first}: {len(texts)} texts encoded in {time.time() - t0:.0f} s", file=sys.stderr)
    vec = dict(zip(texts, V))
    out, qt, qp = [], [], []
    for r in rows:
        vt = vec[r["title"]]
        vp = vec[r["parent"]] if r["parent"] else vt
        st, sp = m.matrix @ vt, m.matrix @ vp
        f = np.maximum(st, sp)
        top = np.argsort(-f)[:K]
        out.append({**r, "top": [m.names[i] for i in top], "st": [round(float(st[i]), 5) for i in top],
                    "sp": [round(float(sp[i]), 5) for i in top], "fused": [round(float(f[i]), 5) for i in top]})
        qt.append(vt)
        qp.append(vp)
    p = first_path(a.first)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(p, out)
    np.savez(p.with_suffix(".npz"), task_id=np.array([r["task_id"] for r in out]), qt=np.stack(qt),
             qp=np.stack(qp), names=np.array(m.names), icons=m.matrix)
    # identity check: the stored pfuse-max ranking of the same model
    try:
        from grade_unjudged import stored
        st_rows = {(r["dataset"], r["task_id"]): r["top"] for r in read_jsonl(stored(f"{a.first}.v2+pfuse-max"))}
        same = [st_rows[(r["dataset"], r["task_id"])][:5] == r["top"][:5] for r in out
                if (r["dataset"], r["task_id"]) in st_rows]
        print(f"top-5 equal to the stored {a.first}.v2+pfuse-max: {np.mean(same):.4f} of {len(same)}",
              file=sys.stderr)
    except SystemExit:
        print(f"no stored {a.first}.v2+pfuse-max to compare with", file=sys.stderr)
    hit = {k: np.mean([any(golds[r["dataset"]][r["task_id"]].grades.get(silver.canonical(n), 0) >= 2
                           for n in r["top"][:k]) for r in out]) for k in (1, 5, 10, 20)}
    print(f"-> {p}; hit@k (gold + {','.join(EXTRA)}): " + ", ".join(f"@{k} {v:.3f}" for k, v in hit.items()),
          file=sys.stderr)


def load_first(first: str) -> tuple:
    p = first_path(first)
    if not p.exists():
        sys.exit(f"no {p}: run `rerank_eval.py first --first {first}` first")
    rows = read_jsonl(p)
    z = np.load(p.with_suffix(".npz"))
    return rows, z


def vlm_lists() -> dict:
    """task_id -> the 20 icons the VLM reranked on dev, in the first stage's order."""
    return {r["task_id"]: {"top": r["top"], "fused": r.get("scores")}
            for r in read_jsonl(config.PRIVATE_DIR / "vlm" / "topk" / "dev.jsonl")}


# --- rerankers ---------------------------------------------------------------------------

def model_info(name: str) -> dict:
    if name == "ID":
        return {"kind": "id", "first": FIRST}
    if name in ZERO_SHOT:
        kind, base = ZERO_SHOT[name]
        return {"kind": kind, "base_model": base, "path": None, "lora": 16 if kind == "qwen" else 0,
                "max_len": 256, "max_doc_len": 192, "first": None}
    path = MODELS_DIR / name.replace("@", "-")
    meta = path / "rr_meta.json"
    if not meta.exists():
        sys.exit(f"no {meta}: import the run first (scripts/f1_bucket.py fetch <tag>)")
    info = json.loads(meta.read_text())
    info["path"] = path
    if info.get("first"):
        info["first"] = info["first"].replace("F1-", "F1@", 1)
    return info


class Reranker:
    """Scores (query text, icon) for a cross-encoder / Qwen run or a zero-shot base, through
    train_rerank.py's PairScorer, so the Mac formats pairs exactly as training did."""

    def __init__(self, name: str, device: str, threads: int):
        import torch
        torch.set_num_threads(threads)
        self.info, self.device = model_info(name), device
        tr = _train_rerank()
        icons = load_icons(version="v2")
        self.names = [ic.name for ic in icons]
        self.idx = {n: i for i, n in enumerate(self.names)}
        docs = [icon_doc(ic) for ic in icons]
        i = self.info
        if i["kind"] == "qwen":
            a = Namespace(kind="qwen", model=i["base_model"], init=str(i["path"]) if i["path"] else None,
                          lora=i["lora"] if i["path"] else 0, checkpointing=False,
                          max_len=i["max_len"], max_doc_len=i["max_doc_len"])
        else:
            a = Namespace(kind="ce", model=str(i["path"]) if i["path"] else i["base_model"], init=None, lora=0,
                          checkpointing=False, max_len=i["max_len"], max_doc_len=i["max_doc_len"])
        self.scorer = tr.PairScorer(a, docs, device, train=False)
        self.scorer.model.eval()
        self.torch = torch

    def score(self, text: str, icons: list) -> list:
        with self.torch.inference_mode():
            v = self.scorer([text] * len(icons), [self.idx[n] for n in icons])
        return [round(float(x), 5) for x in v.cpu().numpy()]


class SetModel:
    """A set / pw run over its own first stage's vectors (rerank_eval.py first --first ...)."""

    def __init__(self, name: str):
        import torch
        tr = _train_rerank()
        self.info = model_info(name)
        i = self.info
        self.model = tr.SetReranker(i["d"], i["hidden"], i["layers"], feats=i["feats"],
                                    attend=i["kind"] == "set")
        self.model.load_state_dict(torch.load(i["path"] / "model.pt", map_location="cpu"))
        self.model.eval()
        rows, z = load_first(i["first"])
        self.at = {str(t): j for j, t in enumerate(z["task_id"])}
        self.qt, self.qp, self.I = z["qt"], z["qp"], z["icons"]
        self.idx = {str(n): j for j, n in enumerate(z["names"])}
        self.torch = torch

    def score(self, task_id: str, icons: list) -> list:
        t = self.torch
        j = self.at[task_id]
        E = t.tensor(self.I[[self.idx[n] for n in icons]])[None]
        qt, qp = t.tensor(self.qt[j])[None], t.tensor(self.qp[j])[None]
        st, sp = (E * qt[:, None]).sum(-1), (E * qp[:, None]).sum(-1)
        s = t.stack([st, sp, t.maximum(st, sp)], -1)
        with t.inference_mode():
            v = self.model(qt, qp, E, s, t.ones(1, len(icons), dtype=t.bool))[0]
        return [round(float(x), 5) for x in v.numpy()]


def cache_path(model: str) -> Path:
    return CACHE / f"{model.replace('@', '-')}.jsonl"


def load_cache(model: str) -> dict:
    out = {}
    p = cache_path(model)
    if p.exists():
        for r in read_jsonl(p):
            out.setdefault(r["task_id"], {}).update(r["scores"])
    return out


def label_of(model: str, cands: str) -> str:
    return f"{model}.v2+" + ("pfuse-max" if cands == "first" else "vlm20")


def cmd_score(a) -> None:
    info = model_info(a.model)
    set_kind = info["kind"] in ("set", "pw")
    first = info["first"] if set_kind else a.first
    if set_kind and a.cands != "first":
        sys.exit("a set / pw model reranks its own first stage's top 20 only (--cands first)")
    rows, _ = load_first(first)
    lists = vlm_lists() if a.cands == "vlm" else None
    tasks, golds = dev_tasks()
    if a.subset:
        rows = subset(rows, a.subset)
    cache = load_cache(a.model)
    scorer = None
    if info["kind"] == "id":
        pass
    elif set_kind:
        scorer = SetModel(a.model)
    else:
        scorer = Reranker(a.model, a.device, a.threads)
    CACHE.mkdir(parents=True, exist_ok=True)
    out, per, t0, done, ms = [], {}, time.time(), 0, []
    with open(cache_path(a.model), "a", encoding="utf-8") as fc:
        for n, r in enumerate(rows):
            if lists is not None:
                if r["task_id"] not in lists:
                    continue
                cand, first_s = lists[r["task_id"]]["top"], lists[r["task_id"]]["fused"]
            else:
                cand, first_s = r["top"], r["fused"]
            if info["kind"] == "id":
                s = list(first_s)
            else:
                have = cache.get(r["task_id"], {})
                todo = [c for c in cand if c not in have]
                if set_kind and todo:          # a set model's scores depend on the whole list
                    todo, have = list(cand), {}
                if todo:
                    t1 = time.time()
                    v = (scorer.score(r["task_id"], todo) if set_kind
                         else scorer.score(r["parent"] or r["title"], todo))
                    if len(todo) == len(cand):
                        ms.append((time.time() - t1) * 1000)
                    new = dict(zip(todo, v))
                    have = {**have, **new}
                    cache.setdefault(r["task_id"], {}).update(new)
                    fc.write(json.dumps({"task_id": r["task_id"], "scores": new}) + "\n")
                    fc.flush()
                    done += 1
                s = [have[c] for c in cand]
            s = list(final_scores(info, np.array(s, dtype=float), np.array(first_s, dtype=float)))
            if a.blend:
                s = list(blend(np.array(s), np.array(first_s, dtype=float), a.blend))
            order = np.argsort(-np.asarray(s), kind="stable")
            top = [cand[i] for i in order]
            g = golds[r["dataset"]][r["task_id"]]
            per.setdefault(r["dataset"], {})[r["task_id"]] = silver.task_metrics(g, top)
            out.append({"task_id": r["task_id"], "dataset": r["dataset"], "top": top[:10],
                        "scores": [s[i] for i in order[:10]], "signal": float(max(s))})
            if (n + 1) % 200 == 0:
                el = time.time() - t0
                print(f"{a.model}: {n + 1}/{len(rows)} tasks ({done} scored now) in {el / 60:.1f} min",
                      file=sys.stderr)
    label = (label_of(a.model, a.cands) + (f"~b{a.blend}" if a.blend else "")
             + (f"~sub{a.subset}" if a.subset else ""))
    from grade_unjudged import stored
    folder = stored(f"{first}.v2+pfuse-max").parent
    write_jsonl(folder / f"{label}.jsonl", out)
    pooled = {f"{d}/{t}": m for d, x in per.items() for t, m in x.items()}
    agg = silver.aggregate(pooled)
    lat = f"; {np.median(ms):.0f} ms median per task on {a.device}" if ms else ""
    print(f"{label}: nDCG@5 {agg['ndcg5']:.4f} hit@1 {agg['hit1']:.4f} (ub {agg['hit1_ub']:.4f}, "
          f"judged@1 {agg['judged1']:.3f}) over {agg['n']} tasks{lat} -> {folder / label}.jsonl",
          file=sys.stderr)


def subset(rows: list, n: int) -> list:
    """A fixed subset of n dev tasks, proportional per dataset, in a hash order (the same
    tasks for every model, so slow models are compared on one set)."""
    import hashlib
    by_d: dict = {}
    for r in rows:
        by_d.setdefault(r["dataset"], []).append(r)
    out = []
    for d, rs in by_d.items():
        k = round(n * len(rs) / len(rows))
        out += sorted(rs, key=lambda r: hashlib.sha1(f"rr-sub:{r['task_id']}".encode()).hexdigest())[:k]
    return out


def zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-9)


def blend(s: np.ndarray, f: np.ndarray, w: float) -> np.ndarray:
    """w × the reranker's z-scores + (1 - w) × the first stage's, within the list."""
    return w * zscore(s) + (1 - w) * zscore(f)


def final_scores(info: dict, raw: np.ndarray, f: np.ndarray) -> np.ndarray:
    """A model's score for a list: the raw pair scores, plus β × the first stage's z-scores
    for a residual run (trained as a correction to the first stage, rr_meta "beta")."""
    if info.get("residual"):
        return raw + info["beta"] * zscore(f)
    return raw


# --- the blend weight, chosen honestly ---------------------------------------------------

GRID = [round(float(w), 2) for w in np.arange(0.05, 0.751, 0.05)]


def half_of(task_id: str) -> int:
    import hashlib
    return int(hashlib.sha1(f"rr-fold:{task_id}".encode()).hexdigest(), 16) % 2


def cmd_sweep(a) -> None:
    """For each cached cross-encoder: blend it with the first stage at each weight in GRID.
    The weight is chosen on one half of the dev tasks and scored on the other (then the
    halves swap), so the stored ranking <label>~bcv is an honest held-out number; the
    in-sample best weight is printed beside it for reference. Uses the pair cache only."""
    from grade_unjudged import stored
    rows, _ = load_first(FIRST)
    tasks, golds = dev_tasks()
    models = [a.model] if a.model else sorted(
        p.stem.replace("-", "@", 1) for p in CACHE.glob("RR*.jsonl"))
    folder = stored(f"{FIRST}.v2+pfuse-max").parent
    for model in models:
        info = model_info(model)
        if info["kind"] not in ("ce", "qwen"):
            continue
        cache = load_cache(model)
        lists = [r for r in rows if all(c in cache.get(r["task_id"], {}) for c in r["top"])]
        if not lists:
            print(f"{model}: nothing cached", file=sys.stderr)
            continue
        key = lambda r: f"{r['dataset']}/{r['task_id']}"  # noqa: E731

        def metrics(r, w):
            cand, f = r["top"], np.array(r["fused"], float)
            s = f if w == 0 else blend(final_scores(info, np.array([cache[r["task_id"]][c] for c in cand]), f), f, w)
            order = np.argsort(-s, kind="stable")
            return silver.task_metrics(golds[r["dataset"]][r["task_id"]], [cand[i] for i in order]), order

        per_w = {w: {key(r): metrics(r, w)[0] for r in lists} for w in [0.0] + GRID}
        mean = lambda pt, ks: np.mean([pt[k]["ndcg5"] for k in ks])  # noqa: E731
        halves = [[key(r) for r in lists if half_of(r["task_id"]) == h] for h in (0, 1)]
        chosen = [max(GRID, key=lambda w: mean(per_w[w], halves[1 - h])) for h in (0, 1)]
        cv = {k: per_w[chosen[h]][k] for h in (0, 1) for k in halves[h]}
        best = max(GRID, key=lambda w: mean(per_w[w], list(per_w[0.0])))
        suffix = f"~sub{len(lists)}" if len(lists) < len(rows) else ""
        label = f"{label_of(model, 'first')}~bcv{suffix}"
        out = []
        for r in lists:
            w = chosen[half_of(r["task_id"])]
            _, order = metrics(r, w)
            cand = r["top"]
            out.append({"task_id": r["task_id"], "dataset": r["dataset"], "top": [cand[i] for i in order[:10]],
                        "scores": [], "signal": 0.0, "w": w})
        write_jsonl(folder / f"{label}.jsonl", out)
        p = silver.paired(cv, per_w[0.0])
        g = silver.aggregate(cv)
        curve = " ".join(f"{w}:{mean(per_w[w], list(per_w[0.0])):.4f}" for w in GRID)
        print(f"{label}: weights chosen per half {chosen}; held-out nDCG@5 {g['ndcg5']:.4f} hit@1 "
              f"{g['hit1']:.4f}, Δ {p['d_ndcg5']:+.4f} [{p['d_ndcg5_ci'][0]:+.4f}, {p['d_ndcg5_ci'][1]:+.4f}] "
              f"vs the first stage's {mean(per_w[0.0], list(per_w[0.0])):.4f} over {g['n']} tasks; "
              f"in-sample best w {best} ({mean(per_w[best], list(per_w[0.0])):.4f})\n  curve {curve}",
              file=sys.stderr)
        OUT.mkdir(parents=True, exist_ok=True)
        with open(OUT / "sweep.jsonl", "a", encoding="utf-8") as fs:
            fs.write(json.dumps({"label": label, "n": g["n"], "chosen": chosen, "best": best,
                                 "ndcg5": round(g["ndcg5"], 4), "hit1": round(g["hit1"], 4), "vs_first": p,
                                 "date": date.today().isoformat()}) + "\n")


# --- checks and latency ------------------------------------------------------------------

def _sample(n: int) -> list:
    rows, _ = load_first(FIRST)
    rng = np.random.default_rng(0)
    return [rows[i] for i in rng.choice(len(rows), min(n, len(rows)), replace=False)]


def cmd_check(a) -> None:
    """Scores of the same pairs on CPU and on MPS: max difference, rank agreement."""
    sample = _sample(a.n)
    res = {}
    for dev in ("cpu", "mps"):
        rr = Reranker(a.model, dev, a.threads)
        t0 = time.time()
        res[dev] = [rr.score(r["parent"] or r["title"], r["top"]) for r in sample]
        print(f"{dev}: {(time.time() - t0) / len(sample) * 1000:.0f} ms per task", file=sys.stderr)
        del rr
    diff = max(abs(x - y) for c, m in zip(res["cpu"], res["mps"]) for x, y in zip(c, m))
    same1 = np.mean([int(np.argmax(c) == np.argmax(m)) for c, m in zip(res["cpu"], res["mps"])])
    same5 = np.mean([list(np.argsort(c)[::-1][:5]) == list(np.argsort(m)[::-1][:5])
                     for c, m in zip(res["cpu"], res["mps"])])
    print(f"{a.model}: max |cpu - mps| {diff:.5f}; same top-1 {same1:.3f}, same top-5 {same5:.3f} "
          f"over {len(sample)} tasks", file=sys.stderr)


def cmd_latency(a) -> None:
    """Wall time per task (its 20 pairs in one batch) on --device, after a warm-up."""
    sample = _sample(a.n + 3)
    info = model_info(a.model)
    if info["kind"] in ("set", "pw"):
        sm = SetModel(a.model)
        f = lambda r: sm.score(r["task_id"], r["top"])  # noqa: E731
    else:
        rr = Reranker(a.model, a.device, a.threads)
        f = lambda r: rr.score(r["parent"] or r["title"], r["top"])  # noqa: E731
    for r in sample[:3]:
        f(r)
    ms = []
    for r in sample[3:]:
        t0 = time.time()
        f(r)
        ms.append((time.time() - t0) * 1000)
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    rec = {"model": a.model, "device": a.device, "threads": a.threads, "n": len(ms),
           "p50_ms": round(float(np.median(ms)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1),
           "peak_rss_gb": round(rss, 2), "date": date.today().isoformat()}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "latency.jsonl", "a", encoding="utf-8") as fl:
        fl.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), file=sys.stderr)


# --- report ------------------------------------------------------------------------------

def cmd_report(a) -> None:
    """Every stored reranking (and its first stage and the VLM) on gold + g1-g6: nDCG@5,
    hit@1, its upper bound, judged@1, and Δ against the first stage on the same tasks."""
    from grade_unjudged import stored
    tasks, golds = dev_tasks()
    folder = stored(f"{FIRST}.v2+pfuse-max").parent
    labels = sorted(p.stem for p in folder.glob("*.jsonl")
                    if p.stem.startswith(("RR", "SET@", "PW@", "ID.")))

    def per_task(label: str) -> dict:
        p = folder / f"{label}.jsonl"
        if not p.exists():
            p = stored(label)
        out = {}
        for r in read_jsonl(p):
            g = golds.get(r["dataset"], {}).get(r["task_id"])
            if g is not None and r["task_id"] in {t["id"] for t in tasks[r["dataset"]]}:
                out[f"{r['dataset']}/{r['task_id']}"] = silver.task_metrics(g, r["top"])
        return out

    base = {"pfuse-max": per_task(f"{FIRST}.v2+pfuse-max"), "vlm20": per_task(VLM_FIRST)}
    small = per_task("F1@all-kd-final-vkd2.v2+pfuse-max")
    lines = [f"# Round 7 rerankers, {date.today().isoformat()}", "",
             f"Silver dev, gold = judge + {', '.join(EXTRA)}. Δ against the first stage on the same "
             f"tasks (bootstrap 95%), hit@1 wins / losses. pfuse-max: {FIRST}'s top 20 (title and parent "
             f"views fused by max; a set model on the small model: F1@all-kd-final-vkd2's); vlm20: the VLM's 20 icons "
             f"({VLM_FIRST}'s top 20). ~bcv: the reranker's and the first stage's z-scores blended, the weight "
             f"chosen on the other half of dev (`sweep`; held out); ~sub<n>: the fixed subset. Aggregates only.", "",
             "| method | n | nDCG@5 | hit@1 | hit@1 ub | judged@1 | Δ nDCG@5 vs first stage | hit@1 w / l |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    rows = [(f"{FIRST}.v2+pfuse-max", base["pfuse-max"], None), ("F1@all-kd-final-vkd2.v2+pfuse-max", small, None),
            (VLM_FIRST, base["vlm20"], None), (VLM_LABEL, per_task(VLM_LABEL), base["vlm20"])]
    for lab in labels:
        model = lab.split(".v2+")[0]
        first = FIRST
        if model.startswith(("SET@", "PW@")):
            meta = MODELS_DIR / model.replace("@", "-") / "rr_meta.json"
            if meta.exists():
                first = json.loads(meta.read_text())["first"].replace("F1-", "F1@", 1)
        ref = base["vlm20"] if "+vlm20" in lab else (small if first == "F1@all-kd-final-vkd2" else base["pfuse-max"])
        rows.append((lab, per_task(lab), ref))
    summary = {}
    for lab, pt, ref in rows:
        g = silver.aggregate(pt)
        cmp = ""
        if ref is not None:
            p = silver.paired(pt, ref)
            cmp = (f"{p['d_ndcg5']:+.3f} [{p['d_ndcg5_ci'][0]:+.3f}, {p['d_ndcg5_ci'][1]:+.3f}] | "
                   f"{p['hit1_only_a']} / {p['hit1_only_b']}, p = {p['mcnemar_p']}")
            summary[lab] = {**g, "vs_first": p}
        else:
            cmp = "| "
            summary[lab] = g
        lines.append(f"| {lab} | {g['n']} | {g['ndcg5']:.3f} | {g['hit1']:.3f} | {g['hit1_ub']:.3f} | "
                     f"{g['judged1']:.3f} | {cmp} |")
    lat = read_jsonl(OUT / "latency.jsonl") if (OUT / "latency.jsonl").exists() else []
    if lat:
        lines += ["", "Latency per task (its 20 pairs in one batch):", "",
                  "| model | device | threads | p50 ms | p95 ms | peak RSS GB |", "|---|---|---:|---:|---:|---:|"]
        lines += [f"| {r['model']} | {r['device']} | {r['threads']} | {r['p50_ms']} | {r['p95_ms']} | "
                  f"{r['peak_rss_gb']} |" for r in lat]
    OUT.mkdir(parents=True, exist_ok=True)
    tag = date.today().isoformat()
    (OUT / f"{tag}.md").write_text("\n".join(lines) + "\n")
    (OUT / f"{tag}.json").write_text(json.dumps({"date": tag, "methods": summary, "latency": lat}, indent=1))
    print("\n".join(lines))
    print(f"-> {OUT / tag}.md / .json", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["first", "check", "score", "sweep", "latency", "report"])
    ap.add_argument("--first", default=FIRST, help="first stage for `first` and the cross-encoders")
    ap.add_argument("--model", help="RR@x, SET@x, PW@x, RR0@mini|bge|qwen, or ID")
    ap.add_argument("--cands", default="first", choices=["first", "vlm"])
    ap.add_argument("--device", default=None, help="score: mps (default), latency: cpu (default)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n", type=int, default=30, help="check / latency: tasks")
    ap.add_argument("--subset", type=int, default=0,
                    help="score: only a fixed subset of this many dev tasks (slow models), stored as <label>~sub<n>")
    ap.add_argument("--blend", type=float, default=0.0,
                    help="score: w × reranker z-score + (1 - w) × first stage's, stored as <label>~b<w>")
    a = ap.parse_args()
    if a.device is None:
        a.device = "cpu" if a.cmd == "latency" else "mps"
    if a.cmd in ("check", "score", "latency") and not a.model:
        ap.error(f"{a.cmd} needs --model")
    {"first": cmd_first, "check": cmd_check, "score": cmd_score, "sweep": cmd_sweep,
     "latency": cmd_latency, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
