#!/usr/bin/env python3
"""Train a second-stage reranker (round 7, docs/reranker-plan.md "Round 7") on F1's data
tarball (scripts/f1_data.py). Standalone, like train_f1.py: torch + transformers (+ peft for
the decoder reranker), so it runs unchanged on Kaggle.

    python train_rerank.py --data f1_data --out runs --run RR@mini            # one run
    python train_rerank.py --data f1_data --out runs --run RR@mini-vlm,RR@mini-soft   # a queue
    python train_rerank.py --data f1_data --out runs --run SET@large --models /tmp/ks/models
    python train_rerank.py --data f1_data --out runs --run RR@mini --smoke    # Mac CPU test

A reranker reorders the first stage's top K icons for a task. Four kinds:

  ce    a cross-encoder: reads "task [SEP] icon document" as one text and gives one logit
        (AutoModelForSequenceClassification; mMiniLM or bge-reranker-v2-m3).
  qwen  a decoder reranker (Qwen3-Reranker): the pair in a chat template, scored by
        logit("yes") - logit("no") at the last position; trained with LoRA.
  set   set-wise: a small transformer over frozen first-stage vectors, one token for the
        query and one per candidate, so the candidates attend to each other (they compete).
  pw    the same per-candidate features through an MLP, no attention: what competition adds.
  glyph a CLIP-style scorer (session I): SigLIP 2's text tower reads the task, its image
        tower the icon's glyph (precomputed vectors, or a trained tail of the tower), score =
        temperature × cosine. The only kind that sees the glyph, not the icon's description.
        A cross-encoder can also see it, as picture tokens (--glyph-tokens; PairScorer).
        Session L: the text side may be a cheaper tower projected into another run's glyph
        space (--text-tower, --glyph-from), distilled from that run's text tower over every
        glyph (--kd-teacher), and the score may add late interaction: each task token against
        its best glyph patch (--li).

Training lists (one per training row; no new labels):
  - VLM rows: a row whose task has a VLM list (vlm.jsonl: the big model's top 20, every
    icon graded 0-3 by Argon or Flash). All grades known.
  - judge rows: graded pool / para / adv / mp rows. Candidates: the shipped teacher's top 20
    for the row's view (teacher/<run>.npz) plus up to 4 graded icons it missed. Known: the
    judge's grades (3/2/1) and hard negatives (0); the rest is unknown.
  For set / pw, the candidates are the given first stage's own top 20 (both views, fused by
  max, as silver's pfuse-max), labelled from the VLM list and the judge where they know.

Groups (ce / qwen): a training step reads --group candidates of each list (8, as bge's own
recipe trains with groups of 8-16): the best-graded icon and a random draw of the rest, from
the known icons only with --unknown mask (an unknown one adds no gradient there). A pair
costs as much as an F1 passage, so full lists of 20-24 would take ~10 h per epoch for
bge-reranker-v2-m3 on a T4. Validation always reranks the whole top 20.

Loss: ListNet (cross-entropy between softmax of the model's scores and the gains 2^g - 1,
normalized) over the known icons only (--unknown mask), or over the whole list with the
teacher's softmax mixed into the target (--unknown soft, weight --soft-weight), plus
--bce-weight × a pointwise BCE (grade >= 2) on known icons, for a later gate.

Validation, the same for every kind: pool val rows (no first stage trained on them) with
--first's own top 20 (default the deployed big model, F1-all-large-para-all3k-vkd2: both
views, fused by max), nDCG@5 with gains = grades and unknown icons as misses, as silver
counts them. So every arm needs --first's checkpoint in --models. The base evaluation is the
untrained model (zero-shot; for set / pw the first stage itself, as their last layer starts
at zero), and "first" is the first stage's own order.

Every run writes <out>/<run with @ as ->/: train_log.jsonl, best/ (checkpoint + rr_meta.json),
done.json (same shape as train_f1.py's, so kaggle_session.py and f1_data.py import take it).
A run that ends any other way (diverged, crashed, killed with SIGTERM) writes failed.json
instead: the reason, the step, its best evaluation so far; best/ stays as the last improving
evaluation left it. done.json alone marks success, so a rerun retries a failed run.

fp16 (session H): a training batch whose fp16 scores are not finite is scored again in fp32;
after more than 20 such batches among the last 200, or once the AMP scaler's scale falls
below 1, the run goes on in fp32. A run stops as diverged only after more than 50 non-finite
losses among its last 200 steps. train_log.jsonl records the scores' mean and max |s|, the
scaler's scale, skipped optimizer steps and fp32 retries.
set / pw runs first encode the rows with the first stage (<out>/vectors/<first>.npz, reused).
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

BASE_LANGS = ("en", "es", "ru")
TEACHER = "F1-all-large-all3k"       # the big model whose top 20 the VLM lists hold
K = 20                               # candidates per list at inference
EXTRA = 4                            # graded icons added to a judge list (training only)
QWEN_INSTRUCTION = ("Given a to-do task, judge whether the icon described in the Document is a "
                    "good icon for the task: one that shows at a glance what the task is about")
QWEN_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the "
               "Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
               "<|im_end|>\n<|im_start|>user\n")
QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

_MINI = {"kind": "ce", "model": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "lr": 3e-5,
         "epochs": 2, "lists": 16, "judge_per_epoch": 16000}
_LARGE_FIRST = "F1-all-large-para-all3k-vkd2"
_SMALL_FIRST = "F1-all-kd-final-vkd2"
_GLY = {"kind": "glyph", "model": "google/siglip2-base-patch16-256", "lr": 2e-5, "epochs": 5,
        "lists": 32, "group": 0, "unknown": "soft", "bce_weight": 0.0, "max_len": 64}
_TAUGHT, _KD_RUN = "gly-so-img", "GLY-so-img"      # its glyph vectors (i1/ in the data), its text tower
_SET = {"kind": "set", "first": _LARGE_FIRST, "lr": 1e-3, "epochs": 30, "lists": 128,
        "judge_per_epoch": 0, "evals_per_epoch": 1, "patience": 5}
PRESETS = {
    # cross-encoders (GPU)
    "RR@mini": dict(_MINI),
    "RR@mini-vlm": {**_MINI, "judge_per_epoch": 0, "epochs": 3},          # data ablation
    "RR@mini-soft": {**_MINI, "unknown": "soft"},                         # target ablation
    "RR@bge": {"kind": "ce", "model": "BAAI/bge-reranker-v2-m3", "lr": 1e-5, "epochs": 1,
               "lists": 4, "judge_per_epoch": 4000, "checkpointing": True, "val_n": 600},
    # session H2: Qwen without the BCE term (the only one that sees the scores' absolute
    # level, which session H's fp16 runs blew up, and which nothing downstream uses: the
    # blend reads per-list z-scores) and at half session H's learning rate
    "RR@qwen": {"kind": "qwen", "model": "Qwen/Qwen3-Reranker-0.6B", "lr": 1e-4, "epochs": 1,
                "lists": 4, "judge_per_epoch": 0, "checkpointing": True, "lora": 16, "val_n": 600,
                "bce_weight": 0.0},
    # session G (reranker-plan.md "Session G"): alone every cross-encoder lost to the first
    # stage, blended with it every one won. -res learns the correction to the first stage
    # directly (score = CE + β · the first stage's z-score); -soft on bge with a second epoch.
    "RR@mini-res": {**_MINI, "residual": True},
    # session H: Qwen with the dtype fix, with masked and with soft unknowns
    "RR@qwen-soft": {"kind": "qwen", "model": "Qwen/Qwen3-Reranker-0.6B", "lr": 1e-4, "epochs": 1,
                     "lists": 4, "judge_per_epoch": 0, "checkpointing": True, "lora": 16, "val_n": 600,
                     "unknown": "soft", "bce_weight": 0.0},
    "RR@bge-soft": {"kind": "ce", "model": "BAAI/bge-reranker-v2-m3", "lr": 1e-5, "epochs": 2,
                    "lists": 4, "judge_per_epoch": 4000, "checkpointing": True, "val_n": 600,
                    "unknown": "soft"},
    # set-wise over frozen first-stage vectors (minutes)
    "SET@large": dict(_SET),
    "SET@large-nofs": {**_SET, "feats": False},       # no score / rank features, no residual
    "PW@large": {**_SET, "kind": "pw"},
    "SET@small": {**_SET, "first": _SMALL_FIRST},
    # session G: SET@small on out-of-fold vectors. Each training row is encoded by the small
    # model trained without its half of the source tasks (train_f1.py -oofA / -oofB, in --out);
    # val rows, and dev on the Mac, by the full small model, as at test time.
    "SET@small-oof": {**_SET, "first": _SMALL_FIRST,
                      "oof": "F1@all-kd-final-vkd2-oofA,F1@all-kd-final-vkd2-oofB"},
    # session I (reranker-plan.md §12): a second stage that sees the glyph. GLY: SigLIP 2's
    # text tower against its image tower's glyph vectors, taught on the same lists (full
    # lists: one text pass per list scores all of them); -img also trains the last 4 vision
    # blocks; -vlm only the VLM's lists (graded looking at the glyphs; the judge read text)
    "GLY@sb": dict(_GLY),
    "GLY@sb-img": {**_GLY, "vision_layers": 4, "epochs": 2, "lists": 8},   # 8 lists: ~180 glyphs/step on a T4
    "GLY@sb-vlm": {**_GLY, "judge_per_epoch": 0, "epochs": 8},
    "GLY@so": {**_GLY, "model": "google/siglip2-so400m-patch16-256", "lr": 1e-5},
    # mini-soft's exact recipe plus the glyph as 4 picture tokens (SigLIP 2 base vector -> MLP
    # -> 4 input embeddings at the start of the icon document); -glyshuf gives each icon
    # another icon's glyph: the control for "4 more tokens and a projector"
    "RR@mini-soft-gly": {**_MINI, "unknown": "soft", "glyph_tokens": 4},
    "RR@mini-soft-glyshuf": {**_MINI, "unknown": "soft", "glyph_tokens": 4, "glyph_shuffle": True},
    # session J (reranker-plan.md §14): is GLY's gain the picture or the icon's identity? -shuf
    # gives each icon another icon's glyph vector (the CE control's derangement, seed 0, the same
    # training order); -s1 is GLY@sb with seed 1, the yardstick for a gap between two runs;
    # -img on so400m trains its last 4 vision blocks (checkpointed: they would not fit a T4)
    "GLY@sb-shuf": {**_GLY, "glyph_shuffle": True},
    "GLY@sb-s1": {**_GLY, "seed": 1},
    "GLY@so-shuf": {**_GLY, "model": "google/siglip2-so400m-patch16-256", "lr": 1e-5, "glyph_shuffle": True},
    "GLY@so-img": {**_GLY, "model": "google/siglip2-so400m-patch16-256", "lr": 1e-5, "vision_layers": 4,
                   "epochs": 3, "lists": 8, "checkpointing": True},
    # session K (reranker-plan.md §15): the -img arms trained at 8 lists per step against 32 for
    # their text-only partners, at the same lr, so 4x the steps. -b8 is the text-only run on the
    # -img arm's exact schedule (vision effect = -img - -b8; batch effect = -b8 - its 32-list
    # partner); sb-img8 trains the last 8 of 12 vision blocks (checkpointed) at sb-img's batch
    "GLY@so-b8": {**_GLY, "model": "google/siglip2-so400m-patch16-256", "lr": 1e-5, "epochs": 3, "lists": 8},
    "GLY@sb-b8": {**_GLY, "epochs": 2, "lists": 8},
    "GLY@sb-img8": {**_GLY, "vision_layers": 8, "epochs": 2, "lists": 8, "checkpointing": True},
    # session L (reranker-plan.md §16), track 1: cheaper text sides taught to hit GLY@so-img's
    # trained glyph vectors, which stay fixed. -tv: the vectors alone; -tkd: also distilled
    # from so-img's text tower (KL over all glyphs, on the step's texts and unlabelled ones).
    # e5s: the small model's encoder; head: a small head on the first stage's own query vector
    "GLY@sb-tv": {**_GLY, "glyph_from": _TAUGHT},
    "GLY@sb-tkd": {**_GLY, "glyph_from": _TAUGHT, "kd_teacher": _KD_RUN},
    "GLY@e5s-tkd": {**_GLY, "model": _SMALL_FIRST, "text_tower": "e5", "lr": 5e-5, "scale0": 4.4,
                    "glyph_from": _TAUGHT, "kd_teacher": _KD_RUN},
    "GLY@head-tkd": {**_GLY, "model": _LARGE_FIRST, "text_tower": "first", "lr": 3e-4, "scale0": 4.4,
                     "glyph_from": _TAUGHT, "kd_teacher": _KD_RUN},
    # track 2: late interaction over the glyph's patches (MaxSim, as ColBERT / ColPali), added to
    # the pooled cosine. li1 (the patches' mean) is the control: the same parameters, no spatial
    # detail; li4 a 16-patch index; lo MaxSim alone; img-li trains the last 4 vision blocks too
    "GLY@sb-li": {**_GLY, "li": True},
    "GLY@sb-li1": {**_GLY, "li": True, "li_grid": 1},
    "GLY@sb-li4": {**_GLY, "li": True, "li_grid": 4},
    "GLY@sb-lo": {**_GLY, "li": True, "li_only": True},
    "GLY@sb-img-li": {**_GLY, "li": True, "vision_layers": 4, "epochs": 2, "lists": 8},
    "GLY@so-li": {**_GLY, "model": "google/siglip2-so400m-patch16-256", "lr": 1e-5, "li": True},
}
DEFAULTS = {"kind": "ce", "model": None, "first": _LARGE_FIRST, "lr": 3e-5, "epochs": 1, "lists": 4,
            "judge_per_epoch": 16000, "group": 8, "unknown": "mask", "soft_weight": 0.3, "soft_tau": 1.0,
            "bce_weight": 0.2, "checkpointing": False, "lora": 0, "feats": True,
            "evals_per_epoch": 4, "patience": 4, "vlm_sets": "train,cand,cand2,cand2f",
            "max_len": 256, "max_doc_len": 192, "val_n": 1000, "hidden": 256, "layers": 2,
            "residual": False, "beta_lr": 1e-2, "oof": "",
            # session I: glyphs. glyph_model: the image tower of the CE's picture tokens;
            # glyph_vectors: an npz of glyph vectors to use instead of encoding the PNGs
            "glyph_tokens": 0, "glyph_shuffle": False, "glyph_lr": 1e-3,
            "glyph_model": "google/siglip2-base-patch16-256", "glyph_vectors": "",
            "vision_layers": 0, "vision_lr": 1e-5, "scale_lr": 1e-3,
            # session L. text_tower: siglip (--model), e5 (an F1 run in --models, mean-pooled) or
            # first (that run's frozen query vector + a head); glyph_from: fixed glyph vectors
            # from the data's i1/<name>.npz, with a projection into their space (proj_lr);
            # scale0: the log temperature to start at (0 = SigLIP's own)
            "text_tower": "siglip", "glyph_from": "", "proj_lr": 1e-4, "scale0": 0.0,
            "kd_teacher": "", "kd_weight": 1.0, "kd_tau": 0.25, "kd_extra": 40000,
            # late interaction: patches pooled to li_grid x li_grid, li_dim-d token vectors
            "li": False, "li_only": False, "li_grid": 16, "li_dim": 128, "li_lr": 3e-4}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class Diverged(RuntimeError):
    """Too many non-finite losses among the last steps."""


class Terminated(Exception):
    """SIGTERM (kaggle_session.stop() at the end of a session): the run records itself as
    failed and the queue ends."""


def _on_sigterm(signum, frame):
    raise Terminated("SIGTERM")


RUN: dict = {}                       # the running run's loop state, for failed.json


def _guarded(name: str, out: Path, fn) -> None:
    """Run fn(); if it raises anything, write out/failed.json (reason, step, best evaluation
    so far) before passing the exception on."""
    RUN.clear()
    RUN.update(t0=time.time())
    try:
        return fn()
    except BaseException as e:
        try:
            _write_failed(name, out, e)
        except Exception as w:                       # the record must not hide the reason
            log(f"{name}: could not write failed.json ({w})")
        raise


def _write_failed(name: str, out: Path, e: BaseException) -> None:
    st = RUN.get("st") or {}
    hist = st.get("history") or []
    best = max(hist[1:], key=lambda h: h["all"]["ndcg5"]) if len(hist) > 1 else None
    out.mkdir(parents=True, exist_ok=True)
    (out / "failed.json").write_text(json.dumps({
        "run": name, "status": "failed", "reason": f"{type(e).__name__}: {e}",
        "steps": st.get("step"), "base": RUN.get("base"), "best": best,
        "has_best_checkpoint": (out / "best").is_dir(), "nan_steps": st.get("nan"),
        "skipped_steps": st.get("skipped"), "fp32_retries": st.get("retries"),
        "minutes": round((time.time() - RUN.get("t0", time.time())) / 60, 1),
        "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    log(f"{name}: failed ({type(e).__name__}: {e}); wrote {out / 'failed.json'}"
        + (f", best/ kept (val nDCG@5 {best['all']['ndcg5']:.4f} at step {best['step']})" if best else ""))


def open_data(path: Path) -> Path:
    """A data dir, or a .tar.gz that is unpacked next to itself (once)."""
    if path.is_dir():
        return path
    out = path.parent / path.name.replace(".tar.gz", "")
    if not (out / "manifest.json").exists():
        with tarfile.open(path) as t:
            t.extractall(path.parent)
    return out


def read_jsonl(p: Path) -> list:
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _h(s: str) -> int:
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16)


def fold_of(q: dict) -> str:
    """"A" or "B": the half of the source tasks a row belongs to, as train_f1.py's fold_of
    (the same function: the -oofA model never saw a fold-A row in any form)."""
    return "AB"[_h("oof:" + (q.get("orig_task_id") or q["task_id"])) % 2]


def zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-9)


# --- lists ---------------------------------------------------------------------------------

class Lists:
    """The training and validation lists. A list is a dict: row (index in queries.jsonl),
    text (the parent form if any), cands (icon indices), grades (float per cand, -1 =
    unknown), soft (the teacher's scaled score per cand, or None), src ("vlm" / "judge")."""

    def __init__(self, root: Path, a):
        self.root = root
        self.manifest = json.loads((root / "manifest.json").read_text())
        self.icons = read_jsonl(root / "icons.jsonl")
        self.docs = [r["doc"] for r in self.icons]
        self.names = [r["name"] for r in self.icons]
        sets = set(a.vlm_sets.split(","))
        self.vlm = {r["task_id"]: r for r in read_jsonl(root / "vlm.jsonl") if r["set"] in sets}
        tp = root / "teacher" / f"{TEACHER}.npz"
        if not tp.exists():
            raise SystemExit(f"no teacher scores {tp}: the lists need {TEACHER}'s top 64 per row")
        d = np.load(tp)
        self.t_idx, self.t_val = d["idx"], d["val"]
        # queries.jsonl streamed: only the rows a list uses, only the fields it reads (the whole
        # file as dicts takes GBs)
        self.vlm_rows, self.judge_rows, val = [], [], []
        want_extra, extra, extra_en = bool(getattr(a, "kd_teacher", "")), [], []
        keep = ("task_id", "orig_task_id", "source", "split", "lang", "text", "text_parent", "hard_negs", "sel")
        with open(root / "queries.jsonl", encoding="utf-8") as f:
            for i, line in enumerate(f):
                q = json.loads(line)
                if q["split"] == "train" and q["task_id"] in self.vlm:
                    dst = self.vlm_rows
                elif (q["split"] == "train" and q["grades"]
                      and q["source"].startswith(("pool", "para", "adv", "mp"))):
                    dst = self.judge_rows
                elif q["split"] == "val" and not q.get("sel") and q["lang"] in BASE_LANGS and q["grades"]:
                    dst = val
                else:
                    if want_extra and q["split"] == "train" and q["source"].startswith(("distill", "free")):
                        few = q["source"].startswith("free") and q["lang"] == "en"   # 58k of them: a sample
                        (extra_en if few else extra).append(self.text(q))
                    continue
                r = {k: q.get(k) for k in keep}
                r["_i"] = i
                r["grades"] = {int(k): float(v) for k, v in q["grades"].items()}
                dst.append(r)
        val.sort(key=lambda q: _h(f"rr-val:{q['task_id']}:{q['lang']}"))
        self.val_rows = val[:a.val_n] if a.val_n else val
        self.extra = []                 # unlabelled texts for the distillation, none of them a val text
        if want_extra:
            seen = {self.text(q) for q in val} | {q["text"] for q in val}
            extra = sorted(set(extra) - seen, key=lambda t: _h(f"kd:{t}"))
            extra_en = sorted(set(extra_en) - seen - set(extra), key=lambda t: _h(f"kd:{t}"))
            self.extra = (extra + extra_en[:max(0, a.kd_extra - len(extra))])[:a.kd_extra]
        if a.smoke:
            rng = random.Random(0)
            self.vlm_rows = rng.sample(self.vlm_rows, min(60, len(self.vlm_rows)))
            self.judge_rows = rng.sample(self.judge_rows, min(60, len(self.judge_rows)))
            self.val_rows = self.val_rows[:30]
            self.extra = rng.sample(self.extra, min(60, len(self.extra)))

    @staticmethod
    def text(q: dict) -> str:
        return q.get("text_parent") or q["text"]

    def teacher_top(self, q: dict) -> tuple:
        form = 1 if q.get("text_parent") else 0
        ix, v = self.t_idx[q["_i"], form], self.t_val[q["_i"], form]
        if ix[0] < 0:
            ix, v = self.t_idx[q["_i"], 0], self.t_val[q["_i"], 0]
        ok = ix >= 0
        return ix[ok].astype(int), v[ok].astype(np.float32)

    def known(self, q: dict) -> dict:
        """icon -> grade, from the VLM list (complete) or the judge (graded + hard negatives)."""
        lab = self.vlm.get(q["task_id"])
        if lab:
            return {int(k): float(g) for k, g in lab["grades"].items()}
        g = {i: 0.0 for i in q["hard_negs"]}
        g.update(q["grades"])
        return g

    def teacher_list(self, q: dict, train: bool) -> dict:
        """Candidates for ce / qwen: the VLM's 20 for a VLM row; else the teacher's top 20,
        plus (training only) up to EXTRA graded icons it missed."""
        ix, v = self.teacher_top(q)
        tscore = dict(zip(ix.tolist(), v.tolist()))
        lab = self.vlm.get(q["task_id"])
        if lab and q["split"] == "train":
            cands, src = [int(k) for k in lab["grades"]], "vlm"
        else:
            cands, src = ix[:K].tolist(), "judge"
            if train:
                have = set(cands)
                missed = sorted((i for i in q["grades"] if i not in have), key=lambda i: -q["grades"][i])
                cands += missed[:EXTRA]
        kn = self.known(q)
        low = min(tscore.values()) - 1.0 if tscore else 0.0
        # the teacher's z-scores within the list (for --residual), over the icons it scored;
        # an icon outside its top 64 gets the lowest of them
        have = np.array([tscore[i] for i in cands if i in tscore], np.float32)
        if len(have) > 1:
            z = dict(zip([i for i in cands if i in tscore], zscore(have).tolist()))
            zlow = min(z.values())
        else:
            z, zlow = {}, 0.0
        return {"row": q["_i"], "text": self.text(q), "cands": cands, "src": src,
                "grades": [kn.get(i, -1.0) for i in cands],
                "soft": [tscore.get(i, low) for i in cands],
                "zsoft": [z.get(i, zlow) for i in cands]}

    def epoch_lists(self, epoch: int, seed: int, judge_per_epoch: int) -> list:
        rng = random.Random(seed * 1000 + epoch)
        rows = list(self.vlm_rows)
        if judge_per_epoch:
            rows += rng.sample(self.judge_rows, min(judge_per_epoch, len(self.judge_rows)))
        rng.shuffle(rows)
        return rows


# --- loss and metrics ---------------------------------------------------------------------

def list_loss(s: torch.Tensor, g: torch.Tensor, valid: torch.Tensor, soft, a) -> tuple:
    """Batched lists: s (B, L) scores, g (B, L) grades (-1 unknown), valid (B, L) real
    candidates (not padding), soft (B, L) teacher scores or None. Returns (listnet, bce)."""
    known = valid & (g >= 0)
    gain = torch.where(known, torch.pow(2.0, g.clamp(min=0)) - 1, torch.zeros_like(g))
    has = gain.sum(1) > 0
    s = s.float()
    if a.unknown == "soft" and soft is not None:
        part = valid                              # the whole list competes
        p = gain / gain.sum(1, keepdim=True).clamp(min=1e-9)
        tq = torch.softmax(torch.where(valid, soft / a.soft_tau, torch.full_like(soft, -1e4)), 1)
        p = torch.where(has[:, None], (1 - a.soft_weight) * p + a.soft_weight * tq, tq)
        has = valid.any(1)                        # a list with no positive learns the teacher's
    else:
        part = known                              # unknown icons leave the softmax
        p = gain / gain.sum(1, keepdim=True).clamp(min=1e-9)
    logq = torch.log_softmax(torch.where(part, s, torch.full_like(s, -1e4)), 1)
    ln = -(p * torch.where(part, logq, torch.zeros_like(logq))).sum(1)
    listnet = ln[has].mean() if has.any() else s.sum() * 0
    if known.any():
        bce = F.binary_cross_entropy_with_logits(s[known], (g[known] >= 2).float())
    else:
        bce = s.sum() * 0
    return listnet, bce


def group(L: dict, a, rng: random.Random) -> dict:
    """--group candidates of a training list: one of its best-graded icons, then a random
    draw of the rest (known icons only with --unknown mask). Lists already that short stay."""
    n = a.group
    idx = list(range(len(L["cands"])))
    pool = idx if a.unknown == "soft" else [j for j in idx if L["grades"][j] >= 0]
    if not n or len(pool) <= n and len(pool) == len(idx):
        return L
    if not pool:                  # nothing known (mask): no gradient either way, keep it cheap
        pool = idx[:2]
    top = max((L["grades"][j] for j in pool), default=-1)
    first = [rng.choice([j for j in pool if L["grades"][j] == top])] if pool and top > 0 else []
    rest = [j for j in pool if j not in first]
    keep = first + rng.sample(rest, min(n - len(first), len(rest)))
    return {**L, "cands": [L["cands"][j] for j in keep], "grades": [L["grades"][j] for j in keep],
            "soft": [L["soft"][j] for j in keep], "zsoft": [L["zsoft"][j] for j in keep]}


def ndcg5(order: list, grades: dict) -> tuple:
    """nDCG@5 (gain = grade, unknown = 0) and hit@1 (grade >= 2) of a ranked icon list."""
    disc = [1 / math.log2(r + 2) for r in range(5)]
    dcg = sum(grades.get(i, 0.0) * d for i, d in zip(order[:5], disc))
    ideal = sorted(grades.values(), reverse=True)[:5]
    idcg = sum(x * d for x, d in zip(ideal, disc))
    return (dcg / idcg if idcg else 0.0), int(grades.get(order[0], 0.0) >= 2) if order else 0


def summarize(per: list) -> dict:
    return {"n": len(per), "ndcg5": round(float(np.mean([x[0] for x in per])), 4) if per else None,
            "hit1": round(float(np.mean([x[1] for x in per])), 4) if per else None}


# --- glyphs (session I) ----------------------------------------------------------------------

GLYPH_SHORT = {"google/siglip2-base-patch16-256": "siglip2-base",       # as scripts/i1_embed.py
               "google/siglip2-so400m-patch16-256": "siglip2-so400m"}


def _out(o):
    """A model output: a tensor (transformers 5's get_*_features) or an object with a pooler."""
    return o if isinstance(o, torch.Tensor) else o.pooler_output


def align_rows(names_from, matrix, names: list) -> tuple:
    """matrix's rows (one per names_from) in the order of `names`; a name it lacks gets zeros.
    Returns (matrix, number missing)."""
    at = {str(n): j for j, n in enumerate(names_from)}
    out = np.zeros((len(names), matrix.shape[1]), np.float32)
    miss = 0
    for i, n in enumerate(names):
        j = at.get(n)
        if j is None:
            miss += 1
        else:
            out[i] = matrix[j]
    return out, miss


def glyph_images(root: Path, names: list) -> list:
    from PIL import Image
    return [Image.open(root / "glyphs" / f"{n}.png").convert("RGB") for n in names]


def glyph_vectors(hf_id: str, names: list, device: str, root: Path = None, out=None, given: str = "") -> np.ndarray:
    """Each icon's glyph vector from a SigLIP image tower (L2-normalized, float32, in `names`
    order). Taken from `given` (an npz: names, matrix), else the tarball's i1/<model>.npz
    (scripts/i1_embed.py's output, the same encoding), else <out>/vectors/glyph-<model>.npz,
    else encoded from root/glyphs/*.png and cached there."""
    short = GLYPH_SHORT.get(hf_id, hashlib.sha1(hf_id.encode()).hexdigest()[:8])
    cached = Path(out) / "vectors" / f"glyph-{short}.npz" if out else None
    paths = [Path(given)] if given else [root / "i1" / f"{short}.npz" if root else None, cached]
    for p in paths:
        if p is not None and p.exists():
            z = np.load(p)
            m, miss = align_rows(z["names"], z["matrix"].astype(np.float32), names)
            log(f"glyph vectors {p} ({m.shape[1]}-d){f'; {miss} icons without one' if miss else ''}")
            return m
    if root is None:
        raise SystemExit(f"no glyph vectors for {hf_id}: give --glyph-vectors or the data dir")
    from transformers import AutoModel, AutoProcessor
    proc = AutoProcessor.from_pretrained(hf_id)
    model = AutoModel.from_pretrained(hf_id).to(device).eval()
    t0, vs = time.time(), []
    with torch.inference_mode():
        for s0 in range(0, len(names), 64):
            x = proc(images=glyph_images(root, names[s0:s0 + 64]), return_tensors="pt").to(device)
            vs.append(F.normalize(_out(model.get_image_features(**x)).float(), dim=-1).cpu())
    m = torch.cat(vs).numpy()
    if cached is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cached, names=np.array(names), matrix=m, model=hf_id)
    log(f"glyph vectors: {len(names)} glyphs encoded with {hf_id} in {time.time() - t0:.0f} s")
    del model
    return m


def derangement(n: int, seed: int = 0) -> np.ndarray:
    """A fixed permutation with no fixed point: icon i gets the glyph of perm[i] != i (each
    icon one step along a random cycle through all of them)."""
    order = np.random.default_rng(seed).permutation(n)
    perm = np.empty(n, np.int64)
    perm[order] = np.roll(order, -1)
    return perm


def siglip_text(hf_id: str):
    """SigLIP's text tower alone (the image weights are not loaded): the module whose output
    has the pooled text feature. Its state-dict keys are the same under transformers 4 and 5."""
    import transformers
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(hf_id)
    cls = getattr(transformers, "Siglip2TextModel" if cfg.model_type == "siglip2" else "SiglipTextModel")
    m = cls.from_pretrained(hf_id)
    return getattr(m, "text_model", m)


class GlyphTail(nn.Module):
    """The last n blocks of a SigLIP vision tower, its final norm and pooling head, run over
    cached inputs to those blocks: only they train (GLY@sb-img), and the frozen first blocks
    are computed once per glyph instead of every step."""

    def __init__(self, vision, n: int, ckpt: bool = False):
        super().__init__()
        self.layers = nn.ModuleList(list(vision.encoder.layers)[-n:])
        self.post, self.head = vision.post_layernorm, vision.head
        self.ckpt = ckpt        # recompute each block in backward: keeps only its input (so400m)

    @staticmethod
    def _block(layer, h: torch.Tensor) -> torch.Tensor:
        o = layer(h, None)
        return o[0] if isinstance(o, tuple) else o       # a tuple in transformers 4, a tensor in 5

    def states(self, h: torch.Tensor) -> torch.Tensor:
        """The patch states after the final norm (what late interaction reads)."""
        ckpt = self.ckpt and self.training and torch.is_grad_enabled()
        for layer in self.layers:
            if ckpt:
                from torch.utils.checkpoint import checkpoint
                h = checkpoint(self._block, layer, h, use_reentrant=False)
            else:
                h = self._block(layer, h)
        return self.post(h)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(self.states(h))


def fit_map(X: np.ndarray, Y: np.ndarray, orthogonal: bool, ridge: float = 1e-4) -> tuple:
    """A linear map W (d_x, d_y) with X W ≈ Y over the icons both know (rows; a zero row is an
    icon without a vector). orthogonal: the best map that keeps every dot product (Procrustes;
    d_x <= d_y), for two image towers' vectors of the same glyphs. Otherwise ridge regression,
    for icon text vectors against glyph vectors. Returns (W, mean cosine of the fit)."""
    ok = (np.abs(X).sum(1) > 0) & (np.abs(Y).sum(1) > 0)
    A, B = X[ok].astype(np.float64), Y[ok].astype(np.float64)
    if orthogonal:
        if A.shape[1] > B.shape[1]:
            raise ValueError("an orthogonal map cannot keep dot products into fewer dimensions")
        U, _, Vt = np.linalg.svd(A.T @ B, full_matrices=False)
        W = U @ Vt
    else:
        lam = ridge * np.trace(A.T @ A)
        W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ B)
    P = A @ W
    cos = (P * B).sum(1) / np.maximum(np.linalg.norm(P, axis=1) * np.linalg.norm(B, axis=1), 1e-9)
    return W.astype(np.float32), float(cos.mean())


class VectorHead(nn.Module):
    """text_tower first: a frozen first-stage query vector -> the glyph space. A linear map
    (started at fit_map's ridge fit) plus an MLP whose last layer starts at zero."""

    def __init__(self, d: int, out: int, hidden: int = 1024):
        super().__init__()
        self.lin = nn.Linear(d, out, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, out))
        nn.init.zeros_(self.mlp[3].weight)
        nn.init.zeros_(self.mlp[3].bias)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        return self.lin(q) + self.mlp(q)


def maxsim(H: torch.Tensor, M: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    """Late interaction, pair by pair: H (n, L, d) token vectors, M (n, L) real tokens, P (n, p,
    d) patch vectors, all L2-normalized. Each token takes its best patch's cosine; the mean
    over the real tokens."""
    best = torch.bmm(H, P.transpose(1, 2)).max(2).values
    m = M.to(best.dtype)
    return (best * m).sum(1) / m.sum(1).clamp(min=1)


def pool_patches(h: torch.Tensor, grid: int) -> torch.Tensor:
    """(N, side², d) patch states -> (N, grid², d): averages over square blocks."""
    side = int(round(h.shape[1] ** 0.5))
    if side * side != h.shape[1] or side % grid:
        raise ValueError(f"{h.shape[1]} patches do not pool to {grid} x {grid}")
    if grid == side:
        return h
    b = side // grid
    x = h.reshape(h.shape[0], grid, b, grid, b, h.shape[2])
    return x.float().mean((2, 4)).to(h.dtype).reshape(h.shape[0], grid * grid, h.shape[2])


def e5_text_vectors(src: Path, texts: list, device: str, prefix: str, max_len: int) -> np.ndarray:
    """Query vectors of an e5 checkpoint (an F1 run), as tcr/finetune.py's matcher encodes them:
    mean-pooled, L2-normalized (fp16 weights on a GPU)."""
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModel.from_pretrained(src).to(device).eval()
    if device == "cuda":
        model.half()
    order, out = sorted(range(len(texts)), key=lambda i: len(texts[i])), []
    with torch.inference_mode():
        for s0 in range(0, len(texts), 256):
            e = tok([prefix + texts[i] for i in order[s0:s0 + 256]], padding=True, truncation=True,
                    max_length=max_len, return_tensors="pt").to(device)
            h = model(**e).last_hidden_state.float()
            m = e["attention_mask"].unsqueeze(-1).float()
            out.append(F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1e-9), dim=-1).cpu().numpy().astype(np.float16))
    V = np.concatenate(out)
    back = np.empty_like(V)
    back[order] = V
    return back


def cached_vectors(a, name: str, texts: list, fn) -> np.ndarray:
    """fn(texts) -> vectors, kept in <models>/_vectors/<name>-<hash of the texts>.npz (the VM's
    scratch disk: the runs of one session share it, and it is not saved with them)."""
    sha = hashlib.sha1("\n".join(texts).encode()).hexdigest()
    path = Path(a.models) / "_vectors" / f"{name}-{sha[:12]}.npz"
    if path.exists():
        log(f"{name}: {len(texts)} text vectors from {path}")
        return np.load(path)["V"]
    t0 = time.time()
    V = fn(texts)
    log(f"{name}: {len(texts)} texts encoded in {time.time() - t0:.0f} s")
    if a.smoke:
        return V
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.savez(f, V=V)
    tmp.rename(path)
    return V


class GlyphScorer:
    """kind glyph: score(task, icon) = exp(t) · cos(SigLIP text(task), SigLIP image(glyph)).
    The text tower trains (its 256k-token embedding table frozen, as everywhere); the glyph
    vectors are fixed (vision_layers 0) or come from a trained tail of the vision tower. The
    temperature t starts at SigLIP's own and is learnt. Same interface as PairScorer, so
    train_pairs and the fp16 fallback serve both. A text is encoded once however many of its
    pairs are scored. Text as SigLIP was trained: padded to 64 tokens, no attention mask.

    Session L adds, all off by default:
      glyph_from   the glyph vectors of another run, and a linear map from the text side into
                   their space, started in closed form (fit_map) rather than at random
      text_tower   e5 (an F1 run's encoder) or first (its frozen query vector + VectorHead)
      li           + exp(t2) · MaxSim(task tokens, glyph patches) in a learnt li_dim-d space
    A trained run keeps these settings in glyph.json; extra.pt holds the map and the token
    projection, patches.npz the projected patches, so the Mac needs no image tower."""

    KEEP = ("text_tower", "li", "li_only", "li_grid", "li_dim")

    def __init__(self, a, names: list, device: str, train: bool = True, root: Path = None, out=None):
        from transformers import AutoModel, AutoTokenizer
        self.kind, self.device, self.a, self.names = "glyph", device, a, names
        self.amp = device == "cuda"
        self.amp_ctx = lambda: torch.autocast("cuda", dtype=torch.float16)
        self.retries, self.recent = 0, collections.deque(maxlen=200)
        self.max_len = a.max_len or 64
        run = Path(a.init) if a.init else None
        saved = json.loads((run / "glyph.json").read_text()) if run else {}
        opt = {k: getattr(a, k, DEFAULTS[k]) for k in self.KEEP}
        if run:                                        # runs before session L saved none of these
            opt = {k: saved.get(k, DEFAULTS[k]) for k in self.KEEP}
        self.tower, self.li, self.li_only = opt["text_tower"], opt["li"], opt["li_only"]
        self.li_grid, self.li_dim = opt["li_grid"], opt["li_dim"]
        self.lower = getattr(a, "lower", self.tower == "siglip")
        shuffle = bool(getattr(a, "glyph_shuffle", False))
        glyph_from = "" if run else getattr(a, "glyph_from", "")
        tail_n = 0 if run else getattr(a, "vision_layers", 0)
        if shuffle and getattr(a, "vision_layers", 0):
            raise SystemExit("--glyph-shuffle is for fixed glyph vectors (vision_layers 0)")
        if glyph_from and (tail_n or shuffle or self.li):
            raise SystemExit("--glyph-from gives fixed pooled vectors: not with a vision tail, --glyph-shuffle or --li")
        if self.li and self.tower != "siglip":
            raise SystemExit("--li needs SigLIP's own text and image towers")
        if self.tower != "siglip" and not run and not glyph_from:
            raise SystemExit(f"--text-tower {self.tower} has no glyph space of its own: give --glyph-from")
        self.tail, self.hcache, self.hpatch, self.P = None, None, None, None
        self.last, self.teacher, self.vec, self.base_run = None, None, {}, saved.get("base_run", "")
        self.extra = nn.ModuleDict()                   # the map into the glyph space, the li projections
        # a trained run's own tokenizer: the same tokens whatever transformers version reads it
        self.tok = None
        if self.tower == "siglip":
            self.tok = AutoTokenizer.from_pretrained(run if run and (run / "tokenizer_config.json").exists() else a.model)
        scale0 = getattr(a, "scale0", 0.0)
        G = None
        if self.tower != "siglip":
            self.base_run = self.base_run or a.model
            src = Path(a.models) / self.base_run
            G = glyph_vectors(a.model, names, device, None, None,
                              str(run / "glyph_vectors.npz" if run else root / "i1" / f"{glyph_from}.npz"))
            im = np.load(src / "icon_matrix.npz")
            X, _ = align_rows(im["names"], im["matrix"].astype(np.float32), names)
            if self.tower == "e5":
                self.tok = AutoTokenizer.from_pretrained(src)
                self.text = AutoModel.from_pretrained(src)
                self.extra["proj"] = nn.Linear(X.shape[1], G.shape[1], bias=False)
                lin = self.extra["proj"]
            else:
                self.text = VectorHead(X.shape[1], G.shape[1])
                lin = self.text.lin
            if not run:
                W, fit = fit_map(X, G, orthogonal=False)
                lin.weight.data = torch.tensor(W.T).contiguous()
                log(f"text side {self.tower} ({self.base_run}): {X.shape[1]}-d -> {G.shape[1]}-d, started at a "
                    f"ridge fit from its icon vectors to {glyph_from} (mean cosine {fit:.3f})")
        elif train and not run:
            full = AutoModel.from_pretrained(a.model)
            scale0 = scale0 or float(full.logit_scale.detach())
            self.text = full.text_model
            if tail_n:
                self._build_tail(full.vision_model, tail_n, root)
            elif self.li:
                self._build_patches(full.vision_model, root)
            del full                                   # the rest of the vision tower is not needed
        else:
            self.text = siglip_text(a.model)
        if run:                                        # a trained run: the text delta, its glyph vectors
            delta = torch.load(run / "text_delta.pt", map_location="cpu")
            bad = self.text.load_state_dict(delta, strict=False).unexpected_keys
            if bad:
                raise SystemExit(f"{run}: text_delta.pt has keys the text tower lacks: {bad[:3]}")
            scale0 = saved["logit_scale"]
        self.text.to(device)
        emb = getattr(self.text, "embeddings", None)
        for n in ("token_embedding", "word_embeddings"):
            if hasattr(emb, n):
                getattr(emb, n).weight.requires_grad_(False)
        self.logit_scale = nn.Parameter(torch.tensor(float(scale0), device=device))
        self.li_scale = nn.Parameter(torch.tensor(math.log(20.0 if self.li_only else 10.0), device=device))
        if self.tail is None:
            if G is None:
                given = str(run / "glyph_vectors.npz") if run else (
                    str(root / "i1" / f"{glyph_from}.npz") if glyph_from else a.glyph_vectors)
                G = glyph_vectors(a.model, names, device, root, out, given)
            if shuffle and not run:                    # the control (a trained run saved its vectors shuffled)
                G = G[derangement(len(G), a.seed)]
                log("glyph vectors shuffled: every icon has another icon's glyph (the control)")
            self.G = torch.tensor(G, device=device)
        if self.tower == "siglip" and glyph_from:      # SigLIP's own glyph vectors -> the other run's
            own = glyph_vectors(a.model, names, device, root, out)
            W, fit = fit_map(own, G, orthogonal=True)
            self.extra["proj"] = nn.Linear(W.shape[0], W.shape[1], bias=False)
            self.extra["proj"].weight.data = torch.tensor(W.T).contiguous()
            log(f"text side {W.shape[0]}-d -> {W.shape[1]}-d, started at the orthogonal map from its own glyph "
                f"vectors to {glyph_from} (mean cosine {fit:.3f})")
        if self.li:
            d = self.text.config.hidden_size
            self.extra["li_t"] = nn.Linear(d, self.li_dim, bias=False)
            if run:
                z = np.load(run / "patches.npz")
                m, _ = align_rows(z["names"], z["matrix"].reshape(len(z["names"]), -1), names)
                self.P = torch.tensor(m.reshape(len(names), -1, self.li_dim)).half().to(device)
            else:
                dv = (self.hpatch if self.hpatch is not None else self.hcache).shape[-1]
                self.extra["li_v"] = nn.Linear(dv, self.li_dim, bias=False)
        if run and (run / "extra.pt").exists():
            x = torch.load(run / "extra.pt", map_location="cpu")
            if "proj" in x and "proj" not in self.extra:
                h, w = x["proj"]["weight"].shape
                self.extra["proj"] = nn.Linear(w, h, bias=False)
            for k in self.extra:
                self.extra[k].load_state_dict(x[k])
            self.li_scale.data.fill_(saved.get("li_scale", 0.0))
        self.extra.to(device)
        self.model = self.text                         # what train/eval mode applies to

    def _encode_glyphs(self, vision, root: Path, keep, bs: int) -> tuple:
        """The whole vision tower over every glyph; keep(output) is stored (fp16, on the device).
        Returns (stored, the first batch's pooled vectors)."""
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(self.a.model)
        hs, ref = [], None
        with torch.inference_mode():
            for s0 in range(0, len(self.names), bs):
                x = proc(images=glyph_images(root, self.names[s0:s0 + bs]), return_tensors="pt").to(self.device)
                kept, pooled = keep(vision, x["pixel_values"])
                hs.append(kept.half())
                if ref is None:
                    ref = F.normalize(pooled.float(), dim=-1)
        return torch.cat(hs), ref

    def _build_patches(self, vision, root: Path) -> None:
        """Every glyph's frozen patch states (after the tower's final norm), pooled to li_grid²."""
        vision = vision.to(self.device).eval()
        t0 = time.time()

        def keep(v, px):
            o = v(pixel_values=px)
            return pool_patches(o.last_hidden_state, self.li_grid), o.pooler_output

        self.hpatch, _ = self._encode_glyphs(vision, root, keep, 64 if self.device == "cuda" else 16)
        log(f"glyph patches: {tuple(self.hpatch.shape)} cached ({self.hpatch.numel() * 2 / 2**30:.2f} GB) "
            f"in {time.time() - t0:.0f} s")

    def _build_tail(self, vision, n: int, root: Path) -> None:
        """The inputs to the last n blocks for every glyph, computed once (fp16, on the device)."""
        vision = vision.to(self.device).eval()
        L = len(vision.encoder.layers)
        t0 = time.time()

        def keep(v, px):
            o = v(pixel_values=px, output_hidden_states=True)
            return o.hidden_states[L - n], o.pooler_output

        # every layer's states are kept: ~3 GB at 64 on CPU
        self.hcache, ref = self._encode_glyphs(vision, root, keep, 64 if self.device == "cuda" else 16)
        for p in vision.parameters():
            p.requires_grad_(False)
        self.tail = GlyphTail(vision, n, ckpt=bool(getattr(self.a, "checkpointing", False))).to(self.device)
        for p in self.tail.parameters():
            p.requires_grad_(True)
        with torch.inference_mode():                   # the tail over the cache = the whole tower
            v = F.normalize(self.tail(self.hcache[:len(ref)].float()).float(), dim=-1)
        log(f"glyph tail: last {n} of {L} vision blocks, {self.hcache.shape[0]} glyphs cached "
            f"({self.hcache.numel() * 2 / 2**30:.2f} GB) in {time.time() - t0:.0f} s; "
            f"tail vs whole tower: max |Δcos| {float((v - ref).abs().max()):.4f}")

    def params(self) -> list:
        return [p for g in self.param_groups() for p in g["params"]]

    def param_groups(self) -> list:
        scales = ([] if self.li_only else [self.logit_scale]) + ([self.li_scale] if self.li else [])
        g = [{"params": [p for p in self.text.parameters() if p.requires_grad]},
             {"params": scales, "lr": self.a.scale_lr, "weight_decay": 0.0}]
        for k, lr in (("proj", "proj_lr"), ("li_t", "li_lr"), ("li_v", "li_lr")):
            if k in self.extra:
                g.append({"params": list(self.extra[k].parameters()), "lr": getattr(self.a, lr)})
        if self.tail is not None:                      # MaxSim alone never reaches the pooling head
            ps = [p for n, p in self.tail.named_parameters() if not (self.li_only and n.startswith("head."))]
            g.append({"params": ps, "lr": self.a.vision_lr})
        return g

    def set_vectors(self, texts: list, V: np.ndarray) -> None:
        """text_tower first: the frozen first-stage vector of every text this scorer will see."""
        self.vec = {t: i for i, t in enumerate(texts)}
        self.V = torch.tensor(np.asarray(V, np.float32), device=self.device)

    def encode_full(self, texts: list, amp: bool) -> tuple:
        """(pooled task vectors in the glyph space; token vectors and real-token mask with li)."""
        ctx = self.amp_ctx() if amp else contextlib.nullcontext()
        if self.tower == "first":
            q = self.V[torch.tensor([self.vec[t] for t in texts], device=self.device)]
            with ctx:
                v = self.text(q)
            return F.normalize(v.float(), dim=-1), None, None
        if self.lower:                                 # SigLIP 2 was trained on lowercased text
            texts = [t.lower() for t in texts]
        if self.tower == "e5":
            enc = self.tok(["query: " + t for t in texts], padding=True, max_length=self.max_len,
                           truncation=True, return_tensors="pt").to(self.device)
            with ctx:
                h = self.text(**enc).last_hidden_state.float()
                m = enc["attention_mask"].unsqueeze(-1).float()
                v = self.extra["proj"](F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1e-9), dim=-1))
            return F.normalize(v.float(), dim=-1), None, None
        enc = self.tok(texts, padding="max_length", max_length=self.max_len, truncation=True,
                       return_tensors="pt").to(self.device)
        enc.pop("attention_mask", None)
        H = M = None
        with ctx:
            o = self.text(**enc)
            v = _out(o)
            if "proj" in self.extra:
                v = self.extra["proj"](v)
            if self.li:
                # the tokenizer's pad id: SigLIP 2's config names another one
                M = enc["input_ids"] != self.tok.pad_token_id
                L = max(1, int(M.sum(1).max()))        # right-padded: the rest is padding everywhere
                M, H = M[:, :L], self.extra["li_t"](o.last_hidden_state[:, :L])
        if H is not None:
            H = F.normalize(H.float(), dim=-1)
        return F.normalize(v.float(), dim=-1), H, M

    def encode_text(self, texts: list, amp: bool) -> torch.Tensor:
        return self.encode_full(texts, amp)[0]

    def glyph_feats(self, u: torch.Tensor, amp: bool) -> tuple:
        """Pooled vectors and (with li) patch vectors of these icon indices, with gradient
        through whatever trains."""
        ctx = self.amp_ctx() if amp else contextlib.nullcontext()
        G = P = None
        with ctx:
            if self.tail is not None:
                h = self.tail.states(self.hcache[u] if amp else self.hcache[u].float())
                G = self.tail.head(h)
                if self.li:
                    P = self.extra["li_v"](pool_patches(h, self.li_grid))
            else:
                G = self.G[u]
                if self.P is not None:
                    P = self.P[u]
                elif self.li:
                    P = self.extra["li_v"](self.hpatch[u] if amp else self.hpatch[u].float())
        G = F.normalize(G.float(), dim=-1) if self.tail is not None else G
        return G, (F.normalize(P.float(), dim=-1) if P is not None else None)

    def glyphs(self, icons, amp: bool) -> torch.Tensor:
        """Glyph vectors for these icon indices (with gradient through a trained tail)."""
        ix = torch.as_tensor(icons, device=self.device)
        if self.tail is None:
            return self.G[ix]
        u, inv = torch.unique(ix, return_inverse=True)
        return self.glyph_feats(u, amp)[0][inv]

    def __call__(self, texts: list, icons: list) -> torch.Tensor:
        s = self._score(texts, icons, self.amp)
        if self.amp and not bool(torch.isfinite(s).all()):
            if torch.is_grad_enabled():
                self.retries += 1
                self.recent.append(1)
            s = self._score(texts, icons, False)
        elif self.amp and torch.is_grad_enabled():
            self.recent.append(0)
        return s

    def _score(self, texts: list, icons: list, amp: bool) -> torch.Tensor:
        uniq = list(dict.fromkeys(texts))
        at = {t: i for i, t in enumerate(uniq)}
        ti = torch.tensor([at[t] for t in texts], device=self.device)
        if not getattr(self, "li", False):
            T = self.encode_text(uniq, amp)
            self.last = (uniq, T)                      # the distillation reads the step's vectors
            return self.logit_scale.exp() * (T[ti] * self.glyphs(icons, amp)).sum(-1)
        T, H, M = self.encode_full(uniq, amp)
        self.last = (uniq, T)
        u, inv = torch.unique(torch.as_tensor(icons, device=self.device), return_inverse=True)
        G, P = self.glyph_feats(u, amp)
        s = self.li_scale.exp() * maxsim(H[ti], M[ti], P[inv])
        return s if self.li_only else s + self.logit_scale.exp() * (T[ti] * G[inv]).sum(-1)

    # --- distillation (kd_teacher): the teacher's text vectors live in the same glyph space ---

    def set_teacher(self, texts: list, V: np.ndarray, log_scale: float, G: np.ndarray) -> None:
        """The teacher's vector of every text a step can see. Its glyph vectors must be ours."""
        gap = float(np.abs(np.asarray(G, np.float32) - self.G.cpu().numpy()).max())
        if gap > 1e-3:
            raise SystemExit(f"the teacher's glyph vectors are not this run's (max |Δ| {gap:.4f})")
        self.teacher = {"at": {t: i for i, t in enumerate(texts)},
                        "V": torch.tensor(np.asarray(V), device=self.device), "scale": math.exp(log_scale)}

    def kd_loss(self, extra: list) -> torch.Tensor:
        """KL(teacher ‖ student) between their softmaxes over every glyph at temperature kd_tau,
        averaged over the texts just scored and `extra` unlabelled ones. The teacher learnt its
        scale on lists of 20, so over 2,862 glyphs it is nearly flat (GLY@so-img: 5% of the mass
        on its top 20 at temperature 1, 80% at 0.25): without sharpening there is little to teach."""
        uniq, T = self.last
        if extra:
            T, uniq = torch.cat([T, self.encode_text(extra, self.amp)]), uniq + extra
        t = self.teacher
        V = t["V"][torch.tensor([t["at"][x] for x in uniq], device=self.device)].float()
        tau = self.a.kd_tau
        p = torch.log_softmax(t["scale"] / tau * V @ self.G.T, 1)
        q = torch.log_softmax(self.logit_scale.exp() / tau * T @ self.G.T, 1)
        return (p.exp() * (p - q)).sum(1).mean()

    @torch.no_grad()
    def all_feats(self) -> tuple:
        """Every icon's pooled vector and (with li) its patch vectors in fp16, as inference uses them."""
        if self.tail is None and (not self.li or self.P is not None):
            return self.G, self.P
        was = self.tail.training if self.tail is not None else None
        if self.tail is not None:
            self.tail.eval()
        Gs, Ps = [], []
        for s0 in range(0, len(self.names), 128):
            G, P = self.glyph_feats(torch.arange(s0, min(s0 + 128, len(self.names)), device=self.device), False)
            Gs.append(G)
            if P is not None:
                Ps.append(P.half())
        if self.tail is not None:
            self.tail.train(was)
        return torch.cat(Gs), (torch.cat(Ps) if Ps else None)

    def all_glyphs(self) -> torch.Tensor:
        return self.all_feats()[0]

    @torch.no_grad()
    def score_lists(self, lists: list, chunk: int = 128) -> list:
        was = self.text.training
        self.text.eval()
        G, P = self.all_feats()
        uniq = list(dict.fromkeys(L["text"] for L in lists))
        parts = [self.encode_full(uniq[s0:s0 + chunk], self.amp) for s0 in range(0, len(uniq), chunk)]
        T = torch.cat([p[0] for p in parts])
        toks = [(H[i], M[i]) for _, H, M in parts if H is not None for i in range(len(H))]
        at = {t: i for i, t in enumerate(uniq)}
        out = []
        for L in lists:
            c, j = torch.as_tensor(L["cands"], device=self.device), at[L["text"]]
            s = 0.0 if self.li_only else self.logit_scale.exp() * (G[c] @ T[j])
            if self.li:
                H, M = toks[j]
                n = len(c)
                s = s + self.li_scale.exp() * maxsim(H.expand(n, *H.shape), M.expand(n, *M.shape), P[c].float())
            out.append(s.float().cpu().numpy())
        self.text.train(was)
        return out

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        keep = {n for n, p in self.text.named_parameters() if p.requires_grad}
        torch.save({k: v.detach().cpu() for k, v in self.text.state_dict().items() if k in keep},
                   path / "text_delta.pt")
        G, P = self.all_feats()
        np.savez(path / "glyph_vectors.npz", names=np.array(self.names),
                 matrix=G.cpu().numpy().astype(np.float32), model=self.a.model)
        if P is not None:                              # projected: 2,862 x li_grid² x li_dim in fp16
            np.savez(path / "patches.npz", names=np.array(self.names), matrix=P.cpu().numpy())
        if len(self.extra):
            torch.save({k: {n: v.detach().cpu() for n, v in m.state_dict().items()}
                        for k, m in self.extra.items() if k != "li_v"}, path / "extra.pt")
        (path / "glyph.json").write_text(json.dumps({
            "logit_scale": float(self.logit_scale.detach()), "base_model": self.a.model, "text_tower": self.tower,
            "base_run": self.base_run, "li": self.li, "li_only": self.li_only, "li_grid": self.li_grid,
            "li_dim": self.li_dim, "li_scale": float(self.li_scale.detach())}))
        if self.tok is not None:
            self.tok.save_pretrained(path)


def distill_setup(name: str, a, lists: Lists, scorer: GlyphScorer, dev: str) -> list:
    """What a session-L text side needs before the first step: the frozen first-stage vectors
    (text_tower first) and the teacher's text vectors, for every text the run will see: its
    epochs' lists, the validation rows, the unlabelled extras. Returns the extras."""
    texts = {lists.text(q) for ep in range(a.epochs) for q in lists.epoch_lists(ep, a.seed, a.judge_per_epoch)}
    texts = sorted(texts | set(lists.extra))
    if a.text_tower == "first":
        every = sorted(set(texts) | {lists.text(q) for q in lists.val_rows})
        man = lists.manifest
        scorer.set_vectors(every, cached_vectors(a, a.model, every, lambda ts: e5_text_vectors(
            Path(a.models) / a.model, ts, dev, man["query_prefix"], man["max_query_len"])))
    if not a.kd_teacher:
        return []
    src = Path(a.models) / a.kd_teacher
    if not (src / "glyph.json").exists():
        raise SystemExit(f"no teacher at {src} (ks.get_model('{a.kd_teacher}'))")
    info = json.loads((src / "glyph.json").read_text())

    def teach(ts: list) -> np.ndarray:
        t = GlyphScorer(argparse.Namespace(model=info["base_model"], init=str(src), max_len=64, glyph_vectors="",
                                           vision_layers=0, models=a.models), lists.names, dev, train=False)
        t.text.eval()
        order, vs = sorted(range(len(ts)), key=lambda i: len(ts[i])), []
        with torch.inference_mode():
            for s0 in range(0, len(ts), 128):
                part = [ts[i] for i in order[s0:s0 + 128]]
                v = t.encode_text(part, t.amp)
                if not bool(torch.isfinite(v).all()):
                    v = t.encode_text(part, False)
                vs.append(v.cpu().numpy().astype(np.float16))
        V = np.concatenate(vs)
        back = np.empty_like(V)
        back[order] = V
        return back

    V = cached_vectors(a, a.kd_teacher, texts, teach)
    if dev == "cuda":
        torch.cuda.empty_cache()
    z = np.load(src / "glyph_vectors.npz")
    scorer.set_teacher(texts, V, info["logit_scale"], align_rows(z["names"], z["matrix"].astype(np.float32), lists.names)[0])
    log(f"{name}: distilled from {a.kd_teacher} over {len(scorer.G)} glyphs, weight {a.kd_weight}, temperature {a.kd_tau}; "
        f"{len(texts)} texts, {len(lists.extra)} of them unlabelled")
    return lists.extra


# --- cross-encoder and decoder rerankers ---------------------------------------------------

class PairScorer:
    """One score per (query, icon document) pair: a cross-encoder's logit, or for a Qwen3
    reranker logit(yes) - logit(no) at the last position (left padding).

    Picture tokens (--glyph-tokens k, cross-encoders only, session I): the icon document
    starts with k <mask> tokens, and their input embeddings become <mask>'s embedding plus a
    projection of the icon's glyph vector (frozen SigLIP 2 image tower -> MLP -> k vectors, as
    LLaVA's projector). The MLP's last layer starts at zero, so the untrained model is the
    plain cross-encoder reading k mask tokens. `names` (icon names, in docs' order) joins the
    glyph vectors to the documents."""

    def __init__(self, a, docs: list, device: str, train: bool = True, names: list = None,
                 root: Path = None, out=None):
        from transformers import AutoTokenizer
        self.kind, self.device, self.a = a.kind, device, a
        self.amp = device == "cuda"
        self.amp_ctx = lambda: torch.autocast("cuda", dtype=torch.float16)   # a test swaps in CPU bf16
        self.retries = 0                                  # training batches scored again in fp32
        self.recent = collections.deque(maxlen=200)       # 1 per training batch that needed it
        src = a.init or a.model
        if self.kind == "qwen":
            from transformers import AutoModelForCausalLM
            self.tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
            base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
            self.yes = self.tok.convert_tokens_to_ids("yes")
            self.no = self.tok.convert_tokens_to_ids("no")
            if a.lora:
                from peft import LoraConfig, PeftModel, get_peft_model
                if a.init:
                    base = PeftModel.from_pretrained(base, a.init, is_trainable=train)
                else:
                    cfg = LoraConfig(r=a.lora, lora_alpha=2 * a.lora, lora_dropout=0.05, task_type="CAUSAL_LM",
                                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                     "gate_proj", "up_proj", "down_proj"])
                    base = get_peft_model(base, cfg)
            self.model = base.to(device)
            self.lm = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
            if a.checkpointing and train:
                self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                self.lm.enable_input_require_grads()
            # documents cut to max_doc_len tokens once (the template must survive truncation)
            ids = self.tok(docs, add_special_tokens=False, truncation=True, max_length=a.max_doc_len)["input_ids"]
            self.docs = [self.tok.decode(x) for x in ids]
            self.prefix = QWEN_PREFIX
        else:
            from transformers import AutoModelForSequenceClassification
            self.tok = AutoTokenizer.from_pretrained(src)
            self.model = AutoModelForSequenceClassification.from_pretrained(src, num_labels=1).to(device)
            # the 250k-token embedding table stays frozen, as in train_f1.py: most of the
            # model's size, and its Adam state would cost ~3 GB on bge-reranker-v2-m3
            self.model.get_input_embeddings().weight.requires_grad_(False)
            if a.checkpointing and train:
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.docs = docs
        self.proj = None
        if getattr(a, "glyph_tokens", 0):
            if self.kind != "ce":
                raise SystemExit("--glyph-tokens is for cross-encoders (kind ce)")
            self._init_glyph(a, names, root, out, src)

    def _init_glyph(self, a, names: list, root, out, src) -> None:
        k, d = a.glyph_tokens, self.model.config.hidden_size
        saved = Path(src) / "glyph_tokens.pt" if src and Path(src).is_dir() else None
        if saved is not None and saved.exists():     # a trained run: its projector and its vectors
            st = torch.load(saved, map_location="cpu")
            G, miss = align_rows(st["names"], st["vectors"].numpy(), names)
            if miss:
                log(f"picture tokens: {miss} icons without a glyph vector (zeros)")
        else:
            G = glyph_vectors(a.glyph_model, names, self.device, root, out, a.glyph_vectors)
            if a.glyph_shuffle:                       # the control: every icon gets another's glyph
                G = G[derangement(len(G), a.seed)]
            st = None
        self.G = torch.tensor(G, dtype=torch.float32, device=self.device)
        self.proj = nn.Sequential(nn.Linear(self.G.shape[1], d), nn.GELU(), nn.Linear(d, k * d)).to(self.device)
        nn.init.zeros_(self.proj[2].weight)
        nn.init.zeros_(self.proj[2].bias)
        if st is not None:
            self.proj.load_state_dict(st["proj"])
        self.k, self.d, self.names = k, d, names
        self.mask_id = self.tok.mask_token_id
        self.ph = self.tok.mask_token * k + " "
        log(f"picture tokens: {k} per icon from {self.G.shape[1]}-d glyph vectors"
            f"{' (shuffled: the control)' if a.glyph_shuffle and st is None else ''}")

    def params(self) -> list:
        ps = [p for p in self.model.parameters() if p.requires_grad]
        return ps + (list(self.proj.parameters()) if self.proj is not None else [])

    def param_groups(self) -> list:
        g = [{"params": [p for p in self.model.parameters() if p.requires_grad]}]
        if self.proj is not None:          # a new layer: its own, larger rate (as LLaVA's projector)
            g.append({"params": list(self.proj.parameters()), "lr": self.a.glyph_lr})
        return g

    def __call__(self, texts: list, icons: list) -> torch.Tensor:
        """Scores in fp32. Under AMP, a batch whose fp16 scores are not finite is scored
        again without autocast (Qwen3 was trained in bf16 and can overflow fp16)."""
        s = self._score(texts, icons, self.amp)
        if self.amp and not bool(torch.isfinite(s).all()):
            if torch.is_grad_enabled():
                self.retries += 1
                self.recent.append(1)
            s = self._score(texts, icons, False)
        elif self.amp and torch.is_grad_enabled():
            self.recent.append(0)
        return s

    def _score(self, texts: list, icons: list, amp: bool) -> torch.Tensor:
        a = self.a
        ctx = self.amp_ctx() if amp else contextlib.nullcontext()
        if self.kind == "qwen":
            inp = [f"{self.prefix}<Instruct>: {QWEN_INSTRUCTION}\n<Query>: {t}\n<Document>: {self.docs[i]}{QWEN_SUFFIX}"
                   for t, i in zip(texts, icons)]
            # no truncation: the documents are cut already, and a cut template loses its suffix
            enc = self.tok(inp, padding=True, return_tensors="pt").to(self.device)
            with ctx:
                h = self.lm.model(**enc).last_hidden_state[:, -1]
            # logit(yes) - logit(no) in fp32, outside autocast: inside it the matmul runs in
            # fp16 whatever its inputs, and Half scores crashed session G's step_fn
            w = self.lm.lm_head.weight
            return h.float() @ (w[self.yes] - w[self.no]).float()
        if self.proj is not None:
            return self._score_glyph(texts, icons, ctx)
        enc = self.tok(texts, [self.docs[i] for i in icons], padding=True, truncation="only_second",
                       max_length=a.max_len, return_tensors="pt").to(self.device)
        with ctx:
            return self.model(**enc).logits.squeeze(-1).float()

    def _score_glyph(self, texts: list, icons: list, ctx) -> torch.Tensor:
        mt = self.tok.mask_token
        texts = [t.replace(mt, " ") for t in texts]          # the k mask tokens are the only ones
        enc = self.tok(texts, [self.ph + self.docs[i] for i in icons], padding=True,
                       truncation="only_second", max_length=self.a.max_len, return_tensors="pt").to(self.device)
        ids = enc.pop("input_ids")
        m = ids == self.mask_id
        if not bool((m.sum(1) == self.k).all()):
            raise RuntimeError(f"expected {self.k} picture tokens per pair, got {m.sum(1).tolist()}")
        emb = self.model.get_input_embeddings()(ids)
        with ctx:
            delta = self.proj(self.G[torch.as_tensor(icons, device=self.device)])
        new = emb[m].view(-1, self.k, self.d) + delta.float().view(-1, self.k, self.d).to(emb.dtype)
        emb = emb.masked_scatter(m[..., None], new.reshape(-1, self.d))
        with ctx:
            return self.model(inputs_embeds=emb, **enc).logits.squeeze(-1).float()

    @torch.no_grad()
    def score_lists(self, lists: list, chunk: int = 64) -> list:
        was = self.model.training
        self.model.eval()
        pairs = [(li, t) for li, L in enumerate(lists) for t in range(len(L["cands"]))]
        out = [np.zeros(len(L["cands"]), np.float32) for L in lists]
        for s in range(0, len(pairs), chunk):
            part = pairs[s:s + chunk]
            v = self([lists[li]["text"] for li, _ in part],
                     [lists[li]["cands"][t] for li, t in part]).cpu().numpy()
            for (li, t), x in zip(part, v):
                out[li][t] = x
        self.model.train(was)
        return out

    def save(self, path: Path) -> None:
        self.model.save_pretrained(path, safe_serialization=True)
        self.tok.save_pretrained(path)
        if self.proj is not None:          # the projector and the (possibly shuffled) vectors it read
            torch.save({"proj": self.proj.state_dict(), "names": list(self.names), "vectors": self.G.cpu(),
                        "k": self.k, "shuffle": bool(self.a.glyph_shuffle)}, path / "glyph_tokens.pt")


# --- set-wise reranker over frozen first-stage vectors -------------------------------------

class SetReranker(nn.Module):
    """Scores the first stage's top K for one query. Per candidate: its icon vector e, the
    products q_t*e and q_p*e with the title and parent query vectors (whose sums are the
    first stage's cosines), and with feats the three first-stage scores (title, parent,
    fused) and a rank embedding. A query token carries [q_t, q_p]. attend=True: a small
    transformer encoder over [query token, candidates], so each candidate sees the others;
    attend=False: an MLP per candidate (sees only the query). The output layer starts at
    zero and, with feats, adds alpha * the fused first-stage score, so an untrained model
    ranks exactly as the first stage."""

    def __init__(self, d: int, hidden: int = 256, layers: int = 2, heads: int = 4, feats: bool = True,
                 attend: bool = True, k: int = K, dropout: float = 0.1, alpha: float = 20.0):
        super().__init__()
        self.feats, self.attend = feats, attend
        self.cand = nn.Sequential(nn.Linear(3 * d + (3 if feats else 0), hidden), nn.GELU(),
                                  nn.Linear(hidden, hidden))
        self.query = nn.Linear(2 * d, hidden)
        self.rank = nn.Embedding(k, hidden) if feats else None
        if attend:
            layer = nn.TransformerEncoderLayer(hidden, heads, 4 * hidden, dropout, batch_first=True,
                                               norm_first=True, activation="gelu")
            self.mix = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        else:
            self.mix = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 4 * hidden), nn.GELU(),
                                     nn.Dropout(dropout), nn.Linear(4 * hidden, hidden))
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)
        self.alpha = nn.Parameter(torch.tensor(float(alpha))) if feats else None

    def forward(self, qt, qp, E, s, valid):
        """qt, qp (B, d); E (B, L, d) candidate vectors; s (B, L, 3) first-stage scores;
        valid (B, L) real candidates. Returns (B, L) scores."""
        x = [E, qt[:, None] * E, qp[:, None] * E] + ([s] if self.feats else [])
        c = self.cand(torch.cat(x, -1))
        if self.rank is not None:
            c = c + self.rank.weight[None, :c.shape[1]]
        q = self.query(torch.cat([qt, qp], -1))[:, None]
        if self.attend:
            pad = torch.cat([torch.zeros_like(valid[:, :1]), ~valid], 1)
            h = self.mix(torch.cat([q, c], 1), src_key_padding_mask=pad)[:, 1:]
        else:
            h = c + self.mix(c + q)
        out = self.out(h).squeeze(-1)
        if self.feats:
            out = out + self.alpha * s[..., 2]
        return out


def first_stage_vectors(a, lists: Lists, rows: list, device: str, first: str = None, src: Path = None) -> dict:
    """A first stage's query vectors (title and parent view) for these rows and its icon
    matrix, cached in <out>/vectors/<first>.npz (fp16). Mean-pooled, normalized e5 with the
    "query: " prefix and max length 64, as tcr/finetune.py's matcher encodes. Default: --first
    from --models; an out-of-fold model passes its own name and checkpoint dir."""
    from transformers import AutoModel, AutoTokenizer
    first = first or a.first
    want = sorted({q["_i"] for q in rows})
    sha = hashlib.sha1(json.dumps(want).encode()).hexdigest()
    path = Path(a.out) / "vectors" / f"{first}-{sha[:8]}.npz"
    if path.exists():
        d = np.load(path)
        if str(d["rows_sha1"]) == sha:
            log(f"{first}: vectors from {path}")
            return {"rows": d["rows"], "qt": d["qt"], "qp": d["qp"], "icons": d["icons"]}
    src = src or Path(a.models) / first
    if not (src / "config.json").exists():
        raise SystemExit(f"no first-stage checkpoint at {src} (ks.get_model('{first}'))")
    im = np.load(src / "icon_matrix.npz")
    pos = {str(n): j for j, n in enumerate(im["names"])}
    names = [r["name"] for r in lists.icons]
    missing = [n for n in names if n not in pos]
    if missing:
        raise SystemExit(f"{src}/icon_matrix.npz lacks {len(missing)} icons of icons.jsonl")
    icons = im["matrix"][[pos[n] for n in names]].astype(np.float16)
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModel.from_pretrained(src).to(device).eval()
    if device == "cuda":
        model.half()
    prefix, ml = lists.manifest["query_prefix"], lists.manifest["max_query_len"]
    by_i = {q["_i"]: q for q in rows}

    def enc(texts):
        out = []
        with torch.inference_mode():
            for s in range(0, len(texts), 256):
                e = tok([prefix + t for t in texts[s:s + 256]], padding=True, truncation=True,
                        max_length=ml, return_tensors="pt").to(device)
                h = model(**e).last_hidden_state.float()
                m = e["attention_mask"].unsqueeze(-1).float()
                out.append(F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1e-9), dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float16)

    t0 = time.time()
    qt = enc([by_i[i]["text"] for i in want])
    has_p = [i for i in want if by_i[i].get("text_parent")]
    qp = qt.copy()
    if has_p:
        vp = enc([by_i[i]["text_parent"] for i in has_p])
        at = {i: j for j, i in enumerate(want)}
        qp[[at[i] for i in has_p]] = vp
    log(f"{first}: encoded {len(want)} rows ({len(has_p)} with a parent) in {time.time() - t0:.0f} s")
    model = None                  # frees the encoder; enc() is not called after this
    if device == "cuda":
        torch.cuda.empty_cache()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")      # atomic: two GPU queues share it
    with open(tmp, "wb") as f:
        np.savez(f, rows=np.array(want), qt=qt, qp=qp, icons=icons, rows_sha1=sha, first=first)
    tmp.rename(path)
    return {"rows": np.array(want), "qt": qt, "qp": qp, "icons": icons}


def wait_for_run(a, run: str, minutes: float = 90) -> Path:
    """A train_f1.py run's best checkpoint in --out, waiting (the other GPU's queue) up to
    `minutes` for its done.json."""
    d = Path(a.out) / run.replace("@", "-")
    t0 = time.time()
    while not (d / "done.json").exists():
        if (time.time() - t0) / 60 > minutes:
            raise RuntimeError(f"{run} did not finish within {minutes} min ({d})")
        log(f"waiting for {run} (the other GPU) ...")
        time.sleep(60)
    if not (d / "best" / "icon_matrix.npz").exists():
        raise RuntimeError(f"{d}/best has no checkpoint")
    return d / "best"


def oof_vectors(a, lists: Lists, train_rows: list, dev: str) -> dict:
    """Vectors for --oof: each training row from the fold model that never saw its half of
    the source tasks (the first --oof run left out fold A, the second fold B), each with that
    model's own icon matrix; the val rows from the full --first, as at test time. Returns
    the usual dict plus "which" (per row: 0 = --first, 1 = fold A's model, 2 = fold B's)."""
    runs = a.oof.split(",")
    assert len(runs) == 2, "--oof takes two train_f1.py runs: the one without fold A, then without fold B"
    parts = [first_stage_vectors(a, lists, lists.val_rows, dev)]
    for fold, run in zip("AB", runs):
        rows = [q for q in train_rows if fold_of(q) == fold]
        src = wait_for_run(a, run)
        parts.append(first_stage_vectors(a, lists, rows, dev, first=run.replace("@", "-"), src=src))
        log(f"{run}: {len(rows)} fold-{fold} training rows encoded by the model that never saw them")
    return {"rows": np.concatenate([p["rows"] for p in parts]),
            "qt": np.concatenate([p["qt"] for p in parts]), "qp": np.concatenate([p["qp"] for p in parts]),
            "icons": np.stack([p["icons"] for p in parts]),
            "which": np.concatenate([np.full(len(p["rows"]), m) for m, p in enumerate(parts)])}


class SetData:
    """Per row: the first stage's top K by max(title, parent) cosine, the grades known for
    them, and the tensors the set model reads (on the device, built per batch). vec["icons"]
    is one icon matrix (N, d) or, for out-of-fold vectors, one per model (M, N, d) with
    vec["which"] naming each row's model."""

    def __init__(self, lists: Lists, vec: dict, device: str):
        self.dev = device
        icons = vec["icons"] if vec["icons"].ndim == 3 else vec["icons"][None]
        self.I = torch.tensor(icons, dtype=torch.float32, device=device)          # (M, N, d)
        which = vec.get("which")
        which = np.zeros(len(vec["rows"]), np.int64) if which is None else np.asarray(which, np.int64)
        self.which = torch.tensor(which, device=device)
        self.at = {int(r): j for j, r in enumerate(vec["rows"])}
        self.qt = torch.tensor(vec["qt"], dtype=torch.float32, device=device)
        self.qp = torch.tensor(vec["qp"], dtype=torch.float32, device=device)
        self.lists = lists
        self.top = {}
        for m in range(self.I.shape[0]):
            rows = [r for r in self.at if which[self.at[r]] == m]
            for s in range(0, len(rows), 4096):
                part = rows[s:s + 4096]
                j = torch.tensor([self.at[r] for r in part], device=device)
                st, sp = self.qt[j] @ self.I[m].T, self.qp[j] @ self.I[m].T
                top = torch.maximum(st, sp).topk(K, dim=1).indices.cpu().numpy()
                for r, t in zip(part, top):
                    self.top[r] = t

    def batch(self, qrows: list) -> tuple:
        j = torch.tensor([self.at[q["_i"]] for q in qrows], device=self.dev)
        cands = torch.tensor(np.stack([self.top[q["_i"]] for q in qrows]), device=self.dev)
        qt, qp = self.qt[j], self.qp[j]
        E = self.I[self.which[j][:, None], cands]             # (B, K, d), each row's own model
        st = (E * qt[:, None]).sum(-1)
        sp = (E * qp[:, None]).sum(-1)
        s = torch.stack([st, sp, torch.maximum(st, sp)], -1)
        g = torch.full(cands.shape, -1.0, device=self.dev)
        for b, q in enumerate(qrows):
            kn = self.lists.known(q)
            for t, i in enumerate(self.top[q["_i"]]):
                if int(i) in kn:
                    g[b, t] = kn[int(i)]
        valid = torch.ones_like(g, dtype=torch.bool)
        return qt, qp, E, s, valid, g, cands


@torch.no_grad()
def first_stage_lists(data: SetData, lists: Lists, model=None) -> list:
    """The val rows' lists from the first stage's top K: cands, grades (-1 unknown), the
    fused first-stage score per cand ("first") and, given a set model, its score ("score")."""
    out = []
    for s0 in range(0, len(lists.val_rows), 512):
        part = lists.val_rows[s0:s0 + 512]
        qt, qp, E, s, valid, g, cands = data.batch(part)
        sc = model(qt, qp, E, s, valid).cpu().numpy() if model is not None else None
        first = s[..., 2].cpu().numpy()
        for b in range(len(part)):
            L = {"cands": cands[b].tolist(), "grades": g[b].tolist(), "first": first[b]}
            if sc is not None:
                L["score"] = sc[b]
            out.append(L)
    return out


# --- training ------------------------------------------------------------------------------

def pick_device(want: str) -> str:
    if want != "auto":
        return want
    return "cuda" if torch.cuda.is_available() else "cpu"     # never train on MPS (f1-dual-encoder §9)


def resolve(a, name: str):
    """The run's settings: DEFAULTS < preset < command-line flags given explicitly."""
    if name not in PRESETS and not a.smoke:
        raise SystemExit(f"{name} is not a preset in train_rerank.py: {sorted(PRESETS)}")
    cfg = {**DEFAULTS, **PRESETS.get(name, {})}
    for k, v in vars(a).items():
        if k in DEFAULTS and v is not None:
            cfg[k] = v
    r = argparse.Namespace(**{**vars(a), **cfg})
    if r.smoke:
        r.val_n = 30
        if r.kind in ("ce", "qwen"):
            r.lists = 1
            r.judge_per_epoch = min(r.judge_per_epoch, 60)
        if r.kind == "glyph":       # a trained vision tail: ~20 glyphs per list through its fp32 blocks
            r.lists, r.epochs = (2 if r.vision_layers else 8), 1
    return r


def train(name: str, a, root: Path) -> None:
    out = Path(a.out) / name.replace("@", "-")
    if (out / "done.json").exists():
        log(f"{name}: done already, skipped")
        return
    a = resolve(a, name)
    dev = pick_device(a.device)
    if dev == "cpu":
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    lists = Lists(root, a)
    log(f"{name}: kind {a.kind}, device {dev}; {len(lists.vlm_rows)} VLM rows, {len(lists.judge_rows)} "
        f"judge rows ({a.judge_per_epoch} per epoch), {len(lists.val_rows)} val; unknown {a.unknown}")
    if out.exists() and any(out.iterdir()):
        # an earlier attempt that did not finish (train_rerank.py has no resume), e.g. brought
        # back by Kaggle's persistence: kept aside, so its log is not mixed with this one's
        old = out.with_name(f"{out.name}.old-{time.strftime('%Y%m%d-%H%M%S')}")
        out.rename(old)
        log(f"{name}: an unfinished earlier attempt moved to {old.name}")
    out.mkdir(parents=True, exist_ok=True)
    if a.kind in ("set", "pw"):
        return _guarded(name, out, lambda: train_set(name, a, lists, out, dev))
    return _guarded(name, out, lambda: train_pairs(name, a, lists, out, dev))


def _loop(name: str, a, out: Path, n_rows: int, steps_per_epoch: int, step_fn, eval_fn, save_fn,
          params: list, opt, dev: str, scorer=None) -> None:
    """The shared loop: warmup + linear decay, AMP scaler, evaluations, best checkpoint,
    patience, --max-minutes, done.json. step_fn returns (listnet, bce), (listnet, bce,
    scores) or (listnet, bce, scores, distillation loss); with scores, their size is logged. `scorer` (a PairScorer) is switched to fp32
    when fp16 keeps failing. Raises Diverged after more than 50 non-finite losses among the
    last 200 steps."""
    total = a.max_steps or steps_per_epoch * a.epochs
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    eval_at = {k * steps_per_epoch // a.evals_per_epoch for k in range(1, a.evals_per_epoch + 1)}
    logf = open(out / "train_log.jsonl", "a", encoding="utf-8")

    def write(rec):
        logf.write(json.dumps(rec) + "\n")
        logf.flush()

    st = {"step": 0, "best": -1.0, "bad": 0, "history": [], "nan": 0, "skipped": 0, "retries": 0}
    RUN["st"] = st
    recent_nan = collections.deque(maxlen=200)
    t0 = time.time()
    base = eval_fn()
    RUN["base"] = base
    write({"eval": "base", "step": 0, **base})
    log(f"{name} eval base: nDCG@5 {base['all']['ndcg5']:.4f} hit@1 {base['all']['hit1']:.4f} "
        f"(teacher order {base.get('first', {}).get('ndcg5')}) in {time.time() - t0:.0f} s")
    st["history"].append({"step": 0, **base})
    t_start, stop = time.time(), False
    def fresh():
        return {"listnet": 0.0, "bce": 0.0, "kd": 0.0, "n": 0, "sabs": 0.0, "smax": 0.0, "ns": 0}
    acc = fresh()
    t_log = time.time()
    while st["step"] < total and not stop:
        epoch = st["step"] // steps_per_epoch
        for b in range(steps_per_epoch):
            res = step_fn(epoch, b)
            ln, bce = res[0], res[1]
            # a zero weight must not let a non-finite BCE through (0 × nan = nan)
            loss = ln + a.bce_weight * bce if a.bce_weight else ln
            kd = res[3] if len(res) > 3 else None
            if kd is not None:
                loss = loss + a.kd_weight * kd
            ok = bool(torch.isfinite(loss))
            recent_nan.append(0 if ok else 1)
            if scorer is not None:
                st["retries"] = scorer.retries
            if not ok:
                st["nan"] += 1
                opt.zero_grad(set_to_none=True)
                if sum(recent_nan) > 50:
                    raise Diverged(f"{sum(recent_nan)} non-finite losses in the last {len(recent_nan)} "
                                   f"steps ({st['nan']} in all) at step {st['step']}")
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            before = scaler.get_scale() if scaler.is_enabled() else None
            scaler.step(opt)
            scaler.update()
            scale = scaler.get_scale() if scaler.is_enabled() else None
            if scale is not None and scale < before:   # inf/nan gradients: the step was skipped
                st["skipped"] += 1
            else:
                sched.step()
            if scorer is not None and scorer.amp and (sum(scorer.recent) > 20 or (scale is not None and scale < 1.0)):
                scorer.amp = False
                log(f"{name}: fp16 keeps failing ({sum(scorer.recent)} fp32 retries in the last "
                    f"{len(scorer.recent)} steps, scaler scale {scale}); training in fp32 from now on")
            st["step"] += 1
            acc["listnet"] += ln.item(); acc["bce"] += bce.item(); acc["n"] += 1
            acc["kd"] += kd.item() if kd is not None else 0.0
            if len(res) > 2 and res[2] is not None and res[2].numel():
                s_abs = res[2].detach().float().abs()
                acc["sabs"] += s_abs.mean().item(); acc["smax"] = max(acc["smax"], s_abs.max().item()); acc["ns"] += 1
            if st["step"] % 20 == 0 or a.smoke:
                dt = (time.time() - t_log) / acc["n"]
                mem = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else None
                diag = {"nan": st["nan"], "skipped": st["skipped"], "fp32_retries": st["retries"],
                        "scale": scale, "amp": scorer.amp if scorer is not None else None}
                if kd is not None:
                    diag["kd"] = round(acc["kd"] / acc["n"], 4)
                if acc["ns"]:
                    diag.update(s_abs_mean=round(acc["sabs"] / acc["ns"], 3), s_abs_max=round(acc["smax"], 3))
                write({"step": st["step"], "listnet": round(acc["listnet"] / acc["n"], 4),
                       "bce": round(acc["bce"] / acc["n"], 4), "lr": sched.get_last_lr()[0],
                       "sec_per_step": round(dt, 3), "max_mem_gb": mem, **diag})
                if st["step"] % 100 == 0 or a.smoke:
                    sz = (f", |s| {diag['s_abs_mean']:.2f} max {diag['s_abs_max']:.1f}" if acc["ns"] else "")
                    sz += f", kd {diag['kd']:.3f}" if "kd" in diag else ""
                    log(f"{name} step {st['step']}/{total} listnet {acc['listnet'] / acc['n']:.3f} "
                        f"bce {acc['bce'] / acc['n']:.3f}{sz}; nan {st['nan']}, skipped {st['skipped']}, "
                        f"fp32 {st['retries']}, scale {scale} ({dt:.2f} s/step, "
                        f"≤ {(total - st['step']) * dt / 60:.0f} min left)")
                acc = fresh()
                t_log = time.time()
            if a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes:
                log(f"{name}: --max-minutes reached")
                stop = True
            if (b + 1) in eval_at or st["step"] >= total or stop:
                m = eval_fn()
                rec = {"eval": "val", "step": st["step"], "epoch": round(st["step"] / steps_per_epoch, 2), **m}
                write(rec)
                st["history"].append({"step": st["step"], **m})
                log(f"{name} eval step {st['step']}: nDCG@5 {m['all']['ndcg5']:.4f} hit@1 {m['all']['hit1']:.4f} "
                    f"(en {m.get('en', {}).get('ndcg5')}, es+ru {m.get('es+ru', {}).get('ndcg5')})")
                if m["all"]["ndcg5"] > st["best"]:
                    st["best"], st["bad"] = m["all"]["ndcg5"], 0
                    save_fn(out / "best", st, m)
                else:
                    st["bad"] += 1
                    if st["bad"] >= a.patience:
                        log(f"{name}: no improvement in {a.patience} evaluations, stopping")
                        stop = True
            if stop or st["step"] >= total:
                break
    best = max(st["history"][1:], key=lambda h: h["all"]["ndcg5"]) if len(st["history"]) > 1 else None
    args = {k: v for k, v in vars(a).items() if isinstance(v, (str, int, float, bool, type(None), list))}
    (out / "done.json").write_text(json.dumps({
        "run": name, "kind": a.kind, "rows": n_rows, "steps": st["step"], "steps_per_epoch": steps_per_epoch,
        "base": base, "best": best, "nan_steps": st["nan"], "skipped_steps": st["skipped"],
        "fp32_retries": st["retries"],
        "train_minutes": round((time.time() - t_start) / 60, 1), "args": args}, indent=1))
    log(f"{name}: done; best nDCG@5 {st['best']:.4f} (base {base['all']['ndcg5']:.4f}) -> {out / 'best'}")


def _metrics(lists: list, scores: list, qrows: list) -> dict:
    """nDCG@5 / hit@1 of each list reordered by scores, overall, by language group and source."""
    per = {"all": [], "en": [], "es+ru": []}
    for L, s, q in zip(lists, scores, qrows):
        order = [L["cands"][j] for j in np.argsort(-np.asarray(s), kind="stable")]
        m = ndcg5(order, {i: g for i, g in zip(L["cands"], L["grades"]) if g >= 0} | q["grades"])
        per["all"].append(m)
        per["en" if q["lang"] == "en" else "es+ru"].append(m)
    return {k: summarize(v) for k, v in per.items() if v}


def meta(a, name: str, st: dict, m: dict) -> dict:
    return {"run": name, "kind": a.kind, "base_model": a.model, "first": a.first, "max_len": a.max_len,
            "max_doc_len": a.max_doc_len, "lora": a.lora, "feats": a.feats, "hidden": a.hidden,
            "layers": a.layers, "k": K, "qwen_instruction": QWEN_INSTRUCTION if a.kind == "qwen" else None,
            "step": st["step"], "val": m, "residual": bool(a.residual),
            "glyph_tokens": a.glyph_tokens, "glyph_shuffle": bool(a.glyph_shuffle), "glyph_model": a.glyph_model,
            "vision_layers": a.vision_layers, "text_tower": a.text_tower, "glyph_from": a.glyph_from,
            "kd_teacher": a.kd_teacher, "li": bool(a.li), "li_only": bool(a.li_only), "li_grid": a.li_grid}


def train_pairs(name: str, a, lists: Lists, out: Path, dev: str) -> None:
    if a.kind == "qwen":
        _need_peft()
    if a.kind == "glyph":
        scorer = GlyphScorer(a, lists.names, dev, root=lists.root, out=a.out)
    else:
        scorer = PairScorer(a, lists.docs, dev, names=lists.names, root=lists.root, out=a.out)
    params = scorer.params()
    log(f"{name}: {a.model}, {sum(p.numel() for p in params) / 1e6:.1f}M trainable parameters")
    groups = scorer.param_groups()
    beta = None
    if a.residual:            # score = CE + β · z(first stage); β learnt, at its own (larger) rate
        beta = nn.Parameter(torch.tensor(1.0, device=dev))
        groups.append({"params": [beta], "lr": a.beta_lr, "weight_decay": 0.0})
        params = params + [beta]
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.01)
    vdata = SetData(lists, first_stage_vectors(a, lists, lists.val_rows, dev), dev)
    val_lists = first_stage_lists(vdata, lists)
    for L, q in zip(val_lists, lists.val_rows):
        L["text"] = lists.text(q)
    del vdata
    first = _metrics(val_lists, [L["first"] for L in val_lists], lists.val_rows)["all"]
    log(f"{name}: val lists from {a.first}'s top {K}: nDCG@5 {first['ndcg5']} in that order")
    rows0 = lists.epoch_lists(0, a.seed, a.judge_per_epoch)
    steps_per_epoch = max(1, len(rows0) // a.lists)
    extras = distill_setup(name, a, lists, scorer, dev) if a.kind == "glyph" else []
    if extras:
        random.Random(a.seed).shuffle(extras)
    cache = {"epoch": -1, "rows": None}

    def step_fn(epoch, b):
        if cache["epoch"] != epoch:
            cache["epoch"], cache["rows"] = epoch, lists.epoch_lists(epoch, a.seed, a.judge_per_epoch)
        qrows = cache["rows"][b * a.lists:(b + 1) * a.lists]
        Ls = [group(lists.teacher_list(q, train=True), a, random.Random(f"{a.seed}:{epoch}:{q['_i']}"))
              for q in qrows]
        L = max(len(x["cands"]) for x in Ls)
        texts, icons, pos = [], [], []
        for li, x in enumerate(Ls):
            for t, i in enumerate(x["cands"]):
                texts.append(x["text"]); icons.append(i); pos.append((li, t))
        s_flat = scorer(texts, icons).float()     # the loss in fp32, whatever autocast gave
        s = torch.zeros(len(Ls), L, device=dev)
        idx = torch.tensor([li * L + t for li, t in pos], device=dev)
        s = s.view(-1).index_put((idx,), s_flat).view(len(Ls), L)
        g = torch.full((len(Ls), L), -1.0, device=dev)
        soft = torch.zeros(len(Ls), L, device=dev)
        zs = torch.zeros(len(Ls), L, device=dev)
        valid = torch.zeros(len(Ls), L, dtype=torch.bool, device=dev)
        for li, x in enumerate(Ls):
            n = len(x["cands"])
            g[li, :n] = torch.tensor(x["grades"], device=dev)
            soft[li, :n] = torch.tensor(x["soft"], device=dev)
            zs[li, :n] = torch.tensor(x["zsoft"], device=dev)
            valid[li, :n] = True
        if beta is not None:
            s = s + beta * zs
        losses = (*list_loss(s, g, valid, soft, a), s_flat.detach())
        if a.kind == "glyph" and scorer.teacher is not None:   # as many unlabelled texts as lists
            at = (epoch * steps_per_epoch + b) * a.lists
            ex = list(dict.fromkeys(extras[(at + k) % len(extras)] for k in range(a.lists))) if extras else []
            return (*losses, scorer.kd_loss(ex))
        return losses

    def eval_fn():
        sc = scorer.score_lists(val_lists, chunk=a.eval_chunk)
        if scorer.amp and not all(np.isfinite(x).all() for x in sc):
            log(f"{name}: fp16 gives non-finite scores; training and scoring in fp32 from now on")
            scorer.amp = False
            sc = scorer.score_lists(val_lists, chunk=a.eval_chunk)
        if beta is not None:
            b = float(beta.detach())
            sc = [x + b * zscore(np.asarray(L["first"], np.float32)) for x, L in zip(sc, val_lists)]
        m = _metrics(val_lists, sc, lists.val_rows)
        m["first"] = first
        if beta is not None:
            m["beta"] = round(float(beta.detach()), 4)
            log(f"{name}: beta {m['beta']}")
        return m

    def save_fn(path, st, m):
        tmp = path.with_name(path.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        scorer.save(tmp)
        extra = {"beta": float(beta.detach())} if beta is not None else {}
        (tmp / "rr_meta.json").write_text(json.dumps({**meta(a, name, st, m), **extra}, indent=1))
        shutil.rmtree(path, ignore_errors=True)
        tmp.rename(path)

    _loop(name, a, out, len(rows0), steps_per_epoch, step_fn, eval_fn, save_fn, params, opt, dev,
          scorer=scorer)


def train_set(name: str, a, lists: Lists, out: Path, dev: str) -> None:
    if a.oof:
        vec = oof_vectors(a, lists, lists.vlm_rows + lists.judge_rows, dev)
    else:
        vec = first_stage_vectors(a, lists, lists.vlm_rows + lists.judge_rows + lists.val_rows, dev)
    data = SetData(lists, vec, dev)
    d = data.I.shape[-1]
    model = SetReranker(d, a.hidden, a.layers, feats=a.feats, attend=a.kind == "set").to(dev)
    params = list(model.parameters())
    log(f"{name}: first stage {a.first} (d {d}); {sum(p.numel() for p in params) / 1e6:.2f}M parameters")
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    train_rows = lists.vlm_rows + lists.judge_rows      # all of them each epoch: the model is tiny
    steps_per_epoch = max(1, len(train_rows) // a.lists)
    order = {"epoch": -1, "rows": None}

    def step_fn(epoch, b):
        if order["epoch"] != epoch:
            r = list(train_rows)
            random.Random(a.seed * 1000 + epoch).shuffle(r)
            order["epoch"], order["rows"] = epoch, r
        model.train()
        qt, qp, E, s, valid, g, _ = data.batch(order["rows"][b * a.lists:(b + 1) * a.lists])
        return list_loss(model(qt, qp, E, s, valid), g, valid, None, a)

    @torch.no_grad()
    def eval_fn():
        model.eval()
        Ls = first_stage_lists(data, lists, model)
        m = _metrics(Ls, [L["score"] for L in Ls], lists.val_rows)
        m["first"] = _metrics(Ls, [L["first"] for L in Ls], lists.val_rows)["all"]
        return m

    def save_fn(path, st, m):
        tmp = path.with_name(path.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        torch.save(model.state_dict(), tmp / "model.pt")
        (tmp / "rr_meta.json").write_text(json.dumps({**meta(a, name, st, m), "d": d}, indent=1))
        shutil.rmtree(path, ignore_errors=True)
        tmp.rename(path)

    _loop(name, a, out, len(train_rows), steps_per_epoch, step_fn, eval_fn, save_fn, params, opt, dev)


def _need_peft() -> None:
    # one GPU queue at a time: two Qwen runs start together in session H, and two pips
    # changing the same site-packages at once can fail or leave it half-changed
    import fcntl
    with open("/tmp/train_rerank_pip.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _drop_old_torchao()           # before peft is imported at all
        try:
            import peft  # noqa: F401  (only whether it is installed)
        except ImportError:
            log("installing peft")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft"], check=True)


def _drop_old_torchao() -> None:
    """Kaggle's image has torchao 0.10 and an older peft that raises on any torchao below
    0.16 when it builds LoRA layers (session F's RR@qwen died of it); newer peft only warns.
    Nothing here uses torchao, so an old one is uninstalled before peft looks for it."""
    from importlib import invalidate_caches, metadata
    try:
        v = metadata.version("torchao")
    except metadata.PackageNotFoundError:
        return
    if tuple(int(x) for x in v.split(".")[:2] if x.isdigit()) >= (0, 16):
        return
    log(f"torchao {v} breaks peft's LoRA here; uninstalling it")
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=True)
    invalidate_caches()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="f1_data dir or .tar.gz")
    ap.add_argument("--out", required=True, help="runs dir")
    ap.add_argument("--run", required=True, help="preset name(s), comma-separated: " + ", ".join(PRESETS))
    ap.add_argument("--models", default="/tmp/ks/models", help="first-stage checkpoints (set / pw)")
    ap.add_argument("--smoke", action="store_true", help="60 + 60 training lists, 30 val, for a CPU test")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--init", default=None, help="start from this checkpoint (ce: a model dir; qwen: a LoRA dir)")
    ap.add_argument("--eval-chunk", type=int, default=64, help="pairs per forward in evaluation")
    for k, v in DEFAULTS.items():       # every preset setting can be overridden
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            ap.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes", "on"), default=None)
        else:
            ap.add_argument(flag, type=type(v) if v is not None else str, default=None)
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _on_sigterm)    # a killed run still writes failed.json
    root = open_data(Path(a.data))
    for name in a.run.split(","):
        t0 = time.time()
        try:
            train(name, a, root)
        except SystemExit:
            raise
        except Terminated:              # the session is ending: the rest of the queue too
            log(f"{name}: terminated after {(time.time() - t0) / 60:.0f} min; ending the queue")
            sys.exit(143)
        except Exception as e:          # one failed run (diverged, crashed) must not stop the queue
            import traceback
            traceback.print_exc()
            log(f"{name}: FAILED ({type(e).__name__}: {e}) after {(time.time() - t0) / 60:.0f} min")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
