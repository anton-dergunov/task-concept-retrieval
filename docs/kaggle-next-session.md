# Next Kaggle session: round 7, session G (prepared 2026-12-19)

The standing rules (settings, the bucket, persistence, limits) are in
[f1-kaggle-run.md](f1-kaggle-run.md); this file holds only what this session runs.
It is replaced for each new session; earlier versions are in git.

## Why

Session F ([reranker-plan.md](reranker-plan.md) §8): alone, every trained reranker lost to the
deployed big model on silver dev (mMiniLM 0.56–0.59, bge 0.61, against 0.661). Blended with it,
every one won on held-out halves: +0.015 to +0.021 nDCG@5, hit@1 0.782 → 0.81. The set models
over the first stage's frozen vectors learned nothing that transfers. The likely reason is
that the first stage trained on those same rows. RR@qwen died at start (Kaggle's torchao).
Session G ([reranker-plan.md](reranker-plan.md) §9) asks four things:

- **RR@qwen**, fixed: does an LLM reranker add more to the blend than an encoder?
- **RR@mini-res**: train the correction to the first stage directly (score = CE + β × the
  first stage's z-score), instead of blending afterwards.
- **RR@bge-soft**: bge with soft targets and a second epoch.
- **SET@small-oof**: stacking. Two small first stages, each trained without one half of the
  tasks, give every training row vectors from a model that never saw it. Does the set model
  then learn something?

Quota: account 2. This session takes ~7.5 h with both GPUs, ~9.5 h at worst (every cap).

## Before the session (once)

1. **The bucket** holds both first stages until 2027-01-08 (`f1/models/F1-all-large-para-all3k-vkd2.tar.zst`,
   `F1-all-kd-final-vkd2.tar.zst`; session F downloaded both). Nothing to do.
2. **The secret**: in account 2's notebook, menu *Add-ons* → *Secrets*: `GCS_KEY` must be
   listed with its checkbox ticked for this notebook.
3. **Upload the data**: Kaggle → *Datasets* → account 2's dataset that session F used
   (task-concept-retrieval-session-f-dataset) → *New Version* → upload
   `data/private/f1/f1_data.tar.gz` (114.9 MB, repacked 2026-12-19 at 11:01). It has the same rows, VLM lists,
   teacher scores and swap headings as session F's version (checked byte for byte). New are
   train_f1.py (`--fold`, the -oofA / -oofB presets) and train_rerank.py (the torchao fix,
   RR@mini-res, RR@bge-soft, SET@small-oof).
4. In the notebook's *Input* pane, keep only the new version attached. Cell 1 warns if
   another copy of the scripts is attached. If persistence brought back session F's
   /kaggle/working (cell 1 lists it), that is fine: its finished runs are skipped and
   not uploaded again.

## Session G (~7.5 h)

**Inputs:** only the new dataset version.
**Settings:** GPU T4 ×2, Internet on, Persistence **Files only**, secret `GCS_KEY` attached.

| GPU | queue, in order | estimate | cap |
|---|---|---:|---:|
| 0 | `F1@all-kd-final-vkd2-oofA` (the small model without fold A) | ~2.3 h | 200 min |
| 0 | `RR@qwen` (Qwen3-Reranker-0.6B, LoRA r 16) | ~4.4 h | 270 min |
| 1 | `F1@all-kd-final-vkd2-oofB` (without fold B) | ~2.3 h | 200 min |
| 1 | `RR@bge-soft` (2 epochs, soft targets) | ~4 h | 250 min |
| 1 | `RR@mini-res` (residual over the first stage) | ~50 min | 90 min |
| 1 | `SET@small-oof` (reads both fold models; oofA ended hours before) | ~10 min | 30 min |

The fold runs train on ~5,400 steps (half the pool, all of the free signal) at session F's
small-model speed (~1.55 s/step). Their cap pauses a run instead of ending it; a paused fold
run has no done.json, and SET@small-oof would then wait 90 min and fail. 200 min leaves
room. Each reranker arm stops at its cap and keeps its best evaluation.

Start the session, then *Run All* at once (or run cells 1–6 in order): cell 6 ends the session
by itself once everything is in the bucket.

```python
# 1. Setup: check the data, GPUs and the bucket
import sys
from pathlib import Path
sys.path.insert(0, str(next(Path("/kaggle/input").rglob("kaggle_session.py")).parent))
import kaggle_session as ks
ks.setup("7-G", vlm_sets={"cand2": 9307, "cand2f": 1424})
```

```python
# 2. The first stages: the rerankers' candidates and the set model's val vectors
ks.get_model("F1-all-large-para-all3k-vkd2")
ks.get_model("F1-all-kd-final-vkd2")
```

```python
# 3. Train: one queue per GPU (--max-minutes is each run's own cap)
ks.run({
    0: ["--run F1@all-kd-final-vkd2-oofA --max-minutes 200",
        "--run RR@qwen --max-minutes 270"],
    1: ["--run F1@all-kd-final-vkd2-oofB --max-minutes 200",
        "--run RR@bge-soft --max-minutes 250",
        "--run RR@mini-res --max-minutes 90",
        "--run SET@small-oof --max-minutes 30"],
})
```

```python
# 4. Package the finished runs (and the vectors) and upload them to the bucket
ks.finish()
```

```python
# 5. Show what is in the bucket (optional; cell 6 checks it again)
print(ks.S["uploaded"])
```

```python
# 6. Check every upload is in the bucket, then end the session (GPU hours stop).
# Afterwards the page shows "An unknown error occurred" and "Session Fatal": reload it.
ks.end_session()
```

**Check:**

- Cell 1, within a minute: the `data:` line lists train_f1.py and train_rerank.py;
  `queries.jsonl b8972e48b1f6; shipped teacher scores match: ['F1-all-large-all3k',
  'F1-all-large-e8']`; `VLM lists: {'train': 999, 'cand': 3000, 'cand2': 9307, 'cand2f':
  1424}`; two Tesla T4 lines; `bucket gs://…/f1/7-G/: write, read and delete work`.
- Cell 2 (~1–2 min): `downloaded 1.74 GB` and `downloaded 0.31 GB`, each followed by
  `ready in /tmp/ks/models/…`.
- Cell 3's first report (after 5 min), both logs:
  `F1@all-kd-final-vkd2-oofA: device cuda; ~6000 pool tasks (~43000 rows), ~71000
  free-signal rows …; fold A left out (~44000 rows)` (B: about the same), then `eval base`
  and steps at ~1.5 s/step.
- After ~2.3 h, gpu0.log: `RR@qwen: kind qwen …`, and possibly `torchao 0.10.0 breaks
  peft's LoRA here; uninstalling it`. Then `RR@qwen eval base: …` and training steps. A
  `FAILED` line here means the fix did not work: let the rest run and report it.
  gpu1.log: `RR@bge-soft: kind ce …; unknown soft`.
- Later in gpu1.log: `RR@mini-res: beta …` at each evaluation, then for SET@small-oof:
  `F1@all-kd-final-vkd2-oofA: … fold-A training rows encoded by the model that never saw
  them` (and B), and evaluations a few seconds apart.
- Each run ends with `done; best nDCG@5 … (base …)`.
- Cell 4 (~5 min): `finished this session: ['F1-all-kd-final-vkd2-oofA',
  'F1-all-kd-final-vkd2-oofB', 'RR-bge-soft', 'RR-mini-res', 'RR-qwen', 'SET-small-oof']`,
  one `uploaded …` line (~3.5 GB) and `DONE`. A paused fold run is uploaded on its own.
- Cell 6: `all uploads are in the bucket; ending the session`, then the error dialog.
  Reload the page; *View Active Events* should no longer list the session. If cell 6 raises
  instead, stop the session by hand (the power button) after checking cell 4's output.

If a run fails (`FAILED` in its log), the queue goes on with the next run. If you interrupt
cell 3, training goes on in the background: `ks.watch()` waits again, `ks.stop()` ends it.

## On the Mac, after the session

```bash
.venv/bin/python scripts/f1_bucket.py fetch 7-G
bash scripts/rerank_round7_score.sh
```

`fetch` downloads to `~/Downloads/f1_runs-7-G.tar.zst`, imports the runs to `.cache/models/`
and deletes the bucket's copy. The scoring script skips what is already scored, so its new
work is SET@small-oof and RR@mini-res on full dev (~15 min), then RR@bge-soft (~45 min) and
RR@qwen (~1.7 h) on the 1,000-task subset, Qwen's CPU latency, `sweep` (each reranker
blended with the first stage, the weight chosen on held-out halves) and the report
`results/rerank/<date>.md`. Then, in a Claude session: the write-up in reranker-plan.md §9,
and whether the best blend should be exported for the agenda (deployment.md; only when asked).
