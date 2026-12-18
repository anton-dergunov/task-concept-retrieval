# Next Kaggle session: round 7, session F (prepared 2026-12-18)

The standing rules (settings, the bucket, persistence, limits) are in
[f1-kaggle-run.md](f1-kaggle-run.md); this file holds only what this session runs.
It is replaced for each new session; earlier versions are in git.

## Why

Round 7 trains a second stage that reorders the big model's top 20
([reranker-plan.md](reranker-plan.md) "Round 7"). On silver dev (gold + g1–g6) the deployed
big model reaches nDCG@5 0.661 / hit@1 0.782, a good icon is in its top 20 for 98.8% of
tasks, and the VLM over the same kind of list reaches 0.808 / 0.939. Two families learn from
the 16.7k VLM lists and the judge's grades: cross-encoders that read the task and each icon
document together (mMiniLM, bge-reranker-v2-m3, Qwen3-Reranker-0.6B with LoRA), and a tiny
set-wise transformer over the first stage's frozen vectors, in which the 20 candidates
attend to each other. Questions: how much of the VLM's gain does each recover; does reading
the pair beat letting candidates compete; do the data and target ablations matter.

Quota: account 2, 30 h this week; this session takes ~6.5 h (both GPUs).

## Before the session (once)

1. **The bucket** is checked (2026-12-18 on the Mac: `gcp_check.py` all checks passed,
   project acervo-514323). The two first-stage checkpoints are uploaded
   (`f1_bucket.py put-model`: `f1/models/F1-all-large-para-all3k-vkd2.tar.zst` 1.74 GB and
   `F1-all-kd-final-vkd2.tar.zst` 0.31 GB; the Kaggle key read one back through
   `ks.get_model`). The bucket deletes them after 21 days (2027-01-08). Nothing to do.
2. **The secret**: in account 2's notebook, menu *Add-ons* → *Secrets*: `GCS_KEY` must be
   listed with its checkbox ticked for this notebook. If it is missing, add it as in
   [f1-kaggle-run.md](f1-kaggle-run.md) §5 steps 3–5.
3. **Upload the data**: Kaggle → *Datasets* → account 2's F1 dataset → *New Version* →
   upload `data/private/f1/f1_data.tar.gz` (114.9 MB, built 2026-12-18 at 15:49). Same rows,
   VLM lists, teacher scores and swap headings as session E's version (vlm.jsonl checked
   byte for byte, queries.jsonl sha1 b8972e48b1f6); new are `train_rerank.py` and
   kaggle_session.py with `ks.get_model` and RR@ / SET@ / PW@ presets in `ks.run`.
4. In the notebook's *Input* pane, remove the older dataset version (and any notebook
   output), so only the new version is attached. Delete what session E left in
   /kaggle/working if persistence brought it back (cell 1 says so).

## Session F (~6.5 h)

**Inputs:** only the new dataset version.
**Settings:** GPU T4 ×2, Internet on (the base models download from Hugging Face),
Persistence **Files only**, secret `GCS_KEY` attached.

| GPU | queue, in order | estimate | cap |
|---|---|---:|---:|
| 0 | `RR@bge` (bge-reranker-v2-m3, 568M, full fine-tune, frozen embeddings) | ~3.1 h | 240 min |
| 0 | `RR@mini` (mMiniLM cross-encoder, 118M, VLM + judge lists) | ~1.2 h | 120 min |
| 0 | `RR@mini-soft` (same, unknown icons get the teacher's soft targets) | ~1.2 h | 120 min |
| 1 | encode the rows with both first stages, then `SET@large`, `SET@large-nofs`, `PW@large`, `SET@small` | ~45 min | — |
| 1 | `RR@qwen` (Qwen3-Reranker-0.6B, LoRA r 16) | ~4.4 h | 270 min |
| 1 | `RR@mini-vlm` (mMiniLM on the VLM lists only) | ~1 h | 120 min |

The estimates come from the T4 throughput of the e5 runs (bge ≈ e5-large, mMiniLM ≈
e5-small); each arm stops at its cap and keeps its best evaluation, so a slow arm costs
time, not the session. Worst case ~8 h.

Start the session, then at once *Run All* (or run cells 1–6 in order): cell 6 ends the
session by itself once everything is in the bucket.

```python
# 1. Setup: check the data, GPUs and the bucket
import sys
from pathlib import Path
sys.path.insert(0, str(next(Path("/kaggle/input").rglob("kaggle_session.py")).parent))
import kaggle_session as ks
ks.setup("7-F", vlm_sets={"cand2": 9307, "cand2f": 1424})
```

```python
# 2. The first stages: the rerankers' candidates and the set models' vectors
ks.get_model("F1-all-large-para-all3k-vkd2")
ks.get_model("F1-all-kd-final-vkd2")
```

```python
# 3. Train: one queue per GPU (--max-minutes is each run's own cap)
ks.run({
    0: ["--run RR@bge --max-minutes 240",
        "--run RR@mini --max-minutes 120",
        "--run RR@mini-soft --max-minutes 120"],
    1: ["--run SET@large,SET@large-nofs,PW@large,SET@small",
        "--run RR@qwen --max-minutes 270",
        "--run RR@mini-vlm --max-minutes 120"],
})
```

```python
# 4. Package the finished runs (and the first-stage vectors) and upload them to the bucket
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

- Cell 1, within a minute: the `data:` line lists `train_rerank.py`;
  `shipped teacher scores match: ['F1-all-large-all3k', 'F1-all-large-e8']`;
  `VLM lists: {'train': 999, 'cand': 3000, 'cand2': 9307, 'cand2f': 1424}`; two Tesla T4
  lines; `bucket gs://…/f1/7-F/: write, read and delete work`. `NO BUCKET` means the secret
  is not attached: fix that and run cell 1 again, since cell 2 needs the bucket.
- Cell 2 (~1–2 min): `downloaded 1.74 GB` and `downloaded 0.31 GB`, each followed by
  `ready in /tmp/ks/models/…` with config.json, icon_matrix.npz and model.safetensors.
- Cell 3's first report (after 5 min):
  - gpu0.log: `RR@bge: kind ce, device cuda; 16707 VLM rows, 85739 judge rows (4000 per
    epoch), 600 val; unknown mask`, then `val lists from F1-all-large-para-all3k-vkd2's top
    20: nDCG@5 0.6…`, then `RR@bge eval base: …` (the zero-shot score) and training steps
    with their `s/step`. ~2–3 s/step is on plan (5,176 steps).
  - gpu1.log: `F1-all-large-para-all3k-vkd2: encoded 10… rows`, then the SET runs: each
    starts at `eval base` = the first stage's own order and evaluates once per epoch (a few
    seconds each).
- Every 10 min cell 3 prints each log's last two lines. Each run ends with
  `done; best nDCG@5 … (base …)`. A line `fp16 gives non-finite scores; … fp32` (likely
  only for Qwen) means that run goes on in fp32, slower; its cap still holds.
- Cell 4 (~5 min): `finished this session: ['PW-large', 'RR-bge', 'RR-mini', 'RR-mini-soft',
  'RR-mini-vlm', 'RR-qwen', 'SET-large', 'SET-large-nofs', 'SET-small']`, one `uploaded …`
  line (the archive, ~3–4 GB: three mMiniLM and one bge checkpoint, the first-stage
  vectors) and `DONE`.
- Cell 6: `in the bucket: f1/7-F/f1_runs.tar.zst (…)`, then `all uploads are in the bucket;
  ending the session`, then the error dialog. Reload the page; *View Active Events* should
  no longer list the session. If cell 6 raises instead, the session keeps running: stop it
  by hand (the power button) after checking cell 4's output.

If a run fails (`FAILED` in its log), the queue goes on with the next run. If you interrupt
cell 3, training goes on in the background: `ks.watch()` waits again, `ks.stop()` ends it.

## On the Mac, after the session

```bash
.venv/bin/python scripts/f1_bucket.py fetch 7-F
bash scripts/rerank_round7_score.sh
```

`fetch` downloads to `~/Downloads/f1_runs-7-F.tar.zst`, imports the runs to `.cache/models/`
(RR-…, SET-…, PW-…) and the vectors to `data/private/f1/vectors/`, and deletes the bucket's
copy. The scoring script runs ~3.5 h, mostly on the MPS GPU, one model at a time, and
resumes where it stopped if rerun (`… cheap` runs only the fast models, ~1 h). It writes
stored silver rankings next to the first stage's and `results/rerank/<date>.md`. Then, in a
Claude session: the write-up in reranker-plan.md "Round 7", and whether the winner gets a
full-dev score or a grading of its unjudged picks (paid, ask first).
