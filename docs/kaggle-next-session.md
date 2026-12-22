# Next Kaggle session: round 7, session K (prepared 2026-12-22)

The standing rules (settings, the bucket, persistence, limits, how a session ends itself)
are in [f1-kaggle-run.md](f1-kaggle-run.md); this file holds only what this session runs.
It is replaced for each new session; earlier versions are in git.

## Why

Session J ([reranker-plan.md](reranker-plan.md) §14) found that the glyph's picture matters.
GLY@so-img, so400m with its last 4 vision blocks trained, is the best second stage yet: +0.019
nDCG@5 over the deployed blend without mini-soft. But both `-img` arms trained at 8 lists per
step, against 32 for their text-only partners at the same learning rate, so they took 4× the
optimizer steps. Session K separates the batch from the vision tail
([reranker-plan.md](reranker-plan.md) §15):

- **GLY@so-b8**: GLY@so with no vision tail, at 8 lists per step for 3 epochs: GLY@so-img's
  schedule step for step. so-img − so-b8 is the tail's own effect; so-b8 − GLY@so is the
  batch's.
- **GLY@sb-b8**: the same for base, against GLY@sb-img (2 epochs).
- **GLY@sb-img8**: GLY@sb-img with its last 8 of 12 vision blocks trained (checkpointed), at
  the same batch: does a deeper image side help?

| GPU | queue | estimate | cap |
|---|---|---:|---:|
| 0 | `GLY@so-b8` (12,264 steps) | ~30–60 min | 120 min |
| 0 | `GLY@sb-b8` (8,176 steps) | ~10–15 min | 40 min |
| 1 | `GLY@sb-img8` (8 of 12 vision blocks, 2 epochs, 8 lists per step) | ~2.5–3.5 h | 240 min |

Each run stops at its cap and keeps its best evaluation (4 per epoch). If the cap stops
GLY@sb-img8 short of 2 epochs, it is read against GLY@sb-img at the same step on val. The
watchdog's hard deadline is ~4 h 50 min after cell 3 starts. Expect the session to end by
itself after ~3–4.5 h, so it needs **5 h of quota**. Use whichever account has 5 h left this
week.

GLY@sb-img8 is the one uncertain run. Its checkpointed 8 blocks should take less memory than
GLY@sb-img's 4 plain ones (9.9 GB peak). If it fails anyway, it writes `failed.json` within
minutes. GPU 0's queue still finishes, and the session ends after ~1.5 h.

## Before the session (once)

1. **The bucket** holds the big first stage until 2027-01-08
   (`f1/models/F1-all-large-para-all3k-vkd2.tar.zst`). Nothing to do.
2. **The secret**: in the notebook, menu *Add-ons* → *Secrets*: `GCS_KEY` must be listed with
   its checkbox ticked for this notebook.
3. **Upload the data**: Kaggle → *Datasets* → the account's dataset (account 2:
   task-concept-retrieval-session-h-dataset) → *New Version* → upload
   `data/private/f1/f1_data.tar.gz` (135.4 MB, 2,879 entries, repacked 2026-12-22 at 15:10).
   It is new since session J: train_rerank.py has session K's presets. The rows are unchanged.
4. In the notebook's *Input* pane, keep only the new version attached.

## Session K (~3–4.5 h)

**Inputs:** only the new dataset version.
**Settings:** GPU T4 ×2, Internet on, Persistence **Files only**, secret `GCS_KEY` attached.

Start the session, then *Run All* at once. Nothing else is needed: the session ends by
itself, at cell 4 or, if a cell fails, through the watchdog.

```python
# 1. Setup: check the data, GPUs and the bucket; start the watchdog that ends the session
import os, signal, sys
from pathlib import Path
found = [p for p in Path("/kaggle/input").rglob("train_rerank.py") if '"GLY@sb-img8"' in p.read_text()]
if not found:   # an old data version only: end the session now rather than idle
    print("NO train_rerank.py with session K's presets: attach the 2026-12-22 data version. Ending the session.")
    sys.stdout.flush()
    os.kill(os.getppid(), signal.SIGTERM)
sys.path.insert(0, str(found[0].parent))
import kaggle_session as ks
ks.setup("7-K", vlm_sets={"cand2": 9307, "cand2f": 1424})
```

```python
# 2. The first stage: the rerankers' val candidates
ks.get_model("F1-all-large-para-all3k-vkd2")
```

```python
# 3. Train: one queue per GPU (--max-minutes is each run's own cap)
ks.run({
    0: ["--run GLY@so-b8 --max-minutes 120",
        "--run GLY@sb-b8 --max-minutes 40"],
    1: ["--run GLY@sb-img8 --max-minutes 240"],
})
```

```python
# 4. Stop the queues, save everything, upload it, end the session (GPU hours stop).
# Afterwards the page shows "An unknown error occurred" and "Session Fatal": reload it.
ks.wrap_up()
```

**Check:**

- Cell 1, within a minute:
  - `watchdog: wrap-up 3 min after the queues end (or 30 min after setup with none
    started) or at HH:MM at the latest`;
  - the `data:` line lists `i1`, kaggle_session.py and train_rerank.py;
  - `queries.jsonl b8972e48b1f6; shipped teacher scores match: ['F1-all-large-all3k',
    'F1-all-large-e8']`;
  - `VLM lists: {'train': 999, 'cand': 3000, 'cand2': 9307, 'cand2f': 1424}`;
  - two Tesla T4 lines;
  - `bucket gs://…/f1/7-K/: write, read and delete work`.
- Cell 2 (~1 min): `downloaded 1.74 GB`, then `ready in /tmp/ks/models/…`.
- Cell 3, at once: a new `watchdog: …` line whose time is ~4 h 50 min from now.
- Cell 3, first report (after 5 min):
  - gpu0.log: `GLY@so-b8: kind glyph …; unknown soft`, `glyph vectors …/i1/siglip2-so400m.npz
    (1152-d)`, **no** `glyph tail` line and no shuffle line, then `eval base: nDCG@5 0.421`
    (GLY@so's base). Its step lines say 12,264 steps in all. GLY@sb-b8 later: `siglip2-base.npz
    (768-d)`, base 0.384, 8,176 steps.
  - gpu1.log: `GLY@sb-img8: kind glyph …`, then after a minute or two `glyph tail: last 8 of
    12 vision blocks, 2862 glyphs cached (1.05 GB) in … s; tail vs whole tower: max |Δcos|
    0.00…` (fp16 cache: anything below ~0.01 is fine), then `149.5M trainable parameters` (85.7M of the text tower plus 8 blocks and the pooling head),
    and `eval base: nDCG@5 0.384`.
- GLY@sb-img8's step lines (every 100 steps): ~1–1.5 s/step, 8,176 steps in all. The `≤ … min
  left` figure says whether the 240-min cap will stop it before 2 epochs. If it does, it keeps
  its best evaluation, which is fine. Its `max_mem_gb` (in its train_log.jsonl) is expected
  below sb-img's 9.9.
- Each run ends with `done; best nDCG@5 … (base …)` or, if it fails, `failed (…); wrote
  …/failed.json, best/ kept (…)`. Either way the queue goes on with its next run.
- At the end (cell 4, or the watchdog 3 min after both queues end): `this session's runs:
  {…}` with each run's status, one `uploaded f1_runs.tar.zst …` line (a few GB: so400m's text
  tower at 1.6 GB and two base text towers), `in the bucket: …`, `everything is in the bucket;
  ending the session`, then the error dialog. Reload the page; *View Active Events* should no
  longer list the session. A block of `!!!` lines saying `NOT IN THE BUCKET` means the upload
  failed. The session still ends, and the files are lost with it; report it.

You don't need to watch it. If you interrupt cell 3, training goes on in the background and
the watchdog still ends the session. `ks.keep_alive()` switches the watchdog off, for when
you want to stay in the session; then end it with `ks.wrap_up()`.

## On the Mac, after the session

```bash
.venv/bin/python scripts/f1_bucket.py fetch 7-K
bash scripts/rerank_round7_score.sh cheap
```

`fetch` downloads every archive of the tag to `~/Downloads/f1_runs-7-K*.tar.zst`, imports
the runs to `.cache/models/` (a failed run with its best/ too, marked failed) and deletes the
bucket's copies. The scoring script skips what is already scored. Its new work (~10 min):
the three arms on full dev (~1–3 min each), then `sweep`, `sweep3` and the report
`results/rerank/<date>.md`.

Then, in a Claude session: "Session K is fetched and scored (results/rerank/<date>.md). Write
it up in docs/reranker-plan.md §15: is the `-img` gain the vision tail or the smaller batch
(so-img vs so-b8 and so-b8 vs GLY@so, sb likewise, paired alone and in sweep3, against the
sb vs sb-s1 seed gap), and what 8 trained blocks added over 4 (sb-img8 vs sb-img, at equal
steps on val if its cap stopped it)."
