# Next Kaggle session: round 7, session H2 (prepared 2026-12-20)

The standing rules (settings, the bucket, persistence, limits, how a session ends itself)
are in [f1-kaggle-run.md](f1-kaggle-run.md); this file holds only what this session runs.
It is replaced for each new session; earlier versions are in git.

## Why

Session H ([reranker-plan.md](reranker-plan.md) §10, item 1) asked whether an LLM reranker
adds more to the blend than an encoder. Both Qwen runs were learning faster than any
encoder: val nDCG@5 0.522 / 0.535 at a quarter epoch. Then their fp16 scores blew up and
went non-finite, and both runs stopped at steps ~1,450 and ~1,750. Nothing was saved, and
the session did not end.

Both are fixed (2026-12-20):

- **The session saves and ends itself in any state.** `ks.setup()` starts a watchdog. It
  stops the queues, saves every run directory (finished, failed or partial), uploads them
  with retries and stops the session. That happens 3 minutes after the queues end, or at a
  hard deadline, with nobody awake. A detached deadman process is the last resort if the
  kernel hangs. `ks.end_session()` no longer refuses; it reports loudly what is not in the
  bucket. Tested on the Mac (`tests/test_kaggle_session.py`) and against the real bucket
  (`f1_bucket.py test`).
- **train_rerank.py records every exit.** A diverged, crashed or killed run writes
  `failed.json` and keeps the `best/` of its last improving evaluation. The Mac imports it
  like a finished run.
- **Qwen's numerics.** A batch whose fp16 scores overflow is scored again in fp32, and the
  run moves to fp32 for good if that keeps happening. The BCE weight is 0 (BCE is the only
  term that sees the scores' absolute level, which blew up, and nothing uses that level).
  The learning rate is 1e-4 instead of 2e-4. A run stops as diverged only after more than
  50 non-finite losses among its last 200 steps. The step lines show |s|, the AMP scaler's
  scale, skipped steps and fp32 retries.

The same two arms as session H:

- GPU 0, **RR@qwen**: Qwen3-Reranker-0.6B, LoRA r 16, unknown icons masked.
- GPU 1, **RR@qwen-soft**: the same with the teacher's soft targets for unknown icons.

Quota: account 2 (sessions G and H used ~9 h of its week). The session takes ~5 h: both GPUs
at once, each run capped at 270 min, plus loading and evaluations.

## Before the session (once)

1. **The bucket** holds the big first stage until 2027-01-08
   (`f1/models/F1-all-large-para-all3k-vkd2.tar.zst`). Nothing to do.
2. **The secret**: in account 2's notebook, menu *Add-ons* → *Secrets*: `GCS_KEY` must be
   listed with its checkbox ticked for this notebook.
3. **Upload the data**: Kaggle → *Datasets* → account 2's dataset that session H used
   (task-concept-retrieval-session-h-dataset) → *New Version* → upload
   `data/private/f1/f1_data.tar.gz` (114.9 MB, 2,873 files, repacked 2026-12-20 at 11:20). Only
   kaggle_session.py and train_rerank.py differ from session H's version.
4. In the notebook's *Input* pane, keep only the new version attached. Cell 1 picks the
   copy of the scripts that has `wrap_up()`, so an old version left attached does no harm.

## Session H2 (~5 h)

**Inputs:** only the new dataset version.
**Settings:** GPU T4 ×2, Internet on, Persistence **Files only**, secret `GCS_KEY` attached.

| GPU | queue | estimate | cap |
|---|---|---:|---:|
| 0 | `RR@qwen` | ~4.8 h | 270 min |
| 1 | `RR@qwen-soft` | ~4.8 h | 270 min |

Each run stops at its cap and keeps its best evaluation (4 per epoch, ~8 min each). The
watchdog's hard deadline is 5 h 20 min after cell 3 starts.

Start the session, then *Run All* at once. Nothing else is needed: the session ends by
itself, at cell 4 or, if a cell fails, through the watchdog.

```python
# 1. Setup: check the data, GPUs and the bucket; start the watchdog that ends the session
import os, signal, sys
from pathlib import Path
found = [p for p in Path("/kaggle/input").rglob("kaggle_session.py") if "def wrap_up" in p.read_text()]
if not found:   # an old data version only: end the session now rather than idle
    print("NO kaggle_session.py with wrap_up(): attach the 2026-12-20 data version. Ending the session.")
    sys.stdout.flush()
    os.kill(os.getppid(), signal.SIGTERM)
sys.path.insert(0, str(found[0].parent))
import kaggle_session as ks
ks.setup("7-H2", vlm_sets={"cand2": 9307, "cand2f": 1424})
```

```python
# 2. The first stage: the rerankers' val candidates
ks.get_model("F1-all-large-para-all3k-vkd2")
```

```python
# 3. Train: one queue per GPU (--max-minutes is each run's own cap)
ks.run({
    0: ["--run RR@qwen --max-minutes 270"],
    1: ["--run RR@qwen-soft --max-minutes 270"],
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
  - the `data:` line lists kaggle_session.py and train_rerank.py;
  - `queries.jsonl b8972e48b1f6; shipped teacher scores match: ['F1-all-large-all3k',
    'F1-all-large-e8']`;
  - `VLM lists: {'train': 999, 'cand': 3000, 'cand2': 9307, 'cand2f': 1424}`;
  - two Tesla T4 lines;
  - `bucket gs://…/f1/7-H2/: write, read and delete work`.
- Cell 2 (~1 min): `downloaded 1.74 GB`, then `ready in /tmp/ks/models/…`.
- Cell 3, at once: a new `watchdog: …` line whose time is ~5 h 20 min from now.
- Cell 3, first report (after 5 min), in each log:
  - `RR@qwen: kind qwen …; unknown mask` (gpu1: `RR@qwen-soft … unknown soft`);
  - in one of the two logs, `torchao 0.10.0 breaks peft's LoRA here; uninstalling it`;
  - `… 10.1M trainable parameters`;
  - `val lists from F1-all-large-para-all3k-vkd2's top 20: nDCG@5 0.6204`.
- After ~10 min: `RR@qwen eval base: nDCG@5 0.4451 …` in both logs, as in session H.
- Step lines (every 100 steps, ~8 min) now end like
  `…; nan 0, skipped 0, fp32 0, scale 65536.0 (4.7 s/step, ≤ … min left)`, with
  `|s| <mean> max <max>` before them. `bce` is shown but no longer trained on (weight 0).
  Signs of trouble: |s| max growing into the hundreds, many `fp32` retries, or
  `training in fp32 from now on` (the run then goes on, slower).
- Each evaluation prints `eval step …: nDCG@5 …`. Session H's step 1044 gave 0.522 / 0.535,
  but at twice this learning rate, so a slower start is no alarm.
- Each run ends with `done; best nDCG@5 … (base 0.4451)` or, if it fails, `failed (…);
  wrote …/failed.json, best/ kept (…)`. Either way the other GPU goes on.
- At the end (cell 4, or the watchdog 3 min after both queues end): `this session's runs:
  {…}` with each run's status, one `uploaded f1_runs.tar.zst …` line (LoRA adapters: small),
  `in the bucket: …`, `everything is in the bucket; ending the session`, then the error
  dialog. Reload the page; *View Active Events* should no longer list the session. A block
  of `!!!` lines saying `NOT IN THE BUCKET` means the upload failed. The session still
  ends, and the files are lost with it; report it.

You don't need to watch it. If you interrupt cell 3, training goes on in the background and
the watchdog still ends the session. `ks.keep_alive()` switches the watchdog off, for when
you want to stay in the session; then end it with `ks.wrap_up()`.

## On the Mac, after the session

```bash
.venv/bin/python scripts/f1_bucket.py fetch 7-H2
bash scripts/rerank_round7_score.sh
```

`fetch` downloads every archive of the tag to `~/Downloads/f1_runs-7-H2*.tar.zst`, imports
the runs to `.cache/models/` (a failed run with its best/ too, marked failed) and deletes the
bucket's copies. The scoring script skips what is already scored. Its new work:

- RR@qwen and RR@qwen-soft on the 1,000-task subset (~1.7 h each on MPS);
- Qwen's CPU latency;
- `sweep` (each reranker blended with the first stage, the weight chosen on held-out halves);
- the report `results/rerank/<date>.md`.

Then, in a Claude session: "Session H2 is fetched and scored (results/rerank/<date>.md). Write
it up in docs/reranker-plan.md (a §11 after §10) and say whether Qwen should replace mini-soft
in the export (docs/export-blend-handoff.md)."
