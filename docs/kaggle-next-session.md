# Next Kaggle session: round 7, session H (prepared 2026-12-19)

The standing rules (settings, the bucket, persistence, limits) are in
[f1-kaggle-run.md](f1-kaggle-run.md); this file holds only what this session runs.
It is replaced for each new session; earlier versions are in git.

## Do first in the next session: make the end of a session reliable (author, 2026-12-20)

Session H's two RR@qwen runs diverged at step ~1,400–1,700 and stopped themselves, at about
midnight. `ks.finish()` returned early ("nothing new and nothing paused": no `done.json`, no
`last/state.pt`), so `ks.end_session()` refused to end the session, and the best checkpoints
(step 1044) were never uploaded. Had the author gone to sleep, the idle GPUs would have run
for hours and used up the weekly quota. The author's rule: **an idle session costs more than
a lost run**; a new session is always cheap to start.

To implement in `scripts/kaggle_session.py` (and test on the Mac with `KS_*` paths):

1. **Save whatever exists, in any state.** `finish()` packages and uploads every run
   directory that holds anything: `best/`, `last/`, `train_log.jsonl`, a failed run's
   partial files, `gpu*.log`. It never returns early because no run finished. A run that
   crashed, hit the NaN limit or was killed is still saved, marked as failed.
2. **End the session whatever the outcome.** `end_session()` tries the upload (with a few
   retries, each step in its own try/except), logs what is and is not in the bucket, and
   then stops the Jupyter server anyway. No assertion may keep a session alive. If the
   upload failed, the log says so loudly before the stop, and `/kaggle/working` is the
   only copy.
3. **Do not depend on the author being awake.** `ks.run()` starts a watchdog thread that
   (a) calls the wrap-up (stop → save → upload → end) a few minutes after every queue has
   exited, and (b) calls it at a hard deadline (start + `--max-minutes` + a margin), even
   if the queues are still running. `ks.watch()` stays for looking at the log. A cell that
   needs the author's click must not be the only way to stop the GPUs.
4. **One call.** `ks.wrap_up()` does all of it (cell 4–6 become one); `ks.end_session()`
   remains as an alias that now also saves first.
5. Fix the root cause of the divergence too: RR@qwen's BCE term went from 0.6 to 3–7 and
   then non-finite. Rerun with `--bce-weight 0` (or fp32 scores); see
   [reranker-plan.md](reranker-plan.md) §9.

## Why

Sessions F and G ([reranker-plan.md](reranker-plan.md) §8–9): every fine-tuned cross-encoder
loses to the big model alone, and every one wins when blended with it (+0.015 to +0.025
nDCG@5). RR@qwen, the LLM reranker, has failed twice: first torchao, then in session G a dtype
mismatch at its first training step. Autocast ran the yes − no projection in fp16, and the
fp16 scores did not fit the fp32 score table. Both are fixed and tested on CPU (a test under
bf16 autocast reproduces the old dtype). Its untrained base is the best of the three
(val 0.445 against mMiniLM 0.368 and bge 0.399). Session H asks the open question: does an
LLM reranker add more to the blend than an encoder?

- GPU 0, **RR@qwen**: Qwen3-Reranker-0.6B, LoRA r 16, unknown icons masked (as planned in F).
- GPU 1, **RR@qwen-soft**: the same with the teacher's soft targets for unknown icons, which
  helped bge and mMiniLM alone.

Quota: account 2. The session takes ~4.7 h (both GPUs at once, each run capped at 270 min).

## Before the session (once)

1. **The bucket** holds the big first stage until 2027-01-08
   (`f1/models/F1-all-large-para-all3k-vkd2.tar.zst`). Nothing to do.
2. **The secret**: in account 2's notebook, menu *Add-ons* → *Secrets*: `GCS_KEY` must be
   listed with its checkbox ticked for this notebook.
3. **Upload the data**: Kaggle → *Datasets* → account 2's dataset that session G used
   (task-concept-retrieval-session-g-dataset) → *New Version* → upload
   `data/private/f1/f1_data.tar.gz` (114.9 MB, repacked 2026-12-19 at 20:43). Of its 2,873
   files only train_rerank.py differs from session G's version (checked file by file): the
   dtype fix, the RR@qwen-soft preset, and a lock so the two runs do not run pip at once.
4. In the notebook's *Input* pane, keep only the new version attached. Cell 1 warns if
   another copy of the scripts is attached. If persistence brought back session G's
   /kaggle/working, that is fine: its finished runs are skipped and not uploaded again.

## Session H (~4.7 h)

**Inputs:** only the new dataset version.
**Settings:** GPU T4 ×2, Internet on, Persistence **Files only**, secret `GCS_KEY` attached.

| GPU | queue | estimate | cap |
|---|---|---:|---:|
| 0 | `RR@qwen` | ~4.4 h | 270 min |
| 1 | `RR@qwen-soft` | ~4.4 h | 270 min |

Each run stops at its cap and keeps its best evaluation (4 per epoch, ~8 min each).

Start the session, then *Run All* at once (or run cells 1–6 in order): cell 6 ends the session
by itself once everything is in the bucket.

```python
# 1. Setup: check the data, GPUs and the bucket
import sys
from pathlib import Path
sys.path.insert(0, str(next(Path("/kaggle/input").rglob("kaggle_session.py")).parent))
import kaggle_session as ks
ks.setup("7-H", vlm_sets={"cand2": 9307, "cand2f": 1424})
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
# 4. Package the finished runs and upload them to the bucket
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

- Cell 1, within a minute:
  - the `data:` line lists train_rerank.py;
  - `queries.jsonl b8972e48b1f6; shipped teacher scores match: ['F1-all-large-all3k',
    'F1-all-large-e8']`;
  - `VLM lists: {'train': 999, 'cand': 3000, 'cand2': 9307, 'cand2f': 1424}`;
  - two Tesla T4 lines;
  - `bucket gs://…/f1/7-H/: write, read and delete work`.
- Cell 2 (~1 min): `downloaded 1.74 GB`, then `ready in /tmp/ks/models/…`.
- Cell 3, first report (after 5 min), in each log:
  - `RR@qwen: kind qwen …; unknown mask` (gpu1: `RR@qwen-soft … unknown soft`);
  - in one of the two logs, `torchao 0.10.0 breaks peft's LoRA here; uninstalling it`;
  - `… 10.1M trainable parameters`;
  - `val lists from F1-all-large-para-all3k-vkd2's top 20: nDCG@5 0.6204`.
- After ~10 min: `RR@qwen eval base: nDCG@5 0.4449 …` in both logs, then training steps
  (`step 100/…`) at the next report. **A `FAILED` line here** means the fix did not hold: stop
  with `ks.stop()`, then run cells 4 and 6 (so the logs reach the bucket), and report it.
- Each evaluation prints `eval step …: nDCG@5 …`. Each run ends with `done; best nDCG@5 …
  (base 0.4449)`.
- Cell 4 (~2 min): `finished this session: ['RR-qwen', 'RR-qwen-soft']`, one `uploaded …`
  line (LoRA adapters: small) and `DONE`.
- Cell 6: `all uploads are in the bucket; ending the session`, then the error dialog.
  Reload the page; *View Active Events* should no longer list the session. If cell 6 raises
  instead, stop the session by hand (the power button) after checking cell 4's output.

If a run fails (`FAILED` in its log), the other GPU's run goes on. If you interrupt cell 3,
training goes on in the background: `ks.watch()` waits again, `ks.stop()` ends it.

## On the Mac, after the session

```bash
.venv/bin/python scripts/f1_bucket.py fetch 7-H
bash scripts/rerank_round7_score.sh
```

`fetch` downloads to `~/Downloads/f1_runs-7-H.tar.zst`, imports the runs to `.cache/models/`
and deletes the bucket's copy. The scoring script skips what is already scored. Its new work:

- RR@qwen and RR@qwen-soft on the 1,000-task subset (~1.7 h each on MPS);
- Qwen's CPU latency;
- `sweep` (each reranker blended with the first stage, the weight chosen on held-out halves);
- the report `results/rerank/<date>.md`.

Then, in a Claude session: "Session H is fetched and scored (results/rerank/<date>.md). Write
it up in docs/reranker-plan.md (a §11 after §10) and say whether Qwen should replace mini-soft
in the export (docs/export-blend-handoff.md)."
