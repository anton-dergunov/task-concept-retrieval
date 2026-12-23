# Next Kaggle session: round 7, session L (prepared 2026-12-23)

> **Done 2026-12-23: run, fetched and scored.** Results: [reranker-plan.md](reranker-plan.md) §16.
> No next session is planned: glyph patches add nothing, so so400m with trained patches is off.
> This file stays until a new session replaces it.

The standing rules (settings, the bucket, persistence, limits, how a session ends itself)
are in [f1-kaggle-run.md](f1-kaggle-run.md); this file holds only what this session runs.
It is replaced for each new session; earlier versions are in git.

## Why

GLY@so-img (SigLIP 2 so400m, text and glyph) is the best second stage, but its recipe is close
to saturated ([reranker-plan.md](reranker-plan.md) §15), and it needs a 2.4 GB text tower.
Session L asks two questions (§16, with the reading rules):

- **GPU 0: is that tower needed?** Cheaper text sides are taught GLY@so-img's glyph vectors:
  SigLIP base (with and without distillation), e5-small, and a small head on the first stage's
  own query vector.
- **GPU 1: is one vector per glyph the bottleneck?** Late interaction, ColPali style: each
  task token against its best glyph patch. The control sees only the patches' mean.

| GPU | queue, in order | estimate | cap |
|---|---|---:|---:|
| 0 | `GLY@sb-tv` | ~12 min | 25 min |
| 0 | `GLY@sb-tkd` (first encodes 111,078 texts with the teacher, ~10 min) | ~30 min | 40 min |
| 0 | `GLY@e5s-tkd` | ~15 min | 40 min |
| 0 | `GLY@head-tkd` | ~10 min | 25 min |
| 0 | `GLY@so-li` | ~60 min | 100 min |
| 1 | `GLY@sb-li` | ~15 min | 25 min |
| 1 | `GLY@sb-li1` | ~15 min | 25 min |
| 1 | `GLY@sb-img-li` | ~95 min | 130 min |
| 1 | `GLY@sb-li4` | ~15 min | 25 min |
| 1 | `GLY@sb-lo` | ~15 min | 25 min |

The estimates come from sessions I to K's step times; the new parts were only timed on the
Mac. Each run stops at its cap and keeps its best evaluation. Expect the session to end by itself
after **~2.5–3.5 h**. The watchdog's hard deadline is ~6 h after cell 3 starts, so use an account
with **6 h of quota** left.

`GLY@so-li` is the memory risk: an estimated 13 of the T4's 15 GB. It runs last on its queue. If
it fails, it writes `failed.json` and nothing else is lost.

## Before the session (once)

1. **Two models into the bucket**, from the Mac, in the repo (~2 GB of upload; the big first
   stage is already there until 2027-01-08):
   ```bash
   .venv/bin/python scripts/f1_bucket.py put-model GLY-so-img
   .venv/bin/python scripts/f1_bucket.py put-model F1-all-kd-final-vkd2
   ```
   Each ends with `-> gs://…/f1/models/….tar.zst`.
2. **The secret**: in the notebook, menu *Add-ons* → *Secrets*: `GCS_KEY` must be listed with
   its checkbox ticked for this notebook.
3. **Upload the data**: Kaggle → *Datasets* → the account's dataset (account 2:
   task-concept-retrieval-session-h-dataset) → *New Version* → upload
   `data/private/f1/f1_data.tar.gz` (147.6 MB, 2,880 entries, repacked 2026-12-23 at 12:09).
   It is new since session K: train_rerank.py and kaggle_session.py changed, and GLY@so-img's
   glyph vectors are in it. The rows are unchanged.
4. In the notebook's *Input* pane, keep only the new version attached.

## Session L (~2.5–3.5 h)

**Inputs:** only the new dataset version.
**Settings:** GPU T4 ×2, Internet on, Persistence **Files only**, secret `GCS_KEY` attached.

Start the session, then *Run All* at once. Nothing else is needed: the session ends by
itself, at cell 4 or, if a cell fails, through the watchdog.

```python
# 1. Setup: check the data, GPUs and the bucket; start the watchdog that ends the session
import os, signal, sys
from pathlib import Path
found = [p for p in Path("/kaggle/input").rglob("train_rerank.py") if '"GLY@sb-tkd"' in p.read_text()]
if not found:   # an old data version only: end the session now rather than idle
    print("NO train_rerank.py with session L's presets: attach the 2026-12-23 data version. Ending the session.")
    sys.stdout.flush()
    os.kill(os.getppid(), signal.SIGTERM)
sys.path.insert(0, str(found[0].parent))
import kaggle_session as ks
ks.setup("7-L", vlm_sets={"cand2": 9307, "cand2f": 1424})
```

```python
# 2. The first stage (val candidates, the head's query vectors), the teacher, e5-small
ks.get_model("F1-all-large-para-all3k-vkd2")
ks.get_model("GLY-so-img")
ks.get_model("F1-all-kd-final-vkd2")
```

```python
# 3. Train: one queue per GPU (--max-minutes is each run's own cap)
ks.run({
    0: ["--run GLY@sb-tv --max-minutes 25",
        "--run GLY@sb-tkd --max-minutes 40",
        "--run GLY@e5s-tkd --max-minutes 40",
        "--run GLY@head-tkd --max-minutes 25",
        "--run GLY@so-li --max-minutes 100"],
    1: ["--run GLY@sb-li --max-minutes 25",
        "--run GLY@sb-li1 --max-minutes 25",
        "--run GLY@sb-img-li --max-minutes 130",
        "--run GLY@sb-li4 --max-minutes 25",
        "--run GLY@sb-lo --max-minutes 25"],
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
  - `bucket gs://…/f1/7-L/: write, read and delete work`.
- Cell 2 (~2 min): `ready in /tmp/ks/models/…` three times. `no gs://…` means step 1 of "Before
  the session" was skipped for that model; the session then ends by itself after 30 min.
- Cell 3, at once: a new `watchdog: …` line whose time is ~6 h from now.
- Cell 3, first report (after 5 min):
  - gpu0.log, `GLY@sb-tv`: `glyph vectors …/i1/gly-so-img.npz (1152-d)`, `text side 768-d ->
    1152-d, started at the orthogonal map … (mean cosine 0.951)`, then `eval base: nDCG@5`
    above GLY@sb's 0.384 (on the Mac's 30 smoke rows the map alone gave 0.458 against 0.380;
    far below 0.38 would mean a broken map). 5,110 steps.
  - gpu1.log, `GLY@sb-li`: `glyph patches: (2862, 256, 768) cached (1.05 GB)`, then `eval base`
    a little below 0.384 (its MaxSim term starts random). 5,110 steps.
- Later:
  - `GLY@sb-tkd`: `GLY-so-img: 111078 texts encoded in … s`, `distilled from GLY-so-img over
    2862 glyphs, weight 1.0, temperature 0.25; 111078 texts, 40000 of them unlabelled`, and step
    lines ending in `kd …`, which should start at about 3–5 and fall. The e5s and head runs
    find the teacher's vectors ready (`text vectors from /tmp/ks/models/_vectors/…`).
  - `GLY@e5s-tkd`, `GLY@head-tkd`: `started at a ridge fit … (mean cosine 0.98…)`; the `|s|` in
    their step lines is ~75, not ~7: normal, a shift all icons share.
  - `GLY@sb-li1`: `glyph patches: (2862, 1, 768)`; `GLY@sb-li4`: `(2862, 16, 768)`;
    `GLY@so-li`: `(2862, 256, 1152)`, 1.57 GB.
  - `GLY@sb-lo` starts far below the others (its projections are random): normal.
  - `GLY@sb-img-li`: `glyph tail: last 4 of 12 vision blocks …`, 8,176 steps, ~0.6–0.8 s each.
- Each run ends with `done; best nDCG@5 … (base …)` or, if it fails, `failed (…); wrote
  …/failed.json, best/ kept (…)`. Either way the queue goes on with its next run.
- At the end (cell 4, or the watchdog 3 min after both queues end): `this session's runs:
  {…}` with each run's status, one `uploaded f1_runs.tar.zst …` line (~5 GB), `in the bucket:
  …`, `everything is in the bucket; ending the session`, then the error dialog. Reload the page;
  *View Active Events* should no longer list the session. A block of `!!!` lines saying `NOT IN
  THE BUCKET` means the upload failed. The session still ends, and the files are lost with it;
  report it.

You don't need to watch it. If you interrupt cell 3, training goes on in the background and
the watchdog still ends the session. `ks.keep_alive()` switches the watchdog off, for when
you want to stay in the session; then end it with `ks.wrap_up()`.

## On the Mac, after the session

```bash
.venv/bin/python scripts/f1_bucket.py fetch 7-L
bash scripts/rerank_round7_score.sh cheap
```

`fetch` downloads every archive of the tag to `~/Downloads/f1_runs-7-L*.tar.zst`, imports
the runs to `.cache/models/` (a failed run with its best/ too, marked failed) and deletes the
bucket's copies. The scoring script skips what is already scored. Its new work: the ten arms
on full dev (~1–3 min each), then `sweep`, `sweep3` and the report `results/rerank/<date>.md`.

The four new latencies (CPU, one at a time):

```bash
for m in GLY@sb-tkd GLY@e5s-tkd GLY@head-tkd GLY@sb-li; do nice -n 15 .venv/bin/python scripts/rerank_eval.py latency --model $m --n 10; done
```

Then, in a Claude session: "Session L is fetched and scored (results/rerank/<date>.md). Write
it up in docs/reranker-plan.md §16 by its reading rules: do glyph patches matter (sb-li vs
sb-li1 and vs GLY@sb, sb-img-li vs sb-img, so-li vs GLY@so, li4 and lo beside them), and is a
cheaper text side enough (sb-tv, sb-tkd, e5s-tkd and head-tkd against GLY@so-img, two-way)? Then
choose the glyph tower for the format-3 bundle, and draw the patch heatmaps for the blog post."
