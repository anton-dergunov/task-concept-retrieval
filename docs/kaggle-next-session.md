# Next Kaggle session: round 6c, session E (prepared 2026-12-05)

The standing rules (settings, the bucket, persistence, limits) are in
[f1-kaggle-run.md](f1-kaggle-run.md); this file holds only what this session runs.
It is replaced for each new session; earlier versions are in git.

## Why

With the parent heading, Realistic's tasks under topic-like headings ("Long-Term Goals",
"Expense Tracking") collapse onto an icon of the heading itself; the small model's parent
view is 0.022 below its title view there. Content-free headings (`-bk`, sessions D1/D2) did
not fix it. Query-time fusion of the two views does (f1-dual-encoder.md "Query-time fusion",
2026-12-05: +0.052 on Realistic over the parent view, Personal unchanged). This session asks
whether training can do the same: `--swap-p 0.2` puts another training row's real heading
(same language; none equal to an eval heading, `swap_parents.json`) before 20% of the
title-form rows, labels and teacher targets unchanged, so the model learns that a heading
may be off-topic. 98% of such draws are misleading already. Questions: does the parent view
of the `-sw` arms reach their title view on Realistic, and does fusion still add on top?

Quota: account 2, 30 h unused this week; this session takes ~4 h.

## Before the session (once)

1. **The bucket** is checked (2026-12-05 on the Mac: `gcp_check.py` all checks passed,
   project acervo-514323; `f1_bucket.py test` self-test passed). Nothing to do.
2. **The secret**: in account 2's notebook, menu *Add-ons* → *Secrets*: `GCS_KEY` must be
   listed with its checkbox ticked for this notebook (it was added for sessions D1/D2). If
   it is missing, add it as in [f1-kaggle-run.md](f1-kaggle-run.md) §5 steps 3–5.
3. **Upload the data**: Kaggle → *Datasets* → account 2's F1 dataset → *New Version* →
   upload `data/private/f1/f1_data.tar.gz` (114.9 MB, built 2026-12-05 at 00:57). Same
   rows, VLM lists and teacher scores as round 6c's version (checked byte for byte); new are
   `swap_parents.json`, train_f1.py's `-sw` presets (`--swap-p`; runs without it are
   unchanged) and kaggle_session.py with `ks.end_session()`. Sessions D1/D2's tarball is
   kept as `f1_data.6cD.tar.gz`.
4. In the notebook's *Input* pane, remove the older dataset version (and any notebook
   output), so only the new version is attached.

## Session E (~4 h)

**Inputs:** only the new dataset version.
**Settings:** GPU T4 ×2, Internet on, Persistence **Files only**, secret `GCS_KEY` attached.

| GPU | queue | estimate (the `-bk` arms' times) |
|---|---|---|
| 0 | `F1@all-kd-final-vkd2-sw` (e5-small, 10 epochs, distillation + VLM lists) | ~3.8 h |
| 1 | `F1@all-lr-para-all3k-vkd2-sw` (e5-small, 10 epochs, VLM lists) | ~2.9 h |

Start the session, then at once *Run All* (or run cells 1–5 in order): cell 5 ends the
session by itself once everything is in the bucket.

```python
# 1. Setup: check the data, GPUs and the bucket
import sys
from pathlib import Path
sys.path.insert(0, str(next(Path("/kaggle/input").rglob("kaggle_session.py")).parent))
import kaggle_session as ks
ks.setup("6c-E", vlm_sets={"cand2": 9307, "cand2f": 1424})
```

```python
# 2. Train: one -sw arm per GPU (e5-small; --max-minutes only as a safety net)
ks.run({
    0: ["--run F1@all-kd-final-vkd2-sw --max-minutes 600"],
    1: ["--run F1@all-lr-para-all3k-vkd2-sw --max-minutes 600"],
})
```

```python
# 3. Package the finished runs and upload them to the bucket
ks.finish()
```

```python
# 4. Show what is in the bucket (optional; cell 5 checks it again)
print(ks.S["uploaded"])
```

```python
# 5. Check every upload is in the bucket, then end the session (GPU hours stop).
# Afterwards the page shows "An unknown error occurred" and "Session Fatal": reload it.
ks.end_session()
```

**Check:**

- Cell 1, within a minute: the `data:` line lists `swap_parents.json` among the files;
  `shipped teacher scores match: ['F1-all-large-all3k', 'F1-all-large-e8']`;
  `VLM lists: {... 'cand2': 9307, 'cand2f': 1424}`; two Tesla T4 lines; and
  `bucket gs://…/f1/6c-E/: write, read and delete work`. `NO BUCKET` means the secret is not
  attached: fix that and run cell 1 again before cell 2. Persistence may bring back D1/D2's
  small files (`/kaggle/working already holds …`); that is fine.
- Cell 2's first report (after 5 min): each log has a line
  `swap headings (rows / distinct): en … / …, es …, ru …; mode any; 98% of uniform draws are misleading`,
  then `… 15283 rows with a VLM list`, and training steps. gpu0.log names the teacher
  `F1-all-large-e8`.
- Every 10 min cell 2 prints the last two lines of each log. GPU 1 ends after ~2.9 h, GPU 0
  after ~3.8 h, each with `done; best nDCG@5 …`.
- Cell 3 (~2 min): `finished this session: ['F1-all-kd-final-vkd2-sw',
  'F1-all-lr-para-all3k-vkd2-sw']`, one `uploaded …` line (the archive, ~0.5 GB) and `DONE`.
- Cell 5: `in the bucket: f1/6c-E/f1_runs.tar.zst (…)`, then `all uploads are in the
  bucket; ending the session`, then the error dialog. Reload the page; *View Active
  Events* should no longer list the session. If cell 5 raises instead, the session keeps
  running: stop it by hand (the power button) after checking cell 3's output.

If you interrupt cell 2, training goes on in the background: `ks.watch()` waits again,
`ks.stop()` ends it.

## On the Mac, after the session

```bash
.venv/bin/python scripts/f1_bucket.py fetch 6c-E
nice -n 15 .venv/bin/python scripts/silver_eval.py --methods F1@all-kd-final-vkd2-sw,F1@all-lr-para-all3k-vkd2-sw,F1@all-kd-final-vkd2,F1@all-lr-para-all3k-vkd2,F1@all-kd-final-vkd2-bk,F1@all-lr-para-all3k-vkd2-bk --versions v2 --parent-fuse p0.7,max
nice -n 15 .venv/bin/python scripts/silver_paired.py F1@all-kd-final-vkd2-sw:F1@all-kd-final-vkd2 F1@all-lr-para-all3k-vkd2-sw:F1@all-lr-para-all3k-vkd2 F1@all-kd-final-vkd2-sw:F1@all-kd-final-vkd2-bk F1@all-lr-para-all3k-vkd2-sw:F1@all-lr-para-all3k-vkd2-bk --views title,parent,pfuse-p0.7,pfuse-max --extra-grades g1,g2,g3,g4,g5,g6
nice -n 15 .venv/bin/python scripts/silver_paired.py F1@all-kd-final-vkd2-sw:F1@all-kd-final-vkd2-sw F1@all-lr-para-all3k-vkd2-sw:F1@all-lr-para-all3k-vkd2-sw --views pfuse-p0.7,pfuse-max --b-view parent --extra-grades g1,g2,g3,g4,g5,g6
nice -n 15 .venv/bin/python scripts/parent_effect.py --methods F1@all-kd-final-vkd2,F1@all-kd-final-vkd2-bk,F1@all-kd-final-vkd2-sw,F1@all-lr-para-all3k-vkd2,F1@all-lr-para-all3k-vkd2-bk,F1@all-lr-para-all3k-vkd2-sw
nice -n 15 .venv/bin/python scripts/parent_effect.py --methods F1@all-kd-final-vkd2,F1@all-kd-final-vkd2-sw,F1@all-lr-para-all3k-vkd2,F1@all-lr-para-all3k-vkd2-sw --view pfuse-p0.7
```

The scoring takes ~10 min (six e5-small checkpoints, each with its fused views). `fetch`
downloads to `~/Downloads/f1_runs-6c-E.tar.zst`, imports it and deletes the bucket's copy.

The questions: (1) on Realistic, is the `-sw` parent view at least its title view
(parent_effect Δ ≥ 0, collapse below 0.41) with Personal and the title view unchanged
against `-vkd2`? (2) Does the fused view of `-sw` beat the fused view of `-vkd2`, i.e. do
training and fusion stack, or does fusion alone do the job?
