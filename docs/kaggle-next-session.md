# Next Kaggle session: round 7, session J (prepared 2026-12-22)

The standing rules (settings, the bucket, persistence, limits, how a session ends itself)
are in [f1-kaggle-run.md](f1-kaggle-run.md); this file holds only what this session runs.
It is replaced for each new session; earlier versions are in git.

## Why

Session I ([reranker-plan.md](reranker-plan.md) §12) found that the glyph helps through its
own tower. GLY, SigLIP 2's text tower fine-tuned against frozen glyph vectors, adds +0.017
nDCG@5 to the deployed blend (GLY@so). In the same session, mini-soft's picture tokens did no
better than their shuffled control, so for them an icon's identity served as well as its
picture. The same doubt applies to GLY. A text tower could learn to point at 2,862 fixed
vectors as class labels without using what they show. Session J settles that before the glyph
tower goes into the agenda, and pushes the tower further ([reranker-plan.md](reranker-plan.md) §14):

- **GLY@sb-shuf, GLY@so-shuf**: GLY@sb and GLY@so with each icon given another icon's glyph
  vector (the fixed derangement the picture-token control used; same seed, same training
  order). If they add as much as the unshuffled runs, the gain is icon identity.
- **GLY@sb-s1**: GLY@sb again with seed 1. It shows how far two runs of one recipe land
  apart, the yardstick for any gap above.
- **GLY@so-img**: so400m with its last 4 vision blocks trained too, for 3 epochs (sb-img was
  still rising at 2). Its blocks are checkpointed, since without that they would not fit a T4
  next to so400m's text tower.

| GPU | queue | estimate | cap |
|---|---|---:|---:|
| 0 | `GLY@sb-shuf` | ~15 min | 30 min |
| 0 | `GLY@sb-s1` | ~15 min | 30 min |
| 0 | `GLY@so-shuf` | ~50 min | 90 min |
| 1 | `GLY@so-img` (last 4 of 27 vision blocks, 3 epochs, 8 lists per step) | ~5–6 h | 360 min |

Each run stops at its cap and keeps its best evaluation (4 per epoch). The watchdog's hard
deadline is ~6 h 50 min after cell 3 starts (GPU 1's cap plus margins). Expect the session to
end by itself after ~6–6.5 h, so it needs **7 h of quota**. Use account 2 if it has 7 h left
this week (sessions G–I ran there), else account 1 with the same steps.

GLY@so-img is the one uncertain run. By estimate it needs ~13 of the T4's 15 GB (GLY@so alone
peaked at 10.4 GB, sb-img at 9.9 GB). If it runs out of memory, it fails within minutes and
writes `failed.json`. GPU 0's queue still finishes, and the session ends after ~1.5 h.

## Before the session (once)

1. **The bucket** holds the big first stage until 2027-01-08
   (`f1/models/F1-all-large-para-all3k-vkd2.tar.zst`). Nothing to do.
2. **The secret**: in the notebook, menu *Add-ons* → *Secrets*: `GCS_KEY` must be listed with
   its checkbox ticked for this notebook.
3. **Upload the data**: Kaggle → *Datasets* → the account's dataset (account 2:
   task-concept-retrieval-session-h-dataset) → *New Version* → upload
   `data/private/f1/f1_data.tar.gz` (135.4 MB, 2,879 entries, repacked 2026-12-22 at 02:28).
   It is new since session I: train_rerank.py has the shuffle control, the new presets and the
   checkpointed vision tail. The rows are unchanged.
4. In the notebook's *Input* pane, keep only the new version attached.

## Session J (~6.5 h)

**Inputs:** only the new dataset version.
**Settings:** GPU T4 ×2, Internet on, Persistence **Files only**, secret `GCS_KEY` attached.

Start the session, then *Run All* at once. Nothing else is needed: the session ends by
itself, at cell 4 or, if a cell fails, through the watchdog.

```python
# 1. Setup: check the data, GPUs and the bucket; start the watchdog that ends the session
import os, signal, sys
from pathlib import Path
found = [p for p in Path("/kaggle/input").rglob("train_rerank.py") if '"GLY@so-img"' in p.read_text()]
if not found:   # an old data version only: end the session now rather than idle
    print("NO train_rerank.py with session J's presets: attach the 2026-12-22 data version. Ending the session.")
    sys.stdout.flush()
    os.kill(os.getppid(), signal.SIGTERM)
sys.path.insert(0, str(found[0].parent))
import kaggle_session as ks
ks.setup("7-J", vlm_sets={"cand2": 9307, "cand2f": 1424})
```

```python
# 2. The first stage: the rerankers' val candidates
ks.get_model("F1-all-large-para-all3k-vkd2")
```

```python
# 3. Train: one queue per GPU (--max-minutes is each run's own cap)
ks.run({
    0: ["--run GLY@sb-shuf --max-minutes 30",
        "--run GLY@sb-s1 --max-minutes 30",
        "--run GLY@so-shuf --max-minutes 90"],
    1: ["--run GLY@so-img --max-minutes 360"],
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
  - `bucket gs://…/f1/7-J/: write, read and delete work`.
- Cell 2 (~1 min): `downloaded 1.74 GB`, then `ready in /tmp/ks/models/…`.
- Cell 3, at once: a new `watchdog: …` line whose time is ~6 h 50 min from now.
- Cell 3, first report (after 5 min):
  - gpu0.log: `GLY@sb-shuf: kind glyph …; unknown soft`, `glyph vectors …/i1/siglip2-base.npz
    (768-d)`, then **`glyph vectors shuffled: every icon has another icon's glyph (the
    control)`**, `85.7M trainable parameters`, and `eval base: nDCG@5 ~0.2`. That is far below
    GLY@sb's 0.384, because zero-shot SigLIP now reads the wrong pictures. The Mac smoke run
    gave 0.19.
  - gpu1.log: `GLY@so-img: kind glyph …`, then after a few minutes `glyph tail: last 4 of 27
    vision blocks, 2862 glyphs cached (1.57 GB) in … s; tail vs whole tower: max |Δcos| 0.00…`
    (fp16 cache: anything below ~0.01 is fine), then `~489M trainable parameters` (GLY@so's
    412.9M plus 4 blocks and the pooling head), `eval base: nDCG@5 ~0.42` (GLY@so's base).
- GLY@sb-s1 logs no shuffle line and the same base as GLY@sb (0.384). GLY@so-shuf logs
  `siglip2-so400m.npz (1152-d)` and the shuffle line.
- GLY@so-img's step lines (every 100 steps): ~1.3–2 s/step, 12,240 steps in all. The
  `≤ … min left` figure says whether the 360-min cap will stop it before 3 epochs. If it does,
  it keeps its best evaluation, which is fine. Its `max_mem_gb` (in its train_log.jsonl) is
  expected at ~12–14.
- Each run ends with `done; best nDCG@5 … (base …)` or, if it fails, `failed (…); wrote
  …/failed.json, best/ kept (…)`. Either way the queue goes on with its next run.
- At the end (cell 4, or the watchdog 3 min after both queues end): `this session's runs:
  {…}` with each run's status, one `uploaded f1_runs.tar.zst …` line (~5 GB: two so400m text
  towers at 1.6 GB each), `in the bucket: …`, `everything is in the bucket; ending the
  session`, then the error dialog. Reload the page; *View Active Events* should no longer list
  the session. A block of `!!!` lines saying `NOT IN THE BUCKET` means the upload failed. The
  session still ends, and the files are lost with it; report it.

You don't need to watch it. If you interrupt cell 3, training goes on in the background and
the watchdog still ends the session. `ks.keep_alive()` switches the watchdog off, for when
you want to stay in the session; then end it with `ks.wrap_up()`.

## On the Mac, after the session

```bash
.venv/bin/python scripts/f1_bucket.py fetch 7-J
bash scripts/rerank_round7_score.sh cheap
```

`fetch` downloads every archive of the tag to `~/Downloads/f1_runs-7-J*.tar.zst`, imports
the runs to `.cache/models/` (a failed run with its best/ too, marked failed) and deletes the
bucket's copies. The scoring script skips what is already scored. Its new work (~15 min):
the four arms on full dev (~1–3 min each), then `sweep` (each blended with the first stage),
`sweep3` (each added to the deployed blend, first stage + RR@mini-soft) and the report
`results/rerank/<date>.md`.

Then, in a Claude session: "Session J is fetched and scored (results/rerank/<date>.md). Write
it up in docs/reranker-plan.md §14: is GLY's gain the picture or the icon's identity (the
shuffled arms against GLY@sb / GLY@so in sweep3, against the sb vs sb-s1 seed gap), and what
training so400m's vision tail added."
