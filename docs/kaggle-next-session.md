# Next Kaggle session: round 7, session I (prepared 2026-12-21)

The standing rules (settings, the bucket, persistence, limits, how a session ends itself)
are in [f1-kaggle-run.md](f1-kaggle-run.md); this file holds only what this session runs.
It is replaced for each new session; earlier versions are in git.

## Why

Round 7 tried three very different text rerankers over the big model's top 20 (mMiniLM
118M, bge 568M, Qwen3 0.6B). Blended with the first stage, all three land within +0.015 to
+0.025 nDCG@5 of each other ([reranker-plan.md](reranker-plan.md) §8–11). The VLM, which
looks at the glyph images, reorders the same lists far better (0.81 vs 0.61). Every model
trained so far reads only the icons' descriptions. Session I asks whether the glyph is the
missing signal, from two sides ([reranker-plan.md](reranker-plan.md) §12):

- **GLY**: SigLIP 2's text tower reads the task, its image tower the glyph, and the text
  tower is fine-tuned on the same lists and loss as mini-soft. The glyph vectors are fixed
  (shipped in the tarball), or the last 4 vision blocks train too (`-img`).
- **Picture tokens**: mini-soft's exact recipe, plus the icon's glyph vector turned into 4
  input embeddings at the start of its document (an MLP projector, as in LLaVA). The control
  `-glyshuf` gives each icon another icon's glyph.

Step 0 on the Mac (2026-12-21): zero-shot SigLIP 2 base reorders the top 20 at 0.437 alone
(as good as untrained mMiniLM's 0.415), but adds nothing to the deployed blend (+0.0001
nDCG@5 three-way, held out). Untrained mMiniLM added nothing either and +0.017 after
fine-tuning, so training is the test.

| GPU | queue | estimate | cap |
|---|---|---:|---:|
| 0 | `GLY@sb` (SigLIP 2 base, text tower trained, 5 epochs) | ~20 min | 45 min |
| 0 | `GLY@sb-img` (+ the last 4 vision blocks, 2 epochs, 8 lists per step) | ~1.5–2.5 h | 150 min |
| 0 | `GLY@sb-vlm` (VLM lists only, 8 epochs) | ~15 min | 30 min |
| 1 | `RR@mini-soft-gly` (mini-soft + 4 picture tokens) | ~55 min | 90 min |
| 1 | `RR@mini-soft-glyshuf` (the control: shuffled glyphs) | ~55 min | 90 min |
| 1 | `GLY@so` (SigLIP 2 so400m text tower, 5 epochs) | ~50 min | 90 min |

Each run stops at its cap and keeps its best evaluation (4 per epoch). The watchdog's hard
deadline is 6 h after cell 3 starts (the longer queue's caps plus margins); expect the session
to end by itself after ~3 h.

Quota: account 2 if it has 6 h left this week (sessions G, H and H2 ran there), else
account 1 with the same steps.

## Before the session (once)

1. **The bucket** holds the big first stage until 2027-01-08
   (`f1/models/F1-all-large-para-all3k-vkd2.tar.zst`). Nothing to do.
2. **The secret**: in the notebook, menu *Add-ons* → *Secrets*: `GCS_KEY` must be listed with
   its checkbox ticked for this notebook.
3. **Upload the data**: Kaggle → *Datasets* → the account's dataset (account 2:
   task-concept-retrieval-session-h-dataset) → *New Version* → upload
   `data/private/f1/f1_data.tar.gz` (135.4 MB, 2,879 entries, repacked 2026-12-21 at 19:28).
   New since H2: train_rerank.py and kaggle_session.py, and `i1/` with the glyph vectors
   (SigLIP 2 base and so400m, public icons only).
4. In the notebook's *Input* pane, keep only the new version attached.

## Session I (~3 h)

**Inputs:** only the new dataset version.
**Settings:** GPU T4 ×2, Internet on, Persistence **Files only**, secret `GCS_KEY` attached.

Start the session, then *Run All* at once. Nothing else is needed: the session ends by
itself, at cell 4 or, if a cell fails, through the watchdog.

```python
# 1. Setup: check the data, GPUs and the bucket; start the watchdog that ends the session
import os, signal, sys
from pathlib import Path
found = [p for p in Path("/kaggle/input").rglob("kaggle_session.py") if '"GLY@"' in p.read_text()]
if not found:   # an old data version only: end the session now rather than idle
    print("NO kaggle_session.py that knows GLY@ runs: attach the 2026-12-21 data version. Ending the session.")
    sys.stdout.flush()
    os.kill(os.getppid(), signal.SIGTERM)
sys.path.insert(0, str(found[0].parent))
import kaggle_session as ks
ks.setup("7-I", vlm_sets={"cand2": 9307, "cand2f": 1424})
```

```python
# 2. The first stage: the rerankers' val candidates
ks.get_model("F1-all-large-para-all3k-vkd2")
```

```python
# 3. Train: one queue per GPU (--max-minutes is each run's own cap)
ks.run({
    0: ["--run GLY@sb --max-minutes 45",
        "--run GLY@sb-img --max-minutes 150",
        "--run GLY@sb-vlm --max-minutes 30"],
    1: ["--run RR@mini-soft-gly --max-minutes 90",
        "--run RR@mini-soft-glyshuf --max-minutes 90",
        "--run GLY@so --max-minutes 90"],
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
  - `bucket gs://…/f1/7-I/: write, read and delete work`.
- Cell 2 (~1 min): `downloaded 1.74 GB`, then `ready in /tmp/ks/models/…`.
- Cell 3, at once: a new `watchdog: …` line whose time is ~6 h from now.
- Cell 3, first report (after 5 min):
  - gpu0.log: `GLY@sb: kind glyph …; unknown soft`, `glyph vectors …/i1/siglip2-base.npz
    (768-d)`, `85.7M trainable parameters`, `val lists from F1-all-large-para-all3k-vkd2's
    top 20: nDCG@5 0.63…`, then `GLY@sb eval base: nDCG@5 ~0.4` (zero-shot SigLIP);
  - gpu1.log: `RR@mini-soft-gly: kind ce …; unknown soft`, `picture tokens: 4 per icon from
    768-d glyph vectors`, `22.5M trainable parameters`, `eval base: nDCG@5 ~0.37`.
- GLY step lines are fast (~0.1–0.2 s/step, 1,022 steps per epoch); `|s|` stays near 10
  (cosine × SigLIP's temperature, ~113 at the start).
- `GLY@sb-img` starts with `glyph tail: last 4 of 12 vision blocks, 2862 glyphs cached
  (1.05 GB) in … s; tail vs whole tower: max |Δcos| 0.00…` (the fp16 cache: anything below
  ~0.01 is fine), then `121.1M trainable parameters`. Its steps are slower (~0.5–1 s, 4,088 per epoch); if the cap stops it first, it keeps its best evaluation.
- `RR@mini-soft-glyshuf` logs `picture tokens: … (shuffled: the control)`.
- `GLY@so` logs `glyph vectors …/i1/siglip2-so400m.npz (1152-d)`.
- Each run ends with `done; best nDCG@5 … (base …)` or, if it fails, `failed (…); wrote
  …/failed.json, best/ kept (…)`. Either way the queue goes on with its next run.
- At the end (cell 4, or the watchdog 3 min after both queues end): `this session's runs:
  {…}` with each run's status, one `uploaded f1_runs.tar.zst …` line (~4 GB: GLY@so's text
  tower is 1.6 GB), `in the bucket: …`, `everything is in the bucket; ending the session`,
  then the error dialog. Reload the page; *View Active Events* should no longer list the
  session. A block of `!!!` lines saying `NOT IN THE BUCKET` means the upload failed. The
  session still ends, and the files are lost with it; report it.

You don't need to watch it. If you interrupt cell 3, training goes on in the background and
the watchdog still ends the session. `ks.keep_alive()` switches the watchdog off, for when
you want to stay in the session; then end it with `ks.wrap_up()`.

## On the Mac, after the session

```bash
.venv/bin/python scripts/f1_bucket.py fetch 7-I
bash scripts/rerank_round7_score.sh
```

`fetch` downloads every archive of the tag to `~/Downloads/f1_runs-7-I*.tar.zst`, imports
the runs to `.cache/models/` (a failed run with its best/ too, marked failed) and deletes the
bucket's copies. The scoring script skips what is already scored. Its new work (~1 h):

- the five GLY arms and the two picture-token arms on full dev (GLY ~1 min each, the
  picture-token CEs ~11 min each on MPS);
- CPU latency of GLY@sb, GLY@so and RR@mini-soft-gly;
- `sweep` (each one blended with the first stage) and `sweep3` (each one added to the
  deployed blend, first stage + RR@mini-soft; both weights chosen on held-out halves);
- the report `results/rerank/<date>.md`.

Then, in a Claude session: "Session I is fetched and scored (results/rerank/<date>.md). Write
it up in docs/reranker-plan.md §12 and say whether the glyph helps: picture tokens against
mini-soft and the shuffle control, and the GLY arms in sweep3."
