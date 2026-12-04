# Next Kaggle sessions: round 6c, sessions D1 and D2 (prepared 2026-12-03)

The standing rules (settings, the bucket, persistence, limits) are in
[f1-kaggle-run.md](f1-kaggle-run.md); this file holds only what these two sessions run.
It is replaced for each new session; earlier versions are in git.

## Why

Session C (2026-12-02/03) finished three runs (imported 2026-12-03), but its big run,
`F1@all-large-para-all3k-vkd2` (e5-large with all 13.3k Argon VLM lists), paused at step
3144 of 3500 and its resume state was lost with the interactive VM. It was the best big
model so far on validation: nDCG@5 0.6245 at the pause and still rising, against 0.607 for
`-vkd` (4k lists) and 0.592 for `F1@all-large-para-all3k`. So it is rerun from the start:
~12.5 h of training, more than one session, so it pauses at 660 min (D1) and finishes in a
short second session (D2). GPU 1 in D1 takes the Flash A/B (planned for session D) and a
label-free fix for the parent heading: Realistic's container headings ("Random Ideas",
"Long-Term Goals") pull their tasks onto an icon of the heading, and the VLM lists made it
worse (f1-dual-encoder.md "The parent heading on Realistic"). The two `-bk` arms put a
content-free heading before 20% of the title-form rows, labels unchanged.

Quota: account 2 showed 11:33 of 30 h used on 2026-12-03, so 18.5 h are left; D1 + D2
take ~13 h.

## Before D1 (once)

1. **Persistence test** (2 minutes, CPU, no GPU quota): [f1-kaggle-run.md](f1-kaggle-run.md)
   "Persistence", steps 1–4.
2. **The bucket**: [f1-kaggle-run.md](f1-kaggle-run.md) "The bucket", steps 1–5 (~10 min).
   Without it D1 still runs, but you must be there at the end to download, and the paused
   run then survives only through persistence.
3. **Upload the data**: Kaggle → *Datasets* → account 2's F1 dataset → *New Version* →
   upload `data/private/f1/f1_data.tar.gz` (114.7 MB, built 2026-12-03 at 12:20). Same rows,
   VLM lists and teacher scores as round 6c's version (checked byte for byte); new are
   `kaggle_session.py`, the cells' helpers, and train_f1.py's `-bk` arms (`--bucket-p`; runs
   without it are unchanged, so the vkd2 rerun is round 6c's recipe exactly). Round 6c's tarball is kept as
   `f1_data.round6c.tar.gz`.

## Session D1 (~11.3 h)

**Inputs:** only the new dataset version (remove every other input from the notebook:
no notebook outputs are needed).
**Settings:** GPU T4 ×2, Internet on, Persistence **Files only**, secret `GCS_KEY` attached.

| GPU | queue | estimate |
|---|---|---|
| 0 | `F1@all-large-para-all3k-vkd2` from the start (3,500 steps, ~12.5 s each), pauses at 660 min near step 3,150 | 11 h |
| 1 | the Flash A/B at F1@1k's size: `F1@1k-kd-argon`, `F1@1k-kd-flash` and their `-s1` seeds (1,000 judged EN tasks + the listwise term on 1,424 MS-LaTTE lists by Argon or by Flash), ~1.7 h; then `F1@all-lr-para-all3k-vkd2-bk` (~2.3 h) and `F1@all-kd-final-vkd2-bk` (~3.8 h) | ~7.8 h |

Start the session, then at once *Run All*: the 12 h limit counts from the start.

```python
# 1. Setup: check the data, GPUs and the bucket
import sys
from pathlib import Path
sys.path.insert(0, str(next(Path("/kaggle/input").rglob("kaggle_session.py")).parent))
import kaggle_session as ks
ks.setup("6c-D1", vlm_sets={"cand2": 9307, "cand2f": 1424})
```

```python
# 2. Train: GPU 0 the big model (pauses at 660 min); GPU 1 the Flash A/B, then the -bk arms
ks.run({
    0: ["--run F1@all-large-para-all3k-vkd2 --max-minutes 660 --state-at pause"],
    1: ["--run F1@1k-kd-argon,F1@1k-kd-flash,F1@1k-kd-argon-s1,F1@1k-kd-flash-s1",
        "--run F1@all-lr-para-all3k-vkd2-bk,F1@all-kd-final-vkd2-bk --max-minutes 300"],
})
```

```python
# 3. Package the finished runs, upload them and the paused run to the bucket
ks.finish()
```

**Check:**

- Cell 1, within a minute: `shipped teacher scores match: ['F1-all-large-all3k',
  'F1-all-large-e8']`, `VLM lists: {... 'cand2': 9307, 'cand2f': 1424}`, two Tesla T4
  lines, and `bucket gs://…/f1/6c-D1/: write, read and delete work`. If it says `NO BUCKET`
  instead, the secret is not attached: fix that and run cell 1 again before cell 2.
- Cell 2's first report (after 5 min): gpu0.log at `step 20/3500` (about 12 s/step) after
  `15283 rows with a VLM list`; gpu1.log on `F1@1k-kd-argon`, past its first steps.
- Every 10 min cell 2 prints the last two lines of each log. GPU 1 reaches the `-bk` arms
  after ~1.7 h and ends after ~7.8 h; GPU 0 ends with `paused at step 31xx; rerun the same
  command to resume`.
- Cell 3 (~5 min): `finished this session: ['F1-1k-kd-argon', 'F1-1k-kd-argon-s1',
  'F1-1k-kd-flash', 'F1-1k-kd-flash-s1', 'F1-all-kd-final-vkd2-bk',
  'F1-all-lr-para-all3k-vkd2-bk']`, then two `uploaded …` lines (the archive, ~2.5 GB, and
  the paused run's directory, ~5–6 GB) and `DONE`.

Then stop the session (*Stop Session*, or the power button): the GPU hours count until
then. Nothing needs downloading in the browser.

*Done 2026-12-04, fetched and imported. Persistence did not keep the paused run's
`last/state.pt` (nor any large file: [f1-kaggle-run.md](f1-kaggle-run.md) §4), so D2
restores it from the bucket (4.5 GB, `f1/paused/`).*

If you interrupt cell 2, training goes on in the background: `ks.watch()` waits again,
`ks.stop()` ends it.

## Session D2 (~1.7 h), after D1

**Inputs and settings:** the same notebook, the same dataset version, the same settings.

```python
# 1. Setup (persistence brings back D1's small files only)
import sys
from pathlib import Path
sys.path.insert(0, str(next(Path("/kaggle/input").rglob("kaggle_session.py")).parent))
import kaggle_session as ks
ks.setup("6c-D2", vlm_sets={"cand2": 9307, "cand2f": 1424}, min_free_gb=5)
```

```python
# 2. The paused run: from /kaggle/working if persistence kept it whole, else from the bucket
ks.restore("F1-all-large-para-all3k-vkd2")
```

```python
# 3. Train: finish the big model (~350 steps); GPU 1 has nothing to do
ks.run({0: ["--run F1@all-large-para-all3k-vkd2 --max-minutes 200 --state-at pause"]})
```

```python
# 4. Package and upload
ks.finish()
```

```python
# 5. Optional: check the bucket holds this session's uploads, then end the session.
# (The dataset's kaggle_session.py predates ks.end_session(), so this cell does it inline.)
# Afterwards the page shows "An unknown error occurred" and "Session Fatal": reload it.
import base64, hashlib, os, signal, time
def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""): h.update(c)
    return base64.b64encode(h.digest()).decode()
b, arch = ks.S["bucket"], ks.WORK / ks.ARCHIVE
blob = b.get_blob(f"f1/{ks.S['tag']}/{ks.ARCHIVE}")
assert blob is not None and blob.size == arch.stat().st_size and blob.md5_hash == md5(arch), \
    "the bucket's copy is missing or differs: NOT ending the session"
for n in ks._paused():
    assert b.blob(f"f1/paused/{n}.tar.zst").exists(), f"{n} is not in the bucket: NOT ending the session"
srv = os.getppid()
assert b"jupyter" in open(f"/proc/{srv}/cmdline", "rb").read(), "parent is not the Jupyter server: NOT ending"
ks.log(f"gs://{b.name}/{blob.name} ({blob.size / 1e9:.2f} GB) matches; ending the session")
time.sleep(2)
os.kill(srv, signal.SIGTERM)
```

**Check:** cell 1 says `/kaggle/working already holds (persistence): finished [...]`
(D1's six runs, small files only) and `paused []`. Cell 2 says `restored from the bucket`
(a 4.5 GB download, about a minute). After 5 min gpu0.log has `resumed at step 31xx`.
Cell 4: `finished this session: ['F1-all-large-para-all3k-vkd2']`, the upload, and the
paused copy deleted from the bucket. With cell 5: its `matches; ending the session` line,
then the error dialog; reload the page and check *View Active Events* that the session is
gone (the first real use of this way to stop). Without cell 5, stop the session by hand.

## On the Mac, after each session

D1 (the Flash A/B and the -bk arms):

```bash
.venv/bin/python scripts/f1_bucket.py fetch 6c-D1
nice -n 15 .venv/bin/python scripts/silver_eval.py --methods F1@1k-kd-argon,F1@1k-kd-flash,F1@1k-kd-argon-s1,F1@1k-kd-flash-s1,F1@all-lr-para-all3k-vkd2-bk,F1@all-kd-final-vkd2-bk --versions v2
nice -n 15 .venv/bin/python scripts/silver_paired.py F1@1k-kd-flash:F1@1k-kd-argon F1@1k-kd-flash-s1:F1@1k-kd-argon-s1 F1@1k-kd-argon:F1@1k-vj F1@1k-kd-flash:F1@1k-vj F1@all-lr-para-all3k-vkd2-bk:F1@all-lr-para-all3k-vkd2 F1@all-kd-final-vkd2-bk:F1@all-kd-final-vkd2 --extra-grades g1,g2,g3,g4,g5,g6
nice -n 15 .venv/bin/python scripts/parent_effect.py --methods F1@all-lr-para-all3k-vkd2,F1@all-lr-para-all3k-vkd2-bk,F1@all-kd-final-vkd2,F1@all-kd-final-vkd2-bk
```

The -bk question: does Realistic's parent view rise above its title view again (Δ > 0,
collapse down from 0.41–0.45) without a loss on Personal or in the title view?

D2 (the big model):

```bash
.venv/bin/python scripts/f1_bucket.py fetch 6c-D2
nice -n 15 .venv/bin/python scripts/silver_eval.py --methods F1@all-large-para-all3k-vkd2 --versions v2
nice -n 15 .venv/bin/python scripts/silver_paired.py F1@all-large-para-all3k-vkd2:F1@all-large-para-all3k-vkd F1@all-large-para-all3k-vkd2:F1@all-large-para-all3k --extra-grades g1,g2,g3,g4,g5,g6
```

`fetch` downloads to `~/Downloads/f1_runs-<tag>.tar.zst`, imports it and deletes the
bucket's copy. Without the bucket: download `f1_runs.tar.zst` from the notebook and run
`.venv/bin/python scripts/f1_data.py import ~/Downloads/f1_runs.tar.zst` instead.

## Prompt for the next Claude Code session (after D2 is fetched)

```
Read CLAUDE.md, docs/next-data-and-distillation.md and docs/kaggle-next-session.md. Round 6c's sessions D1 and D2 are fetched from the bucket (or imported). Score them with the Mac commands in kaggle-next-session.md, compare each new run with its reference (paired ΔnDCG@5 with interval, hit@1 wins/losses, Personal separately), answer the -bk question with parent_effect.py, write the results into f1-dual-encoder.md and next-data-and-distillation.md, and record whether cell 5 ended the session (Active Events). Then say whether to start a new Kaggle session; if yes, follow the kaggle-give-complete-cells memory: all steps and complete cells in the final message.
```
