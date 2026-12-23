# Running F1 on Kaggle: standing rules

For the author and for coding agent sessions. What the *next* session runs, with its exact
cells, is in **[kaggle-next-session.md](kaggle-next-session.md)**; this file holds what
stays the same from session to session. The design of the runs is in
[f1-dual-encoder.md](f1-dual-encoder.md), the plan in
[next-data-and-distillation.md](next-data-and-distillation.md).

**History.** Until 2026-12-03 this file also held every round's session guide (rounds 3
to 6c, with sections such as "Round 5 retry", "Round 6b" or "Round 6c" that other docs
cite). They are in git: `git show 443cbbef:docs/f1-kaggle-run.md`. Results are in
f1-dual-encoder.md.

## 1. What runs where

- **Kaggle:** training and anything heavy. Two T4 GPUs, one queue
  per GPU. A session costs its wall time once, whatever the GPUs do, so keep both busy.
- **Mac:** building the data, importing runs, scoring on silver (the Personal eval text
  never goes to Kaggle).
- **Quota:** 30 GPU-hours per week per account; a session lasts at most 12 h. Two accounts
  exist; use the second only when the author offers it. Each account has its own copy of the
  dataset, notebook and secret.

## 2. Interactive sessions, not commits

*Save Version → Save & Run All (Commit)* queued for one to two days at the end of November
2026; an interactive session starts at once. So sessions run interactively:

- Start the session, then *Run All* straight away: the 12 h limit counts from the start.
- **The session ends itself** (since 2026-12-20, after session H idled with nothing
  saved): `ks.setup()` starts a watchdog that saves whatever exists, uploads it and stops
  the session a few minutes after the queues end, or at a hard deadline, whatever state
  the runs are in (§3). Nobody needs to be awake. The author's rule: an idle session costs
  more than a lost run; a new session is always cheap.
- Closing the tab or letting the Mac sleep does not stop an interactive session's code,
  but keep the tab open for the first ~15 minutes to see the first checks.
- An interactive session's `/kaggle/working` is lost when it ends; persistence (§4) does
  not bring back large files, so the bucket (§5) is what carries results and resumes.
- Downloading from the *Output* pane in the browser is unreliable for large files (clicks
  seem to do nothing; the download appears minutes later). Use the bucket.

## 3. The notebook

**Settings** (right-hand pane, *Session options*): Accelerator **GPU T4 ×2**; Internet
**on** (the runs download e5 from Hugging Face; it needs the account's phone
verification); Persistence **Files only** (§4).

**Inputs:** the F1 dataset, nothing else. Upload `data/private/f1/f1_data.tar.gz` as a
**new version** of the account's private dataset (Kaggle unpacks it). Remove old dataset
versions and old notebook outputs from the inputs: a resumed run comes from persistence or
from the bucket, never from an attached output.

**Secret:** `GCS_KEY`, attached to the notebook (§5).

**The cells** are short because the helpers ship with the data
(`scripts/kaggle_session.py`, copied into the tarball by `f1_data.py build`/`repack`):

```python
# 1. Setup
import sys
from pathlib import Path
sys.path.insert(0, str(next(Path("/kaggle/input").rglob("kaggle_session.py")).parent))
import kaggle_session as ks
ks.setup("<session tag>", vlm_sets={...})        # data checks, GPUs, disk, bucket
```

```python
# 2. Only for a resume: bring back a paused run
ks.restore("<run dir name, e.g. F1-all-large-para-all3k-vkd2>")
```

```python
# 3. Train: one queue per GPU, each a list of train_f1.py argument strings
ks.run({0: ["--run <preset> --max-minutes 660 --state-at pause"], 1: ["--run <preset>,<preset>"]})
```

```python
# 4. Stop the queues, save everything, upload it, end the session (GPU hours stop)
ks.wrap_up()
```

What each does:

- `setup(tag, vlm_sets, min_free_gb=15)` first starts the watchdog (below), then stops at once if the data is the wrong version
  (shipped teacher scores must match queries.jsonl; `vlm_sets` gives expected VLM list
  counts), if `/kaggle/working` lacks room, or if zstd cannot be installed. With the secret
  it writes, reads and deletes a test object in the bucket, so a broken upload shows in the
  first minute, not after 11 hours. It notes runs that persistence brought back.
- `run(queues)` refuses a run name that is not a preset (a misspelt name would train a
  default run for hours), launches one shell queue per GPU (logs
  `/kaggle/working/gpu<n>.log`), and prints the last lines of each log after 5 minutes and
  then every 10. Interrupting the cell does not stop training: `ks.watch()` waits again,
  `ks.stop()` ends it.
- `finish()` (= `save()`) packs every run directory that is new or changed since `setup()`,
  whatever its state: finished (done.json), failed (failed.json: diverged, crashed, killed),
  or with only best/ and logs; never resume states. With the logs, `session.json` (each
  run's status, the queues' exit codes) goes into `/kaggle/working/f1_runs.tar.zst`, which
  is uploaded to `gs://<bucket>/f1/<tag>/`. Each paused run's whole directory goes to
  `f1/paused/<run>.tar.zst` (with a record of its file sizes), and the bucket's paused copy
  of any run that has now finished is deleted. Every upload is checked (the bucket's copy
  must have the local file's size and MD5) and tried 3 times. It never overwrites: a second
  save in the same tag is `f1_runs-<HHMMSS>.tar.zst`, and `f1_bucket.py fetch` takes all of
  them. It refuses only while queues still run (then `ks.stop()` or `ks.wrap_up()`).
- `get_model(name)` pulls a finished checkpoint into `/tmp/ks/models/`: a first stage or an
  encoder (F1 runs), or a glyph run as a distillation teacher (GLY runs). On the Mac,
  `scripts/f1_bucket.py put-model <name>` puts it in the bucket first; it stays there 21 days.
- `restore(run)` uses the copy in `/kaggle/working` when persistence kept it and its file
  sizes match the bucket's record, otherwise downloads the bucket's copy.
- `wrap_up()` is the last cell: it stops the queues (SIGTERM to each queue's whole
  process group, SIGKILL a minute later; train_rerank.py records a killed run in
  failed.json), saves, uploads, and ends the session. It runs once, even if the watchdog
  calls it at the same moment.
- **The watchdog** (a thread started by `setup()`) calls `wrap_up()` 3 minutes after every
  queue has exited, 30 minutes after `setup()` if no queue was started (a cell that failed
  early), or at a hard deadline even with queues running. `run()` sets that deadline from
  the queues: per run its `--max-minutes` (600 without one) + 20 minutes, the slowest
  queue + 30 minutes, at most 11 h 15 min after `setup()`. A detached **deadman** process
  stops the Jupyter server 20 minutes after the deadline, in case the kernel itself hangs.
  `ks.keep_alive()` switches both off for an author who wants to stay in the session (then
  `ks.wrap_up()` by hand).
- `end_session()` (inside `wrap_up()`) never refuses: it saves first if nothing was saved,
  logs what is in the bucket and, loudly (`NOT IN THE BUCKET … the only copy`), what is
  not, then stops the Jupyter server (the kernel's parent) anyway. That ends the Kaggle
  session: the page shows "An unknown error occurred…" and "Session Fatal"; close the
  dialog and reload the page. Check *View Active Events* the first time that the session
  is gone. Until 2026-12-20 it refused unless everything was uploaded, which left session
  H running idle after both runs failed. Tested 2026-12-04 on a CPU session:
  the classic-Notebook JavaScript `IPython.notebook.session.delete()` fails in Kaggle's
  JupyterLab (`IPython is not defined`), and SIGTERM to PID 1 (a `/bin/sh` that starts the
  server) is ignored; stopping the server works because it is that shell's last command.
  **First real use, session D2 (2026-12-04): it worked.** Cell 5 (the same checks inline)
  printed its `matches; ending the session` line, the page showed the error dialog, and
  after a reload *View Active Events* no longer listed the session.

**Testing a change to the helpers** on the Mac: `tests/test_kaggle_session.py` runs the
end of a session against an in-memory bucket with a `sleep` process as the server
(`KS_WORK`, `KS_TMP`, `KS_SERVER_PID`): failed queues saved and the session ended by the
watchdog, the hard deadline killing a queue's children, a bucket outage, two wrap-ups at
once, leftovers not saved again, the deadman. `scripts/f1_bucket.py test` runs `finish`
(a failed run included), `restore`, `end_session(dry_run=True)` and a second save that must
not overwrite against the real bucket.

## 4. Persistence (Files only)

Kaggle's *Persistence* setting keeps `/kaggle/working` from one session of a notebook to
its **next session**: when the notebook starts again, the files are back. Kaggle calls it
best-effort (a crash can lose them), it must be on before the session stops, and it cannot
keep more than fits in `/kaggle/working` (~19.5 GiB).

It does **not** give a stopped interactive session a downloadable output, as a committed
version has. To get at the files after a session, start the notebook again with
Accelerator **None** (CPU: no GPU quota); the files are back and can be downloaded from
the *Output* pane. With the bucket, there is no need.

**Test (2 minutes, before relying on it):**

1. Open the notebook. *Session options*: Accelerator **None**, Persistence **Files only**.
2. Start the session and run `!date > /kaggle/working/persist_test.txt && ls -la /kaggle/working`.
3. Stop the session. Note whether the right-hand pane still lists `persist_test.txt` and
   offers a download while stopped.
4. Start the session again (still CPU) and run `!cat /kaggle/working/persist_test.txt`.
   The date from step 2 means persistence works.

Then set the accelerator back to GPU T4 ×2 (keep Files only).

**What it kept after session D1 (2026-12-04): not the large files.** D1 was stopped by
hand after `finish()`. The next start (CPU, then GPU) brought back 323 MiB of
`/kaggle/working`: the runs' small files (done.json, train_log, config, tokenizer,
icon_matrix.npz) and the logs, but not the 1.98 GB `f1_runs.tar.zst`, not the weights in
`runs/*/best/`, and not the paused run's `last/state.pt`. So persistence cannot carry a
resume or a run's results: the bucket does both. The accelerator makes no difference: a
start on CPU or GPU gets what the notebook's *last* session left. Rerunning `setup` +
`finish()` on such a restored directory finds nothing new: `setup()` records what is there,
and only what changes afterwards is saved. A save never overwrites an earlier archive (that
rerun had uploaded a 91 MB archive of logs over `f1/6c-D1/`, harmless only because D1 was
already fetched). A session ended by `end_session()` ends as "Fatal", which may skip persistence
altogether; nothing depends on it.

## 5. The bucket

The last cell uploads the run archive and any paused run to the pinned GCP project's
private bucket, `gs://<project>-tcr-batch/f1/` (the bucket that holds the Vertex batch
files). The session can then end on its own, nothing is downloaded in the browser, and a
paused run's resume state survives the VM. On the Mac, `scripts/f1_bucket.py fetch <tag>`
downloads with progress and retries, imports, and deletes the bucket's copy.

**Access.** The notebook uses a service account, `kaggle-f1`, whose only right is
`storage.objectAdmin` on objects under `f1/` in that bucket (an IAM condition): its key,
kept as a Kaggle secret, cannot read the Vertex files beside them or touch anything else in
the project. Kaggle's *Add-ons → Google Cloud Services* was the other way; it is not used,
since it links a whole Google account (all its projects) to the Kaggle account. A private
Hugging Face repo was ruled out too: weights trained on Personal-style text would go to a
new third party.

**Cost** (billed to the pinned project's credit): uploads are free; storage ~$0.02 per
GB-month; downloads to the Mac ~$0.12 per GB, so ~$0.20–0.60 per session. A lifecycle rule
deletes anything under `f1/` after 21 days.

**Setup, once per GCP project** (~10 minutes). The project is whatever `.env` pins
(2026-12-03: digest, `acervo-514323`); `f1_bucket.py` goes through `tcr/gcp.py`'s checks
and refuses anything else.

1. On the Mac, in the repo:
   ```bash
   .venv/bin/python scripts/gcp_check.py
   .venv/bin/python scripts/f1_bucket.py setup
   ```
   The first shows the pinned account and project. `setup` creates the bucket if missing,
   turns on the IAM API, creates the service account, grants it the `f1/` prefix only, adds
   the 21-day rule (keeping any earlier rules), writes the key to
   `~/.gcloud-adc/kaggle-f1-<project>.json` (mode 600), and tests it: writes under `f1/`
   must work, writes elsewhere must be refused. It ends with "Next: …".
2. `.venv/bin/python scripts/f1_bucket.py test`: the notebook's own upload and restore
   code against the bucket, with the key (a few seconds, a few MB).
3. `pbcopy < ~/.gcloud-adc/kaggle-f1-acervo-514323.json` (the path `setup` printed).
4. In the Kaggle notebook editor: menu *Add-ons* → *Secrets* → *Add Secret*. Label
   `GCS_KEY`, value: paste (⌘V), *Save*. Make sure the secret's checkbox is ticked for this
   notebook. (A secret belongs to the Kaggle account; on the second account add it again.)
5. `pbcopy < /dev/null` to clear the clipboard. Keep the key file. If it ever leaks, delete
   the key in the console (*IAM → Service accounts → kaggle-f1 → Keys*) and run `setup`
   again after removing the file.

Checks in the notebook: cell 1 prints `bucket gs://…/f1/<tag>/: write, read and delete
work`; `NO BUCKET` means the secret is not attached.

## 6. Limits and lessons

- **Disk.** Only `/kaggle/working` is saved, capped at 19.5 GiB; `/tmp` is the VM's disk
  (~57 GiB, lost). An e5-large run needs `best/` 2.2 GB, `best.tmp` 2.2 GB while it saves,
  and its resume state: 6.6 GB at every evaluation by default, or ~3.4 GB written only when
  it pauses with `--state-at pause` (Adam's moments in bf16). Two e5-large runs fit one
  session only with `--state-at pause`. e5-small runs take ~0.5 GB each.
- **Time.** e5-large: ~12–13 s per step on a T4 (F1@all-large-para-all3k's recipe with VLM
  lists: 875 steps per epoch). e5-small: ~0.5–1.5 s. Every e5-large run gets
  `--max-minutes` (≤ 660 for a session that starts with it), so it pauses resumably instead
  of dying at the 12 h limit; `--state-at pause` without `--max-minutes` loses the run on a
  crash. A paused run resumes with the same command and the same queries.jsonl (do not
  rebuild the data between the two sessions; `repack` keeps it byte-identical).
- **e5-large memory.** train_f1.py sets `expandable_segments` and encodes each batch in
  checkpointed chunks of 2,048 tokens (`--chunk-tokens`); the first lines say whether layer
  checkpointing is on (~25% slower).
- **Teacher scores** ship with the data (`teacher/*.npz`, keyed by queries.jsonl's hash);
  no session needs an earlier session's output.
- **Packaging** uses tar + `zstd -3 -T0` (zstd is installed with apt; it needs Internet
  on). A 2.5 GB archive takes about a minute.
- **Never** put Personal eval text in the data; the Personal-style training pool is
  approved for the author's Kaggle accounts.

## 7. After a session, on the Mac

```bash
.venv/bin/python scripts/f1_bucket.py fetch <tag>     # or: scripts/f1_data.py import ~/Downloads/f1_runs.tar.zst
nice -n 15 .venv/bin/python scripts/silver_eval.py --methods <the new runs> --versions v2
nice -n 15 .venv/bin/python scripts/silver_paired.py <new>:<reference> ... --extra-grades g1,g2,g3,g4,g5,g6
```

`import` copies each run's `best/` to `.cache/models/F1-<tag>` (gitignored), its
`done.json` (for a failed run its failed.json, with `"status": "failed"` and the reason) and
`train_log.jsonl` to `results/f1/` (commit them) and the teacher scores to
`data/private/f1/teacher/`. Scoring an e5-small run takes minutes, an e5-large run ~15 min
under `nice`. The exact commands for each session are in kaggle-next-session.md.

## 8. Preparing the next session

Write [kaggle-next-session.md](kaggle-next-session.md) anew: why, the quota, the data
version to upload, a table of the queues with estimates, the **complete** cells (never
"cell 1 as before, plus …"), the log lines that show a correct start, and the Mac commands.
Before handing it over, run a smoke test of any changed helper or preset on the Mac.
