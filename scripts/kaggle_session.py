"""Helpers for an F1 training session on Kaggle, so the notebook's cells stay short.

Shipped in the data tarball beside train_f1.py (scripts/f1_data.py `pack`). A session is:

    import sys; from pathlib import Path
    sys.path.insert(0, str(next(Path("/kaggle/input").rglob("kaggle_session.py")).parent))
    import kaggle_session as ks
    ks.setup("6c-D1")                      # checks; connects the bucket if the secret is attached
    ks.restore("F1-all-large-para-all3k-vkd2")   # only for a resume
    ks.get_model("F1-all-large-para-all3k-vkd2")  # a first stage for train_rerank.py (round 7)
    ks.run({0: ["--run A --max-minutes 660 --state-at pause"], 1: ["--run B,C"]})
    ks.wrap_up()                           # stop -> save -> upload -> end the session

The session ends itself (author, 2026-12-20, after session H idled with nothing saved): an
idle session costs more than a lost run. setup() starts a watchdog thread that calls
wrap_up() 3 minutes after every queue has exited, 30 minutes after setup() if no queue was
started, or at a hard deadline (each queue's --max-minutes plus margins, at most 11 h 15 min
after setup()) even if queues still run. A detached "deadman" process kills the Jupyter
server 20 minutes after that deadline in case the kernel itself hangs. ks.keep_alive()
switches both off, for an author who wants to stay in the session.

wrap_up() never refuses: it stops the queues (their whole process groups), packages every
run directory that changed in this session whatever its state (best/, logs, done.json or
failed.json; session.json lists each run's status), uploads with retries, reports loudly
what is not in the bucket, and stops the Jupyter server anyway. finish() is the same
without the stop and the end; end_session() saves first if nothing was saved.

The bucket (docs/f1-kaggle-run.md "The bucket") is gs://<project>-tcr-batch, the project
taken from a service-account key stored as the Kaggle secret GCS_KEY. Its objects:
f1/<tag>/f1_runs.tar.zst (finished runs, fetched on the Mac with scripts/f1_bucket.py),
f1/paused/<run>.tar.zst + .json (a paused run's directory and its file sizes, for the next
session's restore) and f1/models/<run>.tar.zst (a finished checkpoint the Mac uploaded with
`f1_bucket.py put-model`, for get_model()).

run() starts train_f1.py for F1@ presets and train_rerank.py (round 7, second stages) for
RR@ / SET@ / PW@ presets, which read first-stage checkpoints from TMP/models (get_model). Without the secret everything still works, but the archive must be
downloaded from the notebook before the session ends, and a paused run survives only in
/kaggle/working (Kaggle's "Files only" persistence), which in practice does not bring back
large files (docs/f1-kaggle-run.md "Persistence"): with the bucket, nothing depends on it.

Stopping the Jupyter server (the kernel's parent) ends the Kaggle session and its GPU
hours; the browser then shows an error dialog and "Session Fatal" (reload the page).
Archives never overwrite each other: the first is f1/<tag>/f1_runs.tar.zst, later ones in
the same tag f1_runs-<HHMMSS>.tar.zst (f1_bucket.py fetch takes them all).

KS_INPUT, KS_WORK, KS_TMP override the Kaggle paths and KS_SERVER_PID the process to stop
(tests on the Mac). Stdlib only, plus google-cloud-storage for the bucket (preinstalled on
Kaggle).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

INPUT = Path(os.environ.get("KS_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("KS_WORK", "/kaggle/working"))
TMP = Path(os.environ.get("KS_TMP", "/tmp/ks"))      # the VM's disk: not saved, not capped
RUNS = WORK / "runs"
DATA_DIR = Path(__file__).resolve().parent
TRAIN = DATA_DIR / "train_f1.py"
RERANK = DATA_DIR / "train_rerank.py"
RERANK_PRESETS = ("RR@", "SET@", "PW@", "GLY@")
MODELS = TMP / "models"                              # first-stage checkpoints (get_model)
SECRET = "GCS_KEY"
ARCHIVE = "f1_runs.tar.zst"

S = {"tag": None, "old": set(), "bucket": None, "jobs": [], "restored": set(),
     "uploaded": {}, "failed_uploads": {}, "finished": False, "saved": False, "wrapped": False,
     "t0": None, "before": {}, "started": None, "deadline": None, "keep_alive": False,
     "watchdog": None, "deadman": None, "archives": []}

GRACE_MIN = 3            # wrap up this long after every queue has exited
IDLE_MIN = 30            # ... or this long after setup() if no queue was started
CAP_MIN = 11 * 60 + 15   # the hard deadline at the latest, after setup() (Kaggle stops at 12 h)
DEADMAN_MIN = 20         # the deadman kills the server this long after the hard deadline
POLL = 10                # the watchdog's check interval, seconds (tests shorten it)
STOP_WAIT = 60           # seconds between SIGTERM and SIGKILL for a queue's process group
TRIES = 3                # upload attempts
_WRAP = threading.RLock()


def log(msg: str) -> None:
    line = f"{datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    try:                                     # a record that goes into the archive too
        with open(WORK / "session.log", "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


def sh(cmd: str, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=True, check=True, **kw)


def free_gb(path: Path = WORK) -> float:
    return shutil.disk_usage(path).free / 1e9


# --- setup ---------------------------------------------------------------------------

def setup(tag: str, vlm_sets: dict = None, min_free_gb: float = 15, bucket: bool = True) -> None:
    """Check the data and the machine, and connect the bucket. `tag` names this session's
    folder in the bucket (f1/<tag>/). Stops at once on anything wrong, before any GPU work.
    Starts the watchdog first, so even a failed setup ends the session (IDLE_MIN later)."""
    S["tag"] = tag
    S["t0"] = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    _start_watchdog(S["t0"] + CAP_MIN * 60)
    copies = [p for p in INPUT.rglob("kaggle_session.py") if p.resolve() != Path(__file__).resolve()]
    if copies:
        log(f"WARNING: other data versions are attached too ({[str(c.parent) for c in copies]}); "
            f"this session uses {DATA_DIR}")
    log(f"data: {DATA_DIR}: {sorted(p.name for p in DATA_DIR.iterdir())}")
    assert TRAIN.exists(), f"no train_f1.py beside {__file__}"
    if not RERANK.exists():
        log("note: no train_rerank.py in this data version (RR@ / SET@ / PW@ runs need it)")

    sha = hashlib.sha1((DATA_DIR / "queries.jsonl").read_bytes()).hexdigest()
    import numpy as np
    for t in sorted((DATA_DIR / "teacher").glob("*.npz")):
        assert str(np.load(t)["queries_sha1"]) == sha, f"{t.name} does not match queries.jsonl"
    log(f"queries.jsonl {sha[:12]}; shipped teacher scores match: "
        f"{[t.stem for t in sorted((DATA_DIR / 'teacher').glob('*.npz'))]}")
    if vlm_sets:
        from collections import Counter
        have = Counter(json.loads(l)["set"] for l in open(DATA_DIR / "vlm.jsonl"))
        log(f"VLM lists: {dict(have)}")
        bad = {k: (have.get(k), v) for k, v in vlm_sets.items() if have.get(k) != v}
        assert not bad, f"wrong data version: VLM set counts (have, want) {bad}"

    subprocess.run("nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader", shell=True)
    _ensure_zstd()

    RUNS.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    S["old"] = {p.parent.name for p in RUNS.glob("*/done.json")}
    S["before"] = {d.name: _sizes(d) for d in RUNS.iterdir() if d.is_dir()}   # what is new is saved
    paused = _paused()
    if S["old"] or paused:
        log(f"/kaggle/working already holds (persistence): finished {sorted(S['old'])}, "
            f"paused {paused}")
    free = free_gb()
    log(f"/kaggle/working free: {free:.1f} GB")
    assert free >= min_free_gb, (f"need {min_free_gb} GB free in /kaggle/working; delete what an "
                                 f"earlier session left there (e.g. runs/<finished run>, {ARCHIVE})")
    if bucket:
        S["bucket"] = _connect()
    if S["bucket"] is None:
        log("NO BUCKET: download /kaggle/working/" + ARCHIVE + " yourself before the session ends")


def _ensure_zstd() -> None:
    if not shutil.which("zstd"):
        subprocess.run("apt-get update -qq && apt-get install -y -qq zstd", shell=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert shutil.which("zstd"), "zstd did not install (is Internet on in the notebook's settings?)"


def _paused() -> list:
    return sorted(d.name for d in RUNS.glob("*")
                  if (d / "last" / "state.pt").exists() and not (d / "done.json").exists())


# --- the bucket ----------------------------------------------------------------------

def _key() -> dict | None:
    if os.environ.get("KS_KEY_FILE"):                    # tests on the Mac
        return json.loads(Path(os.environ["KS_KEY_FILE"]).read_text())
    try:
        from kaggle_secrets import UserSecretsClient
        return json.loads(UserSecretsClient().get_secret(SECRET))
    except Exception as e:                               # not on Kaggle, or not attached
        log(f"no secret {SECRET} ({type(e).__name__}: {e})")
        return None


def bucket_from_key(info: dict):
    """The project's bucket, as the service account in `info` sees it."""
    from google.cloud import storage
    from google.oauth2 import service_account
    creds = service_account.Credentials.from_service_account_info(info)
    client = storage.Client(project=info["project_id"], credentials=creds)
    return client.bucket(f"{info['project_id']}-tcr-batch")


def check_bucket(b, prefix: str) -> None:
    """Write, read and delete a small object: the account's rights, tested before any GPU work."""
    blob = b.blob(f"{prefix}/_check")
    blob.upload_from_string(datetime.now().isoformat())
    blob.download_as_bytes()
    blob.delete()


def _connect():
    info = _key()
    if info is None:
        return None
    b = bucket_from_key(info)
    check_bucket(b, f"f1/{S['tag']}")
    log(f"bucket gs://{b.name}/f1/{S['tag']}/: write, read and delete work")
    return b


def _md5(path: Path) -> str:
    """Base64 MD5, as GCS reports it in blob.md5_hash."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode()


def _upload(path: Path, name: str) -> None:
    """Upload, then check the bucket's copy has the local file's size and MD5."""
    size, md5 = path.stat().st_size, _md5(path)
    blob = S["bucket"].blob(name)
    blob.chunk_size = 64 * 1024 * 1024                   # resumable, retried per chunk
    t = time.time()
    blob.upload_from_filename(str(path), timeout=600)
    blob.reload()
    assert (blob.size, blob.md5_hash) == (size, md5), (
        f"gs://{S['bucket'].name}/{name}: the bucket's copy differs (size {blob.size} vs {size}, "
        f"md5 {blob.md5_hash} vs {md5})")
    S["uploaded"][name] = size
    mb = size / 1e6
    log(f"uploaded {path.name} ({mb:,.0f} MB, {mb / max(time.time() - t, 1e-3):.0f} MB/s, "
        f"md5 checked) -> gs://{S['bucket'].name}/{name}")


# --- resume --------------------------------------------------------------------------

def _sizes(d: Path) -> dict:
    return {str(p.relative_to(d)): p.stat().st_size for p in sorted(d.rglob("*")) if p.is_file()}


def restore(name: str) -> None:
    """Bring back a paused run's directory (runs/<name>: best/, last/state.pt, logs). Uses
    the copy in /kaggle/working if persistence kept it whole (file sizes as recorded in the
    bucket), otherwise downloads the bucket's copy."""
    d = RUNS / name
    b = S["bucket"]
    manifest = None
    if b is not None and b.blob(f"f1/paused/{name}.json").exists():
        manifest = json.loads(b.blob(f"f1/paused/{name}.json").download_as_bytes())
    if (d / "last" / "state.pt").exists():
        if manifest is None or _sizes(d) == manifest:
            log(f"{name}: resume state found in /kaggle/working"
                + (" (sizes match the bucket's record)" if manifest else " (no bucket record to check)"))
            S["restored"].add(name)
            return
        log(f"{name}: the copy in /kaggle/working differs from the bucket's record; downloading")
        shutil.rmtree(d)
    assert b is not None and manifest is not None, (
        f"{name}: no resume state in /kaggle/working and none in the bucket")
    tar = TMP / f"{name}.tar.zst"
    t = time.time()
    b.blob(f"f1/paused/{name}.tar.zst").download_to_filename(str(tar), timeout=600)
    log(f"{name}: downloaded {tar.stat().st_size / 1e9:.2f} GB in {time.time() - t:.0f} s")
    sh(f"zstd -dc '{tar}' | tar -xf - -C '{RUNS}'")
    tar.unlink()
    assert _sizes(d) == manifest, f"{name}: unpacked files differ from the bucket's record"
    log(f"{name}: restored from the bucket; resumes at its last pause")
    S["restored"].add(name)


# --- training ------------------------------------------------------------------------

def run(queues: dict, every: int = 600, deadline_minutes: float = None) -> list:
    """One queue per GPU: {gpu: [train_f1.py args, ...]}, run one after another (a failed
    entry does not stop the next). Logs in /kaggle/working/gpu<n>.log; their last lines are
    printed here at 5 minutes and then every `every` seconds. Sets the watchdog's hard
    deadline from the queues' --max-minutes (or `deadline_minutes` from now)."""
    if isinstance(next(iter(queues.values())), str):
        queues = {g: [q] for g, q in queues.items()}
    for entries in queues.values():          # a misspelt name would train a default run for hours
        for e in entries:
            args = e.split()
            script = _script(e)
            if "--run" in args and "--smoke" not in args:
                presets = script.read_text()
                for name in args[args.index("--run") + 1].split(","):
                    assert f'"{name}"' in presets, f"{name} is not a preset in {script.name}"
    S["jobs"] = []
    for gpu, entries in queues.items():
        cmd = "; ".join(_command(e) for e in entries)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        logf = WORK / f"gpu{gpu}.log"
        # its own process group, so stop() reaches the python under the shell too
        S["jobs"].append((gpu, subprocess.Popen(cmd, shell=True, env=env, stdout=open(logf, "w"),
                                                stderr=subprocess.STDOUT, start_new_session=True)))
        log(f"GPU {gpu}: {len(entries)} command(s) -> {logf.name}")
    S["started"] = time.time()
    if deadline_minutes is None:
        deadline_minutes = max(_queue_minutes(e) for e in queues.values()) + 30
    cap = (S["t0"] or time.time()) + CAP_MIN * 60
    _start_watchdog(min(time.time() + deadline_minutes * 60, cap))
    return watch(every, first=300)


def _queue_minutes(entries: list) -> float:
    """A queue's longest plausible time: per run, its --max-minutes (600 without one) plus
    20 minutes for loading and evaluations."""
    total = 0.0
    for e in entries:
        args = e.split()
        names = args[args.index("--run") + 1].split(",") if "--run" in args else [""]
        cap = float(args[args.index("--max-minutes") + 1]) if "--max-minutes" in args else 600.0
        total += len(names) * ((cap or 600.0) + 20)
    return total


def _script(entry: str) -> Path:
    """train_rerank.py for an entry whose --run names are all RR@ / SET@ / PW@ / GLY@ presets,
    train_f1.py otherwise; one entry never mixes the two."""
    args = entry.split()
    names = args[args.index("--run") + 1].split(",") if "--run" in args else []
    rr = [n.startswith(RERANK_PRESETS) for n in names]
    assert not (any(rr) and not all(rr)), f"one entry runs one script's presets: {entry}"
    return RERANK if names and all(rr) else TRAIN


def _command(entry: str) -> str:
    script = _script(entry)
    extra = f" --models {MODELS}" if script == RERANK else ""
    return f"{sys.executable} {script} --data {DATA_DIR} --out {RUNS}{extra} {entry}"


def _complete(d: Path) -> bool:
    """An F1 checkpoint (a first stage, an encoder) or a GLY run (a distillation teacher)."""
    return any(all((d / f).exists() for f in fs) for fs in (
        ("config.json", "icon_matrix.npz"), ("glyph.json", "text_delta.pt", "glyph_vectors.npz")))


def get_model(name: str) -> None:
    """A finished checkpoint (e.g. a first stage for train_rerank.py) from the bucket's
    f1/models/<name>.tar.zst into TMP/models/<name>, once per session."""
    d = MODELS / name
    if _complete(d):
        log(f"{name}: already in {MODELS}")
        return
    b = S["bucket"]
    assert b is not None, "get_model needs the bucket (attach the GCS_KEY secret, rerun setup)"
    blob = b.blob(f"f1/models/{name}.tar.zst")
    assert blob.exists(), (f"no gs://{b.name}/f1/models/{name}.tar.zst: on the Mac, "
                           f"scripts/f1_bucket.py put-model {name}")
    MODELS.mkdir(parents=True, exist_ok=True)
    tar = TMP / f"{name}.model.tar.zst"
    t = time.time()
    blob.download_to_filename(str(tar), timeout=600)
    log(f"{name}: downloaded {tar.stat().st_size / 1e9:.2f} GB in {time.time() - t:.0f} s")
    sh(f"zstd -dc '{tar}' | tar -xf - -C '{MODELS}'")
    tar.unlink()
    assert _complete(d), f"{d}: incomplete checkpoint"
    log(f"{name}: ready in {d} ({sorted(p.name for p in d.iterdir())})")


def tail(n: int = 2) -> None:
    for gpu, _ in S["jobs"]:
        logf = WORK / f"gpu{gpu}.log"
        if logf.exists():
            lines = [l for l in logf.read_text().splitlines()
                     if l.strip() and "warn" not in l.lower() and "it/s]" not in l]
            print(f"gpu{gpu}.log", *lines[-n:], sep="\n  ", flush=True)


def watch(every: int = 600, first: int = None) -> list:
    """Wait for the queues, printing progress. Interrupting this cell does not stop training:
    run ks.watch() again to keep waiting, or ks.stop() to end the runs."""
    try:
        wait = first or every
        while any(p.poll() is None for _, p in S["jobs"]) and not S["wrapped"]:
            t = time.time()
            while time.time() - t < wait and any(p.poll() is None for _, p in S["jobs"]):
                time.sleep(min(10, POLL))
            wait = every
            tail()
    except KeyboardInterrupt:
        log("stopped watching; training goes on. ks.watch() to wait again, ks.stop() to end it")
        return []
    codes = [p.returncode for _, p in S["jobs"]]
    log(f"all queues ended; exit codes {codes}")
    tail(4)
    return codes


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def stop(wait: float = None) -> None:
    """End every queue: SIGTERM to its whole process group (the shell and the training
    process under it; train_rerank.py then writes failed.json), SIGKILL after `wait` s."""
    wait = STOP_WAIT if wait is None else wait
    groups = [p.pid for _, p in S["jobs"] if _group_alive(p.pid)]
    if not groups:
        return
    for g in groups:
        try:
            os.killpg(g, signal.SIGTERM)
        except ProcessLookupError:
            pass
    t = time.time()
    while time.time() - t < wait and any(_group_alive(g) for g in groups):
        for _, p in S["jobs"]:
            p.poll()                              # reap the shells
        time.sleep(0.5)
    for g in groups:
        if _group_alive(g):
            try:
                os.killpg(g, signal.SIGKILL)
                log(f"process group {g} ignored SIGTERM for {wait:.0f} s: killed")
            except ProcessLookupError:
                pass
    for _, p in S["jobs"]:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
    log("queues stopped (a run without a pause state keeps only its best/ so far)")


# --- the end -------------------------------------------------------------------------

def _status(d: Path) -> str:
    if (d / "done.json").exists():
        return "done"
    if (d / "failed.json").exists():
        try:
            why = json.loads((d / "failed.json").read_text()).get("reason", "?")
        except (OSError, ValueError):
            why = "?"
        return f"failed: {why}" + ("" if (d / "best").is_dir() else " (no best/)")
    if (d / "last" / "state.pt").exists():
        return "paused"
    return "no record" + (", best/ kept" if (d / "best").is_dir() else ", no checkpoint")


def _changed() -> list:
    """Run directories that are new or changed since setup() (persistence's leftovers that
    nothing touched are not saved again)."""
    if not RUNS.exists():
        return []
    return sorted(d.name for d in RUNS.iterdir()
                  if d.is_dir() and _sizes(d) != S["before"].get(d.name))


def _archive_name() -> str:
    """f1/<tag>/f1_runs.tar.zst, or with a time suffix if that exists (never overwrite)."""
    base = f"f1/{S['tag']}/{ARCHIVE}"
    taken = base in S["archives"]
    if not taken and S["bucket"] is not None:
        try:
            taken = S["bucket"].blob(base).exists()
        except Exception as e:
            log(f"could not check gs://.../{base} ({type(e).__name__}: {e}); using a new name")
            taken = True
    return base.replace(".tar.zst", f"-{datetime.now():%H%M%S}.tar.zst") if taken else base


def _upload_retry(path: Path, name: str) -> bool:
    for i in range(1, TRIES + 1):
        try:
            _upload(path, name)
            S["failed_uploads"].pop(name, None)
            return True
        except Exception as e:
            S["failed_uploads"][name] = f"{type(e).__name__}: {e}"
            log(f"upload {i}/{TRIES} of {path.name} failed: {type(e).__name__}: {e}")
            if i < TRIES:
                time.sleep(1 if os.environ.get("KS_TEST") else 30 * i)
    return False


def save(force: bool = False) -> None:
    """Package every run directory that changed in this session, whatever its state, with
    the logs and session.json (each run's status) into /kaggle/working/<archive>; upload it
    and every paused run's directory; drop the bucket's paused copies of runs now done.
    Never returns early for want of finished runs; every step is in its own try/except."""
    with _WRAP:
        running = [g for g, p in S["jobs"] if p.poll() is None]
        if running and not force:
            log(f"queues still running on GPU {running}: nothing saved (ks.stop() first, or ks.wrap_up())")
            return
        changed = _changed()
        status = {n: _status(RUNS / n) for n in changed if n not in ("teacher", "vectors")}
        new = [n for n, st in status.items() if st == "done"]
        paused = [n for n in _paused() if n in changed or n in S["restored"]]
        log(f"this session's runs: {status or 'none'}")
        try:
            (WORK / "session.json").write_text(json.dumps({
                "tag": S["tag"], "runs": status, "exit_codes": {g: p.poll() for g, p in S["jobs"]},
                "setup": S["t0"], "queues_started": S["started"], "saved": time.time(),
                "deadline": S["deadline"]}, indent=1))
        except OSError as e:
            log(f"could not write session.json ({e})")
        logs = sorted(p.name for p in WORK.glob("*.log")) + ["session.json"]
        items = [f"runs/{n}" for n in changed] + [i for i in logs if (WORK / i).exists()]
        name = _archive_name()
        arch = WORK / Path(name).name
        try:
            sh(f"tar -cf - --exclude='*/last/*' {' '.join(repr(i) for i in items)} "
               f"| zstd -3 -T0 -q -f -o '{arch.name}'", cwd=WORK)
            log(f"{arch} {arch.stat().st_size / 1e9:.2f} GB")
        except Exception as e:
            log(f"PACKAGING FAILED ({type(e).__name__}: {e}); the files stay in {WORK}")
            arch = None
        S["saved"] = True
        b = S["bucket"]
        if b is None:
            log(f"NO BUCKET: {arch} and runs/ in /kaggle/working are the only copy")
            return
        if arch is not None:
            S["archives"].append(name)
            _upload_retry(arch, name)
        for n in paused:
            try:
                tar = TMP / f"{n}.tar.zst"
                sh(f"tar -cf - -C '{RUNS}' '{n}' | zstd -1 -T0 -q -f -o '{tar}'")
                if _upload_retry(tar, f"f1/paused/{n}.tar.zst"):
                    b.blob(f"f1/paused/{n}.json").upload_from_string(json.dumps(_sizes(RUNS / n)))
                tar.unlink(missing_ok=True)
            except Exception as e:
                S["failed_uploads"][f"f1/paused/{n}"] = f"{type(e).__name__}: {e}"
                log(f"paused run {n}: not saved to the bucket ({type(e).__name__}: {e})")
        for n in new:
            for ext in ("tar.zst", "json"):
                try:
                    blob = b.blob(f"f1/paused/{n}.{ext}")
                    if blob.exists():
                        blob.delete()
                        log(f"deleted gs://{b.name}/f1/paused/{n}.{ext} (the run has finished)")
                except Exception as e:
                    log(f"could not delete f1/paused/{n}.{ext} ({e}); harmless")
        S["finished"] = not S["failed_uploads"]
        log(f"saved. On the Mac: .venv/bin/python scripts/f1_bucket.py fetch {S['tag']}")
        if paused:
            log(f"paused, resumable next session: {paused}")


def finish() -> None:
    """Package and upload this session's runs (save()), without ending the session."""
    save()


def _report() -> bool:
    """Log what is in the bucket and, loudly, what is not. True if everything is there."""
    b, ok = S["bucket"], True
    for name, size in S["uploaded"].items():
        try:
            blob = b.get_blob(name)
            there = blob is not None and blob.size == size
        except Exception as e:
            there = False
            log(f"could not check {name} ({type(e).__name__}: {e})")
        log(f"{'in the bucket' if there else 'MISSING from the bucket'}: {name} ({size / 1e9:.2f} GB)")
        ok &= there
    if b is None or S["failed_uploads"] or not S["uploaded"]:
        ok = False
        bar = "!" * 72
        print(f"{bar}\nNOT IN THE BUCKET: {S['failed_uploads'] or 'nothing was uploaded'}\n"
              f"/kaggle/working is the only copy, and it is lost when the session ends.\n{bar}",
              flush=True)
        log("NOT IN THE BUCKET: see above")
    return ok


def _server_pid() -> int:
    """The Jupyter server's PID: KS_SERVER_PID (tests), the kernel's parent on Kaggle, else
    any jupyter-server."""
    if os.environ.get("KS_SERVER_PID"):
        return int(os.environ["KS_SERVER_PID"])

    def cmd(pid) -> bytes:
        try:
            return Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            return b""
    if b"jupyter" in cmd(os.getppid()):
        return os.getppid()
    for d in Path("/proc").glob("[0-9]*"):
        if b"jupyter-server" in cmd(d.name) or b"jupyter-notebook" in cmd(d.name):
            return int(d.name)
    raise RuntimeError("no Jupyter server process found")


def _kill(pid: int, wait: float = 30) -> None:
    """SIGTERM, then SIGKILL if the process is still there after `wait` seconds."""
    os.kill(pid, signal.SIGTERM)
    t = time.time()
    while time.time() - t < wait:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.5)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def end_session(dry_run: bool = False) -> None:
    """End the Kaggle session and its GPU hours, whatever state it is in: save() first if
    nothing was saved, report what is and is not in the bucket, then stop the Jupyter
    server. Never refuses. The page then shows an error dialog and "Session Fatal"."""
    with _WRAP:
        if not S["saved"]:
            try:
                save(force=True)
            except Exception:
                log("save failed:\n" + traceback.format_exc())
        try:
            ok = _report()
        except Exception:
            ok = False
            log("report failed:\n" + traceback.format_exc())
        try:
            pid = _server_pid()
        except Exception as e:
            log(f"cannot end the session: {e}. STOP IT BY HAND (the power button)")
            return
        if dry_run:
            log(f"dry run: would stop the Jupyter server (pid {pid})")
            return
        log(("everything is in the bucket" if ok else "NOT everything is in the bucket (above)")
            + f"; ending the session (stopping pid {pid}). Reload the page afterwards")
        sys.stdout.flush()
        time.sleep(0 if os.environ.get("KS_TEST") else 2)    # let the message reach the browser
        try:
            _kill(pid, wait=2 if os.environ.get("KS_TEST") else 30)
        except Exception as e:
            log(f"could not stop pid {pid} ({e}). STOP THE SESSION BY HAND")


def wrap_up(reason: str = "called", dry_run: bool = False) -> None:
    """Stop the queues, save, upload, end the session: one call, safe to call twice (the
    main thread and the watchdog): only the first does anything."""
    if not _WRAP.acquire(blocking=False):
        log(f"wrap-up ({reason}): already running elsewhere")
        return
    try:
        if S["wrapped"]:
            return
        S["wrapped"] = True
        log(f"WRAP-UP ({reason}): stop the queues, save, upload, end the session")
        for step in (stop, lambda: save(force=True)):
            try:
                step()
            except Exception:
                log("wrap-up step failed (going on):\n" + traceback.format_exc())
        end_session(dry_run=dry_run)
    finally:
        _WRAP.release()


# --- the watchdog --------------------------------------------------------------------

def _start_watchdog(deadline: float) -> None:
    """(Re)set the hard deadline, start the watchdog thread once, and (re)start the
    deadman for the new deadline."""
    S["deadline"] = deadline
    S["keep_alive"] = False
    if S["watchdog"] is None or not S["watchdog"].is_alive():
        S["watchdog"] = threading.Thread(target=_watchdog, name="ks-watchdog", daemon=True)
        S["watchdog"].start()
    _start_deadman(deadline + DEADMAN_MIN * 60)
    log(f"watchdog: wrap-up {GRACE_MIN} min after the queues end "
        + ("" if S["jobs"] else f"(or {IDLE_MIN} min after setup with none started) ")
        + f"or at {datetime.fromtimestamp(deadline):%H:%M} at the latest; ks.keep_alive() cancels")


def _watchdog() -> None:
    """Calls wrap_up() when its time comes; if the main thread holds the lock then (a save()
    in progress), it tries again at the next check until the session is wrapped up."""
    ended = None
    while not S["wrapped"] and not S["keep_alive"]:
        try:
            now = time.time()
            if now >= S["deadline"]:
                wrap_up("hard deadline")
            elif S["jobs"]:
                if all(p.poll() is not None for _, p in S["jobs"]):
                    ended = ended or now
                    if now - ended >= GRACE_MIN * 60:
                        wrap_up(f"every queue ended {GRACE_MIN} min ago")
                else:
                    ended = None
            elif S["t0"] and now - S["t0"] >= IDLE_MIN * 60:
                wrap_up(f"no queue started within {IDLE_MIN} min of setup")
        except Exception:
            log("watchdog error:\n" + traceback.format_exc())
            try:
                wrap_up("watchdog error")
            except Exception:
                pass
        if not S["wrapped"]:
            time.sleep(POLL)


def _start_deadman(at: float) -> None:
    """A detached process (outside the kernel) that kills the Jupyter server at `at`."""
    if S["deadman"] is not None and S["deadman"].poll() is None:
        S["deadman"].terminate()
    try:
        pid = _server_pid()
    except (RuntimeError, OSError) as e:
        log(f"no deadman ({e})")
        S["deadman"] = None
        return
    S["deadman"] = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--deadman", str(pid), str(at)],
        stdout=open(WORK / "deadman.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)


def keep_alive() -> None:
    """Switch off the watchdog and the deadman: the session then stays until you end it
    (ks.wrap_up()) or Kaggle's 12 h limit. For an author who is in the session."""
    S["keep_alive"] = True
    if S["deadman"] is not None and S["deadman"].poll() is None:
        S["deadman"].terminate()
    log("KEEP-ALIVE: the session will NOT end itself; call ks.wrap_up() when done")


def _deadman(pid: int, at: float) -> None:
    while time.time() < at:
        time.sleep(min(60, max(0.1, at - time.time())))
    print(f"{datetime.now():%H:%M:%S} deadman: the session outlived its deadline; stopping pid {pid}",
          flush=True)
    try:
        _kill(pid, wait=30)
    except ProcessLookupError:
        pass


if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "--deadman":
    _deadman(int(sys.argv[2]), float(sys.argv[3]))
