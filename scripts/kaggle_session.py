"""Helpers for an F1 training session on Kaggle, so the notebook's cells stay short.

Shipped in the data tarball beside train_f1.py (scripts/f1_data.py `pack`). A session is:

    import sys; from pathlib import Path
    sys.path.insert(0, str(next(Path("/kaggle/input").rglob("kaggle_session.py")).parent))
    import kaggle_session as ks
    ks.setup("6c-D1")                      # checks; connects the bucket if the secret is attached
    ks.restore("F1-all-large-para-all3k-vkd2")   # only for a resume
    ks.get_model("F1-all-large-para-all3k-vkd2")  # a first stage for train_rerank.py (round 7)
    ks.run({0: ["--run A --max-minutes 660 --state-at pause"], 1: ["--run B,C"]})
    ks.finish()                            # package, upload to the bucket, print the Mac command
    ks.end_session()                       # optional: check the uploads, then end the session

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

end_session() stops the Jupyter server (the kernel's parent), which ends the Kaggle session
and its GPU hours; the browser then shows an error dialog and "Session Fatal" (reload the
page). It runs only after finish() has uploaded and verified everything.

KS_INPUT, KS_WORK, KS_TMP override the Kaggle paths (tests on the Mac). Stdlib only, plus
google-cloud-storage for the bucket (preinstalled on Kaggle).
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
import time
from datetime import datetime
from pathlib import Path

INPUT = Path(os.environ.get("KS_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("KS_WORK", "/kaggle/working"))
TMP = Path(os.environ.get("KS_TMP", "/tmp/ks"))      # the VM's disk: not saved, not capped
RUNS = WORK / "runs"
DATA_DIR = Path(__file__).resolve().parent
TRAIN = DATA_DIR / "train_f1.py"
RERANK = DATA_DIR / "train_rerank.py"
RERANK_PRESETS = ("RR@", "SET@", "PW@")
MODELS = TMP / "models"                              # first-stage checkpoints (get_model)
SECRET = "GCS_KEY"
ARCHIVE = "f1_runs.tar.zst"

S = {"tag": None, "old": set(), "bucket": None, "jobs": [], "restored": set(),
     "uploaded": {}, "finished": False}


def log(msg: str) -> None:
    print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)


def sh(cmd: str, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=True, check=True, **kw)


def free_gb(path: Path = WORK) -> float:
    return shutil.disk_usage(path).free / 1e9


# --- setup ---------------------------------------------------------------------------

def setup(tag: str, vlm_sets: dict = None, min_free_gb: float = 15, bucket: bool = True) -> None:
    """Check the data and the machine, and connect the bucket. `tag` names this session's
    folder in the bucket (f1/<tag>/). Stops at once on anything wrong, before any GPU work."""
    S["tag"] = tag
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

def run(queues: dict, every: int = 600) -> list:
    """One queue per GPU: {gpu: [train_f1.py args, ...]}, run one after another (a failed
    entry does not stop the next). Logs in /kaggle/working/gpu<n>.log; their last lines are
    printed here at 5 minutes and then every `every` seconds."""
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
        S["jobs"].append((gpu, subprocess.Popen(cmd, shell=True, env=env, stdout=open(logf, "w"),
                                                stderr=subprocess.STDOUT)))
        log(f"GPU {gpu}: {len(entries)} command(s) -> {logf.name}")
    return watch(every, first=300)


def _script(entry: str) -> Path:
    """train_rerank.py for an entry whose --run names are all RR@ / SET@ / PW@ presets,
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


def get_model(name: str) -> None:
    """A finished checkpoint (e.g. a first stage for train_rerank.py) from the bucket's
    f1/models/<name>.tar.zst into TMP/models/<name>, once per session."""
    d = MODELS / name
    if (d / "config.json").exists():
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
    assert (d / "config.json").exists() and (d / "icon_matrix.npz").exists(), f"{d}: incomplete checkpoint"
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
        while any(p.poll() is None for _, p in S["jobs"]):
            t = time.time()
            while time.time() - t < wait and any(p.poll() is None for _, p in S["jobs"]):
                time.sleep(10)
            wait = every
            tail()
    except KeyboardInterrupt:
        log("stopped watching; training goes on. ks.watch() to wait again, ks.stop() to end it")
        return []
    codes = [p.returncode for _, p in S["jobs"]]
    log(f"all queues ended; exit codes {codes}")
    tail(4)
    return codes


def stop() -> None:
    for _, p in S["jobs"]:
        if p.poll() is None:
            p.terminate()
    log("queues terminated (a run without a pause state loses its progress)")


# --- the end -------------------------------------------------------------------------

def finish() -> None:
    """Package the runs finished in this session (best/, done.json, train_log) with the
    teacher scores and logs into /kaggle/working/f1_runs.tar.zst; upload it and every paused
    run's directory to the bucket; drop the bucket's copies of runs that have now finished."""
    assert not any(p.poll() is None for _, p in S["jobs"]), "queues still running: wait or ks.stop()"
    new = sorted(p.parent.name for p in RUNS.glob("*/done.json") if p.parent.name not in S["old"])
    items = [f"runs/{n}" for n in new] + [i for i in ("runs/teacher", "runs/vectors", "gpu0.log", "gpu1.log")
                                          if (WORK / i).exists()]
    log(f"finished this session: {new}")
    paused = _paused()
    if not new and not paused:
        # e.g. finish() rerun after persistence brought back an earlier session's runs:
        # an archive of logs only would overwrite this tag's real one if not yet fetched
        log("nothing new and nothing paused: not packaging or uploading anything")
        return
    arch = WORK / ARCHIVE
    sh(f"tar -cf - --exclude='*/last/*' {' '.join(items)} | zstd -3 -T0 -q -f -o {ARCHIVE}", cwd=WORK)
    log(f"{arch} {arch.stat().st_size / 1e9:.2f} GB")
    b = S["bucket"]
    if b is None:
        log(f"no bucket: download {ARCHIVE} from the notebook's Output pane now"
            + (f"; paused runs {paused} survive only in /kaggle/working (persistence)" if paused else ""))
        return
    _upload(arch, f"f1/{S['tag']}/{ARCHIVE}")
    for name in paused:
        d = RUNS / name
        tar = TMP / f"{name}.tar.zst"
        sh(f"tar -cf - -C '{RUNS}' '{name}' | zstd -1 -T0 -q -f -o '{tar}'")
        _upload(tar, f"f1/paused/{name}.tar.zst")
        b.blob(f"f1/paused/{name}.json").upload_from_string(json.dumps(_sizes(d)))
        tar.unlink()
    for name in new:
        for ext in ("tar.zst", "json"):
            blob = b.blob(f"f1/paused/{name}.{ext}")
            if blob.exists():
                blob.delete()
                log(f"deleted gs://{b.name}/f1/paused/{name}.{ext} (the run has finished)")
    S["finished"] = True
    log(f"DONE. On the Mac: .venv/bin/python scripts/f1_bucket.py fetch {S['tag']}")
    if paused:
        log(f"paused, resumable next session: {paused}")


def _server_pid() -> int:
    """The Jupyter server's PID: the kernel's parent on Kaggle, else any jupyter-server."""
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


def end_session(dry_run: bool = False) -> None:
    """End the Kaggle session (and its GPU hours) once finish() has uploaded everything:
    re-checks every upload in the bucket, then stops the Jupyter server. The page then
    shows an error dialog and "Session Fatal"; reload it. Refuses (and leaves the session
    running) if anything is missing."""
    assert S["finished"], "finish() has not completed with the bucket: NOT ending the session"
    assert not any(p.poll() is None for _, p in S["jobs"]), "queues still running: NOT ending"
    b = S["bucket"]
    for name, size in S["uploaded"].items():
        blob = b.get_blob(name)
        assert blob is not None and blob.size == size, (
            f"gs://{b.name}/{name} missing or changed: NOT ending the session")
        log(f"in the bucket: {name} ({size / 1e9:.2f} GB)")
    if dry_run:
        try:
            log(f"dry run: would stop the Jupyter server (pid {_server_pid()})")
        except (RuntimeError, OSError) as e:             # not on Kaggle (the Mac has no /proc)
            log(f"dry run: checks passed; {e}")
        return
    pid = _server_pid()
    log(f"all uploads are in the bucket; ending the session (stopping pid {pid}). "
        "Reload the page afterwards; check View Active Events once that it is gone")
    sys.stdout.flush()
    time.sleep(2)                                        # let the message reach the browser
    os.kill(pid, signal.SIGTERM)
