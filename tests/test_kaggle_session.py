"""The end of a Kaggle session (scripts/kaggle_session.py): it saves whatever exists and ends
itself in any state (docs/kaggle-next-session.md, after session H). No GPU, no bucket: an
in-memory bucket, and a `sleep` process standing in for the Jupyter server."""

import base64
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_session.py"
pytestmark = pytest.mark.skipif(not __import__("shutil").which("zstd"), reason="needs zstd")


class FakeBlob:
    def __init__(self, bucket, name):
        self.bucket, self.name, self.size, self.md5_hash, self.chunk_size = bucket, name, None, None, None

    def exists(self):
        return self.name in self.bucket.store

    def _put(self, data: bytes):
        if self.bucket.fail:
            raise ConnectionError("fake outage")
        self.bucket.store[self.name] = data

    def upload_from_filename(self, path, timeout=None):
        self._put(Path(path).read_bytes())

    def upload_from_string(self, s):
        self._put(s.encode() if isinstance(s, str) else s)

    def reload(self):
        data = self.bucket.store[self.name]
        self.size, self.md5_hash = len(data), base64.b64encode(hashlib.md5(data).digest()).decode()

    def delete(self):
        del self.bucket.store[self.name]


class FakeBucket:
    name = "fake"

    def __init__(self, fail=False):
        self.store, self.fail = {}, fail

    def blob(self, name):
        return FakeBlob(self, name)

    def get_blob(self, name):
        if name not in self.store:
            return None
        b = FakeBlob(self, name)
        b.reload()
        return b


@pytest.fixture
def ks(tmp_path, monkeypatch):
    """A fresh kaggle_session with temp paths, fast timings, a fake bucket, and a dummy
    server process; the deadman and the server are cleaned up afterwards."""
    work = tmp_path / "work"
    (work / "runs").mkdir(parents=True)
    server = subprocess.Popen(["sleep", "600"])
    monkeypatch.setenv("KS_WORK", str(work))
    monkeypatch.setenv("KS_TMP", str(tmp_path / "tmp"))
    monkeypatch.setenv("KS_INPUT", str(tmp_path / "input"))
    monkeypatch.setenv("KS_SERVER_PID", str(server.pid))
    monkeypatch.setenv("KS_TEST", "1")
    spec = importlib.util.spec_from_file_location(f"ks_{id(tmp_path)}", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    (tmp_path / "tmp").mkdir()
    m.POLL, m.STOP_WAIT, m.GRACE_MIN, m.IDLE_MIN = 0.2, 5, 0.05, 0.1
    m.S.update(tag="_t", bucket=FakeBucket(), t0=time.time())
    m.server = server
    yield m
    m.S["keep_alive"] = True                       # stop the watchdog thread
    if m.S["deadman"] is not None and m.S["deadman"].poll() is None:
        m.S["deadman"].kill()
    if server.poll() is None:
        server.kill()
    for _, p in m.S["jobs"]:
        if m._group_alive(p.pid):
            os.killpg(p.pid, 9)


def _wait(cond, timeout=30):
    t = time.time()
    while time.time() - t < timeout:
        if cond():
            return True
        time.sleep(0.2)
    return False


def _job(ks, script: str):
    p = subprocess.Popen(script, shell=True, cwd=ks.WORK, start_new_session=True,
                         stdout=open(ks.WORK / "gpu0.log", "w"), stderr=subprocess.STDOUT)
    ks.S["jobs"].append((0, p))
    ks.S["started"] = time.time()
    return p


def _archive(ks, name, tmp):
    data = ks.S["bucket"].store[name]
    (tmp / "a.tar.zst").write_bytes(data)
    out = tmp / "unpacked"
    out.mkdir()
    subprocess.run(f"zstd -dc a.tar.zst | tar -xf - -C unpacked", shell=True, cwd=tmp, check=True)
    return out


def test_queues_that_failed_are_saved_and_the_session_ends_by_itself(ks, tmp_path):
    """Session H: both runs diverged, no done.json. Now the watchdog wraps up a few seconds
    (GRACE_MIN) after the queue exits: the failed run's best/ is uploaded, the server stops."""
    _job(ks, "mkdir -p runs/RR-qwen/best && echo w > runs/RR-qwen/best/adapter && "
             "echo '{\"reason\": \"Diverged: 51 non-finite\"}' > runs/RR-qwen/failed.json && "
             "echo log > runs/RR-qwen/train_log.jsonl; exit 1")
    ks._start_watchdog(time.time() + 600)
    assert _wait(lambda: ks.server.poll() is not None), "the session was not ended"
    assert ks.S["wrapped"] and "f1/_t/f1_runs.tar.zst" in ks.S["bucket"].store
    out = _archive(ks, "f1/_t/f1_runs.tar.zst", tmp_path)
    assert (out / "runs/RR-qwen/best/adapter").exists() and (out / "gpu0.log").exists()
    st = json.loads((out / "session.json").read_text())
    assert st["runs"]["RR-qwen"].startswith("failed: Diverged") and st["exit_codes"] == {"0": 1}


def test_the_hard_deadline_kills_running_queues_with_their_children(ks, tmp_path):
    p = _job(ks, "mkdir -p runs/F1-x/best && echo w > runs/F1-x/best/w; sleep 600; true")
    _wait(lambda: (ks.WORK / "runs/F1-x/best/w").exists())
    ks._start_watchdog(time.time() + 1)
    assert _wait(lambda: ks.server.poll() is not None), "the session was not ended"
    assert not ks._group_alive(p.pid), "the sleep under the shell survived"
    out = _archive(ks, "f1/_t/f1_runs.tar.zst", tmp_path)
    assert (out / "runs/F1-x/best/w").exists()
    assert json.loads((out / "session.json").read_text())["runs"]["F1-x"] == "no record, best/ kept"


def test_a_bucket_outage_does_not_keep_the_session_alive(ks, capsys):
    ks.S["bucket"] = FakeBucket(fail=True)
    (ks.RUNS / "RR-a" / "best").mkdir(parents=True)
    (ks.RUNS / "RR-a" / "done.json").write_text("{}")
    ks.wrap_up("test")
    out = capsys.readouterr().out
    assert "upload 3/3" in out and "NOT IN THE BUCKET" in out and "the only copy" in out
    assert _wait(lambda: ks.server.poll() is not None)
    assert (ks.WORK / "f1_runs.tar.zst").exists()          # the local copy stays


def test_no_bucket_still_ends(ks, capsys):
    ks.S["bucket"] = None
    ks.wrap_up("test")
    assert "NOT IN THE BUCKET" in capsys.readouterr().out
    assert _wait(lambda: ks.server.poll() is not None)


def test_wrap_up_from_two_threads_runs_once(ks, monkeypatch):
    calls = {"save": 0, "kill": 0}

    def save(force=False):
        calls["save"] += 1
        time.sleep(0.5)
        ks.S["saved"] = True
    monkeypatch.setattr(ks, "save", save)
    monkeypatch.setattr(ks, "_kill", lambda pid, wait=30: calls.__setitem__("kill", calls["kill"] + 1))
    ts = [threading.Thread(target=ks.wrap_up, args=(f"t{i}",)) for i in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert calls == {"save": 1, "kill": 1}


def test_watchdog_retries_while_the_main_thread_saves(ks, monkeypatch):
    """If the watchdog fires while finish() holds the lock, it must try again, not give up."""
    (ks.RUNS / "RR-a").mkdir()
    (ks.RUNS / "RR-a" / "done.json").write_text("{}")
    real = ks.save

    def slow_save(force=False):
        with ks._WRAP:
            time.sleep(1.5)
            real(force)
    monkeypatch.setattr(ks, "finish", lambda: slow_save())
    th = threading.Thread(target=ks.finish)
    th.start()
    time.sleep(0.1)
    ks._start_watchdog(time.time())                         # due at once
    th.join()
    assert _wait(lambda: ks.server.poll() is not None), "the watchdog gave up"


def test_an_idle_session_ends_when_no_queue_starts(ks):
    ks.S["t0"] = time.time()
    ks._start_watchdog(time.time() + 600)
    assert _wait(lambda: ks.server.poll() is not None, timeout=40)


def test_leftovers_are_not_saved_again_and_archives_are_never_overwritten(ks, tmp_path):
    old = ks.RUNS / "F1-old"
    (old / "best").mkdir(parents=True)
    (old / "done.json").write_text("{}")
    ks.S["before"] = {"F1-old": ks._sizes(old)}
    (ks.RUNS / "RR-new" / "best").mkdir(parents=True)
    (ks.RUNS / "RR-new" / "done.json").write_text("{}")
    ks.save()
    ks.save()
    names = sorted(n for n in ks.S["bucket"].store if n.startswith("f1/_t/"))
    assert len(names) == 2 and names[0].startswith("f1/_t/f1_runs-") and "f1/_t/f1_runs.tar.zst" in names
    out = _archive(ks, "f1/_t/f1_runs.tar.zst", tmp_path)
    assert (out / "runs/RR-new").exists() and not (out / "runs/F1-old").exists()


def test_save_refuses_while_queues_run_unless_forced(ks):
    p = _job(ks, "sleep 600; true")
    ks.save()
    assert not ks.S["saved"]
    os.killpg(p.pid, 9)


def test_the_deadman_kills_the_server_at_its_time(ks):
    dm = subprocess.Popen([sys.executable, str(SCRIPT), "--deadman", str(ks.server.pid), str(time.time() + 1)])
    assert _wait(lambda: ks.server.poll() is not None, timeout=15)
    dm.wait(timeout=40)


def test_queue_minutes_follow_max_minutes(ks):
    assert ks._queue_minutes(["--run RR@qwen --max-minutes 270"]) == 290
    assert ks._queue_minutes(["--run A,B --max-minutes 100", "--run C"]) == 2 * 120 + 620


def test_reranker_presets_go_to_train_rerank(ks):
    assert ks._script("--run GLY@sb,GLY@sb-img --max-minutes 60") == ks.RERANK
    assert ks._script("--run RR@mini-soft-gly,SET@large") == ks.RERANK
    assert ks._script("--run F1@all-large") == ks.TRAIN
    with pytest.raises(AssertionError):
        ks._script("--run GLY@sb,F1@all")


@pytest.mark.parametrize("files,ok", [(["config.json", "icon_matrix.npz"], True),
                                      (["glyph.json", "text_delta.pt", "glyph_vectors.npz"], True),
                                      (["glyph.json"], False)])
def test_get_model_takes_f1_checkpoints_and_glyph_runs(ks, tmp_path, files, ok):
    src = tmp_path / "src" / "X-run"
    src.mkdir(parents=True)
    for f in files:
        (src / f).write_text("x")
    tar = tmp_path / "x.tar.zst"
    subprocess.run(f"tar -cf - -C '{src.parent}' X-run | zstd -q -o '{tar}'", shell=True, check=True)
    ks.S["bucket"].store["f1/models/X-run.tar.zst"] = tar.read_bytes()
    FakeBlob.download_to_filename = lambda self, p, timeout=None: Path(p).write_bytes(self.bucket.store[self.name])
    if ok:
        ks.get_model("X-run")
        assert (ks.MODELS / "X-run" / files[0]).exists()
    else:
        with pytest.raises(AssertionError):
            ks.get_model("X-run")
