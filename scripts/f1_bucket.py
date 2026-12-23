"""Kaggle run archives through the pinned project's bucket (docs/f1-kaggle-run.md "The bucket").

    python scripts/f1_bucket.py setup            # once per project: service account, key, rules, self-test
    python scripts/f1_bucket.py fetch <tag>      # download f1/<tag>/f1_runs.tar.zst, import, delete it
    python scripts/f1_bucket.py test             # the notebook's upload and restore, with the key (~1 min)
    python scripts/f1_bucket.py ls               # what is in gs://<bucket>/f1/
    python scripts/f1_bucket.py put-model <run>  # .cache/models/<run> -> f1/models/<run>.tar.zst (ks.get_model)

Everything runs as the account and project pinned in .env (tcr/gcp.py), in its bucket
gs://<project>-tcr-batch, under f1/ only. The Kaggle notebook writes there with a service
account, `kaggle-f1`, whose one right is storage.objectAdmin on objects under f1/ of that
bucket (an IAM condition): its key, stored as a Kaggle secret, can neither read the
Vertex batch files beside them nor touch anything else in the project. A lifecycle rule
deletes f1/ objects after 21 days, so a forgotten upload costs nothing for long.

Cost: storage is ~$0.02 per GB-month; a download to the Mac is internet egress, ~$0.12 per
GB (a 2.5 GB archive ~$0.30). Uploads from Kaggle are free.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from tcr import gcp  # noqa: E402
from tcr.vertex_batch import ensure_bucket, gcloud  # noqa: E402

SA_NAME = "kaggle-f1"
PREFIX = "f1/"
LIFECYCLE_DAYS = 21


def key_path(project: str) -> Path:
    return Path.home() / ".gcloud-adc" / f"{SA_NAME}-{project}.json"


def setup() -> None:
    pin = gcp.verify()
    project, bucket = pin.project, pin.bucket
    sa = f"{SA_NAME}@{project}.iam.gserviceaccount.com"
    print(f"project {project}, bucket gs://{bucket}, service account {sa}")

    ensure_bucket(bucket)
    gcloud("services", "enable", "iam.googleapis.com")
    if gcloud("iam", "service-accounts", "describe", sa, check=False).returncode != 0:
        gcloud("iam", "service-accounts", "create", SA_NAME,
               "--display-name=Kaggle F1 run archives (bucket prefix f1/ only)")
        print("created", sa)
    else:
        print("exists:", sa)

    cond = (f'expression=resource.name.startsWith("projects/_/buckets/{bucket}/objects/{PREFIX}"),'
            f"title=f1-prefix-only")
    gcloud("storage", "buckets", "add-iam-policy-binding", f"gs://{bucket}",
           f"--member=serviceAccount:{sa}", "--role=roles/storage.objectAdmin", f"--condition={cond}")
    print(f"granted objectAdmin on gs://{bucket}/{PREFIX}* only")

    desc = json.loads(gcloud("storage", "buckets", "describe", f"gs://{bucket}", "--format=json").stdout)
    other = [k for k in desc if "lifecycle" in k.lower() and k != "lifecycle_config"]
    if other:                                  # never overwrite rules this code cannot read
        sys.exit(f"unexpected lifecycle fields {other} in the bucket's description; set the rule by hand")
    rules = (desc.get("lifecycle_config") or {}).get("rule", [])
    ours = {"action": {"type": "Delete"}, "condition": {"age": LIFECYCLE_DAYS, "matchesPrefix": [PREFIX]}}
    if ours not in rules:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"rule": rules + [ours]}, f)
        gcloud("storage", "buckets", "update", f"gs://{bucket}", f"--lifecycle-file={f.name}")
        os.unlink(f.name)
        print(f"lifecycle: {PREFIX} objects are deleted after {LIFECYCLE_DAYS} days "
              f"({len(rules)} earlier rule(s) kept)")

    kp = key_path(project)
    if not kp.exists():
        kp.parent.mkdir(parents=True, exist_ok=True)
        gcloud("iam", "service-accounts", "keys", "create", str(kp), f"--iam-account={sa}")
        kp.chmod(0o600)
        print("new key:", kp)
    else:
        print("key exists:", kp)

    # The same calls the notebook makes (kaggle_session.py), with the same key.
    from kaggle_session import bucket_from_key, check_bucket
    b = bucket_from_key(json.loads(kp.read_text()))
    for attempt in range(13):                  # IAM changes take up to a few minutes
        try:
            check_bucket(b, "f1/_setup")
            break
        except Exception as e:
            if attempt == 12:
                raise
            print(f"  key not accepted yet ({type(e).__name__}); retrying in 15 s")
            time.sleep(15)
    print("self-test: the key writes, reads and deletes under f1/")
    try:
        b.blob("_kaggle_f1_outside_check").upload_from_string("x")
        b.blob("_kaggle_f1_outside_check").delete()
        sys.exit("WARNING: the key could also write outside f1/: the IAM condition is not in force")
    except Exception as e:
        if "403" not in str(e) and "Forbidden" not in type(e).__name__:
            raise
        print("self-test: the key is refused outside f1/ (as it should be)")
    print(f"\nNext: copy the key to the clipboard with\n  pbcopy < {kp}\n"
          f"and paste it into the Kaggle secret {'GCS_KEY'} (docs/f1-kaggle-run.md \"The bucket\").")


def selftest() -> None:
    """kaggle_session.finish(), restore() and end_session(dry_run=True) against the bucket
    with the Kaggle key, on a fake finished run, a fake failed run (failed.json, no done.json)
    and a fake paused run of a few MB: the notebook's code path, minus GPUs."""
    import io
    import shutil
    import tarfile
    import kaggle_session as ks
    from kaggle_session import bucket_from_key
    pin = gcp.verify()
    kp = key_path(pin.project)
    b = bucket_from_key(json.loads(kp.read_text()))
    tmp = Path(tempfile.mkdtemp(prefix="ks_test_"))
    ks.WORK, ks.RUNS, ks.TMP = tmp / "work", tmp / "work" / "runs", tmp / "tmp"
    ks.TMP.mkdir(parents=True)
    paused, done = ks.RUNS / "_test-paused", ks.RUNS / "_test-done"
    for d in (paused / "last", paused / "best", done / "best"):
        d.mkdir(parents=True)
    (paused / "last" / "state.pt").write_bytes(os.urandom(5_000_000))
    (paused / "best" / "model.safetensors").write_bytes(os.urandom(2_000_000))
    (paused / "train_log.jsonl").write_text("{}\n")
    (done / "best" / "model.safetensors").write_bytes(os.urandom(1_000_000))
    (done / "done.json").write_text("{}")
    (done / "train_log.jsonl").write_text("{}\n")
    failed = ks.RUNS / "_test-failed"                # a diverged run: best/ and failed.json only
    (failed / "best").mkdir(parents=True)
    (failed / "best" / "adapter.safetensors").write_bytes(os.urandom(500_000))
    (failed / "failed.json").write_text('{"reason": "Diverged: test"}')
    os.environ["KS_SERVER_PID"] = "999999999"         # end_session(dry_run=True) only names it
    ks.S.update(tag="_test", bucket=b, old=set(), jobs=[], restored=set(), uploaded={},
                failed_uploads={}, finished=False, saved=False, before={}, archives=[])
    names = []
    try:
        ks.finish()                                # uploads with an MD5 check, failed run included
        names = list(ks.S["archives"])
        ks.end_session(dry_run=True)
        assert ks.S["uploaded"], "nothing was uploaded"
        raw = subprocess.run(["zstd", "-dc", str(ks.WORK / Path(names[0]).name)],
                             capture_output=True, check=True).stdout
        members = [m.name for m in tarfile.open(fileobj=io.BytesIO(raw))]
        assert any("_test-failed/best" in m for m in members), "the failed run is not in the archive"
        print("self-test: a failed run (no done.json) is saved; end_session does not refuse")
        want = ks._sizes(paused)
        shutil.rmtree(paused)
        ks.restore("_test-paused")                 # from the bucket
        assert ks._sizes(paused) == want, "restored files differ"
        ks.restore("_test-paused")                 # now from /kaggle/working, checked against the record
        ks.S.update(saved=False)
        ks.finish()                                # a second save in the same tag
        names = list(ks.S["archives"])
        assert len(names) == 2 and names[0] != names[1], f"archives overwrote each other: {names}"
        assert all(b.blob(n).exists() for n in names)
        print("self-test passed: archive upload (a failed run included), paused-run upload, both "
              "restore paths, end_session without refusal, and a second save that does not overwrite")
    finally:
        for name in names + ["f1/paused/_test-paused.tar.zst", "f1/paused/_test-paused.json"]:
            if b.blob(name).exists():
                b.blob(name).delete()
        shutil.rmtree(tmp, ignore_errors=True)


def fetch(tag: str, keep: bool, do_import: bool) -> None:
    """Every archive of the session (f1_runs.tar.zst, and f1_runs-<HHMMSS>.tar.zst when the
    session saved more than once) to ~/Downloads, the first save first, each imported in turn."""
    pin = gcp.verify()
    prefix = gcp.check_gs(f"gs://{pin.bucket}/{PREFIX}{tag}/")
    r = gcloud("storage", "ls", f"{prefix}f1_runs*.tar.zst", check=False)
    srcs = [l.strip() for l in r.stdout.splitlines() if l.strip().endswith(".tar.zst")]
    if not srcs:
        sys.exit(f"no archives under {prefix} ({(r.stderr or '').strip()})")
    srcs.sort(key=lambda u: (u.rsplit("/", 1)[-1] != "f1_runs.tar.zst", u))
    for src in srcs:
        dst = Path.home() / "Downloads" / src.rsplit("/", 1)[-1].replace("f1_runs", f"f1_runs-{tag}", 1)
        print(f"{src} -> {dst}")
        subprocess.run(["gcloud", "storage", "cp", src, str(dst), *gcp.gcloud_flags()], check=True)
        if do_import:
            subprocess.run([sys.executable, str(ROOT / "scripts" / "f1_data.py"), "import", str(dst)],
                           check=True)
        if not keep:
            gcloud("storage", "rm", src)
            print("deleted", src, "(the local copy stays:", dst, ")")


def put_model(run: str) -> None:
    """Upload a finished checkpoint (.cache/models/<run>: an F1 run's config, weights, tokenizer
    and icon_matrix.npz, or a GLY run's glyph.json, text_delta.pt and glyph_vectors.npz) as f1/models/<run>.tar.zst, which a session pulls with ks.get_model;
    the lifecycle rule deletes it after LIFECYCLE_DAYS days."""
    pin = gcp.verify()
    src = ROOT / ".cache" / "models" / run
    if not any(all((src / f).exists() for f in fs) for fs in (
            ("config.json", "icon_matrix.npz"), ("glyph.json", "text_delta.pt", "glyph_vectors.npz"))):
        sys.exit(f"{src}: no F1 checkpoint (config.json, icon_matrix.npz) or GLY run (glyph.json, ...)")
    dst = gcp.check_gs(f"gs://{pin.bucket}/{PREFIX}models/{run}.tar.zst")
    with tempfile.TemporaryDirectory() as tmp:
        tar = Path(tmp) / f"{run}.tar.zst"
        t = time.time()
        subprocess.run(f"tar -cf - -C '{src.parent}' '{run}' | zstd -3 -T2 -q -o '{tar}'", shell=True, check=True)
        print(f"{run}: {tar.stat().st_size / 1e9:.2f} GB packed in {time.time() - t:.0f} s")
        subprocess.run(["gcloud", "storage", "cp", str(tar), dst, *gcp.gcloud_flags()], check=True)
    print(f"-> {dst}")


def ls() -> None:
    pin = gcp.verify()
    r = gcloud("storage", "ls", "-l", "-r", f"gs://{pin.bucket}/{PREFIX}", check=False)
    print(r.stdout or r.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["setup", "test", "fetch", "ls", "put-model"])
    ap.add_argument("tag", nargs="?", help="fetch: the session tag given to ks.setup(); put-model: the run")
    ap.add_argument("--keep", action="store_true", help="fetch: leave the archive in the bucket")
    ap.add_argument("--no-import", action="store_true", help="fetch: download only")
    a = ap.parse_args()
    if a.cmd == "setup":
        setup()
    elif a.cmd == "test":
        selftest()
    elif a.cmd == "fetch":
        if not a.tag:
            ap.error("fetch needs the session tag")
        fetch(a.tag, a.keep, not a.no_import)
    elif a.cmd == "put-model":
        if not a.tag:
            ap.error("put-model needs the run name, e.g. F1-all-large-para-all3k-vkd2")
        put_model(a.tag)
    else:
        ls()


if __name__ == "__main__":
    main()
