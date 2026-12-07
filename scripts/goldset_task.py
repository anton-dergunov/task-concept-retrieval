#!/usr/bin/env python3
"""The icon-ranking labelling task in goldset, the author's labelling server and tablet app.

    export GOLDSET=<path to goldset>/bin/goldset      # or put goldset's bin/ on PATH
    python scripts/goldset_task.py build     # write the task folder
    python scripts/goldset_task.py push      # build, then publish (labels on the server are never touched)
    python scripts/goldset_task.py migrate   # once: the old labeller's logs -> goldset's log
    python scripts/import_labels.py          # pull the labels back into data/labels/ (labeller/README.md)

`build` reads the bundle that scripts/build_label_bundle.py writes (labeller/bundle/: tasks,
grids, icons, search index) and writes labeller/goldset/tcr-icon-ranking/ (gitignored: it holds
the private tasks, which go to the server only):

  task.json            order "file": each dataset in the old labeller's order, one after another
  items.jsonl          {id, dataset, detail}; small, since goldset keeps it on the device
  data/t/<id>-<digest>.json   {title, body, parents, lang, alts, icons, more, grid}
  data/icons/<name>.png       symlinks into the bundle (push copies what they point at)
  search_index.json    symlink; read by plugin.py, never served (it is outside data/)
  ui/index.html, plugin.py    copied from labeller/goldset_ui/

`migrate` converts the old labeller's event logs (labeller/labels/<dataset>.jsonl) and sends
them through goldset's label API with their original times; it refuses to run twice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tcr.goldset import TASK_ID, grid_digest, labelling_order, legacy_to_event  # noqa: E402

BUNDLE = ROOT / "labeller" / "bundle"
UI = ROOT / "labeller" / "goldset_ui"
TASK = ROOT / "labeller" / "goldset" / TASK_ID
LEGACY = ROOT / "labeller" / "labels"
MAX_ITEMS_BYTES = 1_000_000


def goldset() -> str:
    found = os.environ.get("GOLDSET") or shutil.which("goldset")
    if not found:
        sys.exit("goldset is not found: set GOLDSET to the path of goldset's bin/goldset, "
                 "or put that directory on PATH.")
    return found


def read_jsonl(path: Path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _link(path: Path, target: Path) -> None:
    target = target.resolve()
    if path.is_symlink() and Path(os.readlink(path)) == target:
        return
    if path.exists() or path.is_symlink():
        path.unlink()
    path.symlink_to(target)


def _write_if_changed(path: Path, text: str) -> None:
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def datasets() -> list:
    return json.loads((BUNDLE / "datasets.json").read_text(encoding="utf-8"))


def bundle_rows() -> dict:
    """{dataset: {task_id: bundle row}}."""
    return {d["key"]: {r["id"]: r for r in read_jsonl(BUNDLE / "tasks" / f"{d['key']}.jsonl")}
            for d in datasets()}


def build() -> None:
    dsets = datasets()
    rows = bundle_rows()
    data = TASK / "data"
    (data / "t").mkdir(parents=True, exist_ok=True)
    (data / "icons").mkdir(exist_ok=True)
    (TASK / "ui").mkdir(exist_ok=True)
    wanted: set = set()
    items = []
    for d in dsets:
        key = d["key"]
        order = labelling_order(list(rows[key]))
        for tid in order:
            r = rows[key][tid]
            detail = {"title": r["title"], "body": r.get("body", ""), "parents": r.get("parents") or [],
                      "lang": r.get("lang", "en"), "alts": r.get("alts", []), "icons": r["icons"],
                      "more": r.get("more", []), "grid": grid_digest(r)}
            text = json.dumps(detail, ensure_ascii=False, separators=(",", ":"))
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
            rel = f"data/t/{tid}-{digest}.json"
            _write_if_changed(TASK / rel, text)
            wanted.add(TASK / rel)
            items.append({"id": tid, "dataset": key, "detail": rel})
    icons = sorted({n for ds in rows.values() for r in ds.values() for n in r["icons"] + r.get("more", [])})
    missing = [n for n in icons if not (BUNDLE / "icons" / f"{n}.png").exists()]
    if missing:
        sys.exit(f"{len(missing)} grid icons have no PNG in the bundle, e.g. {missing[:3]}")
    # Every bundle icon, not only grid ones: search can show any of them.
    for p in sorted((BUNDLE / "icons").glob("*.png")):
        dest = data / "icons" / p.name
        _link(dest, p)
        wanted.add(dest)
    for path in sorted(data.rglob("*"), reverse=True):   # leftovers of an earlier build
        if (path.is_symlink() or path.is_file()) and path not in wanted:
            path.unlink()
    _link(TASK / "search_index.json", BUNDLE / "search_index.json")
    shutil.copy(UI / "plugin.py", TASK / "plugin.py")
    for page in UI.iterdir():
        if page.is_file() and page.name != "plugin.py":
            shutil.copy(page, TASK / "ui" / page.name)
    _write_if_changed(TASK / "task.json", json.dumps({
        "id": TASK_ID,
        "title": "Task icons",
        "description": "Rank the icons that convey each task at a glance, or say that none fits.",
        "source_repo": "task-concept-retrieval",
        "state": "active",
        "order": "file",
        "progress_by": "dataset",
        "datasets": [{"key": d["key"], "display": d["display"]} for d in dsets],
        "created": "2026-12-07",
    }, ensure_ascii=False, indent=1) + "\n")
    text = "".join(json.dumps(it, ensure_ascii=False, separators=(",", ":")) + "\n" for it in items)
    if len(text.encode("utf-8")) > MAX_ITEMS_BYTES:
        sys.exit(f"items.jsonl would be {len(text) // 1024} KB; goldset keeps it on the device, keep it under 1 MB")
    _write_if_changed(TASK / "items.jsonl", text)
    per = Counter(it["dataset"] for it in items)
    print(f"{len(items)} tasks ({', '.join(f'{k} {n}' for k, n in per.items())}), {len(icons)} grid icons "
          f"-> {TASK} (items.jsonl {len(text.encode('utf-8')) // 1024} KB)")


def _config() -> dict:
    """GOLDSET_URL and the token, as goldset's own CLI reads them (its .goldset-deploy)."""
    gs = Path(goldset()).resolve().parent.parent
    cfg = {}
    prof = gs / ".goldset-deploy"
    if prof.exists():
        for line in prof.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip().strip('"').strip("'")
    cfg.update({k: v for k, v in os.environ.items() if k.startswith("GOLDSET_") and v})
    if cfg.get("GOLDSET_TARGET", "local") == "local":
        cfg["GOLDSET_URL"] = os.environ.get("GOLDSET_URL") or f"http://127.0.0.1:{cfg.get('GOLDSET_PORT', '27710')}/"
    return cfg


def _api(cfg: dict, path: str, body=None):
    url = cfg["GOLDSET_URL"].rstrip("/") + path
    headers = {"Content-Type": "application/json"}
    if cfg.get("GOLDSET_TOKEN"):
        headers["Cookie"] = "gt=" + cfg["GOLDSET_TOKEN"]
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def migrate() -> None:
    cfg = _config()
    latest = _api(cfg, f"/api/t/{TASK_ID}/labels")
    if any((ev.get("value") or {}).get("legacy") for ev in latest.values()):
        sys.exit("The server already has migrated labels; not sending them again.")
    keys = [d["key"] for d in datasets()]
    events = []
    for key in keys:
        path = LEGACY / f"{key}.jsonl"
        if path.exists():
            recs = read_jsonl(path)
            events += [legacy_to_event(r) for r in recs]
            print(f"{key}: {len(recs)} old events")
    sent = 0
    for i in range(0, len(events), 50):           # ~7 KB each; the server caps a body at 1 MB
        out = _api(cfg, f"/api/t/{TASK_ID}/label", {"client": "labeller-v1", "events": events[i:i + 50]})
        if out.get("rejected"):
            sys.exit(f"the server rejected events for unknown items: {out['rejected'][:5]}")
        sent += out["accepted"]
    prog = out["progress"] if events else _api(cfg, f"/api/t/{TASK_ID}/items?limit=0")["progress"]
    print(f"sent {sent} events; done per dataset: "
          + ", ".join(f"{k} {v['labelled']}/{v['total']}" for k, v in prog.get("by", {}).items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["build", "push", "migrate"])
    args = ap.parse_args()
    if args.command == "migrate":
        return migrate()
    build()
    if args.command == "push":
        subprocess.run([goldset(), "push", str(TASK)], check=True)


if __name__ == "__main__":
    main()
