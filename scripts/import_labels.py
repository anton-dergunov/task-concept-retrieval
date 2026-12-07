#!/usr/bin/env python3
"""Pull the icon-ranking labels from goldset and write them into the repo in the labeller's
record shape (labeller/README.md "Label format").

goldset's full event log is copied to data/private/goldset/ (gitignored: search queries may
quote private tasks), then converted (tcr/goldset.py) and split by dataset: public datasets
to data/labels/<dataset>.jsonl (committed), private ones to data/private/labels/. Events are
written in decision-time order, so "the latest record per task wins" still holds for readers.

The icon review (data/labels/icon_curation.jsonl, finished in October 2026 on the old
labeller) is not in goldset; its levels are printed against the v1 descriptions'
`discard` and `icon_usefulness`.

Run: python scripts/import_labels.py [--from DIR] [--out DIR]
     (GOLDSET=<path to goldset>/bin/goldset, or goldset on PATH)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tcr import config  # noqa: E402
from tcr.data import CURATION_LABELS, glyph_hashes, icon_labels, load_icons  # noqa: E402
from tcr.datasets import DATASETS, read_jsonl  # noqa: E402
from tcr.goldset import TASK_ID, event_to_legacy  # noqa: E402

PULLED = config.PRIVATE_DIR / "goldset"
BUNDLE = ROOT / "labeller" / "bundle"


def pull(to: Path) -> None:
    gs = os.environ.get("GOLDSET") or shutil.which("goldset")
    if not gs:
        sys.exit("goldset is not found: set GOLDSET to the path of goldset's bin/goldset, "
                 "or put that directory on PATH.")
    subprocess.run([gs, "pull", TASK_ID, "--to", str(to)], check=True)


def when(ev: dict) -> float:
    s = (ev.get("cts") or ev.get("ts") or "").replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return 0.0


def convert(log: Path, out_root: Path) -> None:
    rows = {}                                   # task_id -> (dataset, bundle row)
    for p in sorted((BUNDLE / "tasks").glob("*.jsonl")):
        for r in read_jsonl(p):
            rows[r["id"]] = (p.stem, r)
    events = [e for e in read_jsonl(log) if isinstance(e, dict) and e.get("item")]
    # Latest decision wins by device time (goldset's rule); ties keep the log's order.
    events = [e for _, e in sorted(enumerate(events), key=lambda x: (when(x[1]), x[0]))]
    per: dict = {}
    unknown = 0
    for ev in events:
        if ev["item"] not in rows:
            unknown += 1
            continue
        key, row = rows[ev["item"]]
        per.setdefault(key, []).append(event_to_legacy(ev, row))
    if unknown:
        print(f"{unknown} events for tasks not in the bundle were left out")
    for key, recs in per.items():
        ds = DATASETS[key]
        base = out_root / ("data/private" if ds.private else "data")
        dest = base / "labels" / f"{key}.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "w", encoding="utf-8") as f:
            for rec in recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        latest = {}
        for rec in recs:
            latest[rec["task_id"]] = rec["status"]
        done = sum(1 for s in latest.values() if s in ("labelled", "none"))
        print(f"{key}: {len(recs)} events, {done} tasks answered -> {dest}")


def curation_audit() -> None:
    """Human levels against the v1 descriptions' `discard` and `icon_usefulness`, one
    count per distinct glyph."""
    hashes = glyph_hashes()
    human = {hashes.get(n): lab for n, lab in icon_labels().items()}
    kept_by_model = {hashes[ic.name] for ic in load_icons(version="v1")}
    cols = ("discard", "≤6", "7", "≥8")
    rows = CURATION_LABELS + ("unlabelled",)
    cell = {(r, c): 0 for r in rows for c in cols}
    for ic in load_icons(include_discarded=True, version="v1"):
        g, u = hashes[ic.name], round(ic.usefulness * 10)
        col = "discard" if g not in kept_by_model else "≤6" if u <= 6 else "7" if u == 7 else "≥8"
        cell[(human.get(g, "unlabelled"), col)] += 1
    total = sum(cell.values())
    done = total - sum(cell[("unlabelled", c)] for c in cols)
    print(f"icon review: labelled by hand: {done} of {total} glyphs")
    print(f"  {'':12}" + "".join(f"{c:>9}" for c in cols) + "   (v1: discard, else icon_usefulness)")
    for r in rows:
        print(f"  {r:12}" + "".join(f"{cell[(r, c)]:9d}" for c in cols))
    # The model's discard as a predictor of a human reject, over the labelled glyphs.
    both = cell[("reject", "discard")]
    rejected = sum(cell[("reject", c)] for c in cols)
    discarded = sum(cell[(r, "discard")] for r in CURATION_LABELS)
    if rejected and discarded:
        print(f"  model discard vs. human reject: precision {both / discarded:.2f}, "
              f"recall {both / rejected:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from", dest="src", type=Path,
                    help="convert an already pulled folder instead of pulling")
    ap.add_argument("--out", type=Path, default=ROOT, help="write data/… under this root (default: the repo)")
    args = ap.parse_args()
    src = args.src or PULLED
    if not args.src:
        src.mkdir(parents=True, exist_ok=True)
        pull(src)
    log = src / f"{TASK_ID}.jsonl"
    if not log.exists():
        sys.exit(f"no labels at {log}")
    convert(log, args.out)
    if config.CURATION_PATH.exists():
        curation_audit()


if __name__ == "__main__":
    main()
