"""The icon-ranking labelling task in goldset (labeller/README.md): its id, labelling order,
and the conversion between goldset label events and the labeller's own record shape.

Standard library only. The record shape (`task_id`, `status`, `ranking`, `shown`, `prov`, …)
is what data/labels/ and data/private/labels/ hold and what the rest of the repo reads; goldset
events are converted back to it on import (scripts/import_labels.py), so nothing downstream
depends on goldset.

goldset event  {item, status, value, cts, ts, client, ms}
  status done    value {ranking, expanded, queries, search_added, grid}       -> labelled
  status done    value {none: true, ...}                                       -> none
  status skip / flag / cleared                                                 -> skip / flagged / cleared
`shown` and `prov` are not stored in new events (goldset keeps every task's latest labels on
the device, so values stay small); they are rebuilt from the bundle's grid, whose digest the
event carries as `grid`. Events migrated from the old labeller carry the whole old record in
`value`, marked `legacy: true`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from typing import Dict, List, Optional

TASK_ID = "tcr-icon-ranking"
ORDER_SEED = "labeller-order-v1"
SPLIT_SEED = "split-v1"

TO_GOLDSET = {"labelled": "done", "none": "done", "skip": "skip", "flagged": "flag", "cleared": "cleared"}


def _split(task_id: str) -> str:
    """The labeller's dev/test half: tcr.datasets.split_of without the judge-dev override,
    which the labelling order never used."""
    h = int(hashlib.sha1((SPLIT_SEED + task_id).encode("utf-8")).hexdigest()[:8], 16)
    return "test" if h % 2 == 0 else "dev"


def labelling_order(ids: List[str]) -> List[str]:
    """Fixed pseudo-random order that alternates test and dev tasks, so any labelled prefix is
    a uniform sample split evenly between the two (the old labeller's order, kept as is)."""
    key = lambda i: hashlib.sha1((ORDER_SEED + i).encode()).hexdigest()  # noqa: E731
    test = sorted((i for i in ids if _split(i) == "test"), key=key)
    dev = sorted((i for i in ids if _split(i) == "dev"), key=key)
    out: List[str] = []
    for n in range(max(len(test), len(dev))):
        out += [x[n] for x in (test, dev) if n < len(x)]
    return out


def grid_digest(row: dict) -> str:
    """Digest of a task's candidate grid (icons, more, provenance) as the bundle has it."""
    text = json.dumps([row["icons"], row.get("more", []), row["prov"]], sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def utc_iso(ts: str) -> str:
    """'2026-11-13T16:30:48+0000' -> '2026-11-13T16:30:48.000Z' (goldset's cts format)."""
    d = datetime.strptime(ts, "%Y-%m-%dT%H:%M:%S%z")
    return d.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def legacy_to_event(rec: dict) -> dict:
    """An old labeller record as a goldset event; the whole record goes into `value`."""
    value = {k: v for k, v in rec.items() if k not in ("task_id", "status")}
    value["legacy"] = True
    value["legacy_status"] = rec["status"]
    if rec["status"] == "none":
        value["none"] = True
    ev = {"item": rec["task_id"], "status": TO_GOLDSET[rec["status"]], "value": value,
          "cts": utc_iso(rec["ts"]), "client": ("labeller-v1:" + str(rec.get("client", "")))[:60]}
    if isinstance(rec.get("ms_spent"), int):
        ev["ms"] = rec["ms_spent"]
    return ev


def legacy_status(ev: dict) -> str:
    v = ev.get("value") or {}
    st = ev["status"]
    if st == "done":
        return "none" if v.get("none") else "labelled"
    return {"skip": "skip", "flag": "flagged", "cleared": "cleared"}[st]


def event_to_legacy(ev: dict, row: Optional[dict]) -> dict:
    """A goldset event in the old record shape. `row` is the task's bundle row (for `shown`
    and `prov`); a grid that changed since the label was made is reported on stderr."""
    v = ev.get("value") or {}
    if v.get("legacy"):
        rec = {"task_id": ev["item"], "status": v.get("legacy_status") or legacy_status(ev)}
        rec.update({k: x for k, x in v.items() if k not in ("legacy", "legacy_status", "none")})
        return rec
    ranking = [n for n in v.get("ranking") or [] if isinstance(n, str)]
    expanded = bool(v.get("expanded"))
    shown: List[str] = []
    prov: Dict[str, list] = {}
    if row is not None:
        if v.get("grid") and v["grid"] != grid_digest(row):
            print(f"warning: {ev['item']}: labelled on another grid ({v['grid']}); "
                  "shown/prov are from the current bundle", file=sys.stderr)
        shown = row["icons"] + (row.get("more", []) if expanded else [])
        prov = {n: row["prov"].get(n, ["search"]) for n in set(ranking) | set(shown)}
    return {"task_id": ev["item"], "status": legacy_status(ev), "ranking": ranking,
            "expanded": expanded, "shown": shown, "prov": prov,
            "search_added": v.get("search_added") or [n for n in ranking if n not in shown],
            "queries": v.get("queries") or [], "ms_spent": int(ev.get("ms") or 0),
            "ts": ev.get("cts") or ev.get("ts"), "client": ev.get("client", "")}
