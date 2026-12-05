"""What the parent heading does to each method, per eval set (f1-dual-encoder.md "Round 6c
session C", "The parent heading on Realistic").

    nice .venv/bin/python scripts/parent_effect.py --methods F1@all-kd-final-vkd2,F1@all-kd-final-vkd2-bk [--date 2026-12-03] [--show 30]

From a silver run's stored rankings (data/private/silver/<date>/<method>.v2[+parent].jsonl),
on judge + g1–g6 gold, over tasks that have a parent heading:
- Δ nDCG@5 and Δ hit@1, parent view − title view, per eval set;
- collapse: the share of tasks under a parent with ≥ 3 dev tasks whose top-1 is that
  group's most common top-1 (title vs parent view; higher with the parent = the heading
  pulls its tasks onto one icon);
- where the two views' top-1s differ, how often the judge grades each one higher.
`--view pfuse-mean` puts a stored fused view (silver_eval.py --parent-fuse) in place of the
parent view: fused − title, its collapse and its top-1s.
`--show N` lists N Realistic tasks whose top-1s differ (public text; never Personal).
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tcr import config, silver  # noqa: E402

SETS = ["personal", "realistic", "public_short"]      # the eval sets with parent headings
EXTRA = ["g1", "g2", "g3", "g4", "g5", "g6"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--methods", required=True)
    ap.add_argument("--date", help="silver run date (default: the newest)")
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--view", default="parent", help="the view compared with the title view "
                    "(parent, or a stored one such as pfuse-mean)")
    a = ap.parse_args()
    root = config.PRIVATE_DIR / "silver"
    run = root / (a.date or sorted(p.name for p in root.iterdir() if p.is_dir())[-1])
    golds = silver.with_extra({d: silver.eval_gold(d) for d in SETS}, EXTRA)
    tasks = {t["id"]: t for d in SETS for t in silver.eval_tasks(d)}
    print(f"{run.name}; judge + {','.join(EXTRA)}; tasks with a parent heading; {a.view} − title")
    print(f"{'method':32s} {'set':12s} {'n':>5s} {'ΔnDCG@5':>8s} {'Δhit@1':>7s}  collapse t→p   top-1 differs: title / parent better")
    for m in a.methods.split(","):
        views = []
        for v in (".v2", f".v2+{a.view}"):
            with open(run / f"{m}{v}.jsonl") as f:
                views.append({r["task_id"]: r for r in map(json.loads, f)})
        t, p = views
        for d in SETS:
            ids = [i for i, r in t.items() if r["dataset"] == d and i in p and i in golds[d]
                   and tasks[i].get("parents")]
            if not ids:
                continue
            mt = {i: silver.task_metrics(golds[d][i], t[i]["top"]) for i in ids}
            mp = {i: silver.task_metrics(golds[d][i], p[i]["top"]) for i in ids}
            dn = sum(mp[i]["ndcg5"] - mt[i]["ndcg5"] for i in ids) / len(ids)
            dh = sum(mp[i]["hit1"] - mt[i]["hit1"] for i in ids) / len(ids)
            groups = collections.defaultdict(list)
            for i in ids:
                groups[tasks[i]["parents"][-1]].append(i)
            groups = [g for g in groups.values() if len(g) >= 3]
            n = sum(len(g) for g in groups) or 1
            coll = [sum(collections.Counter(v[i]["top"][0] for i in g).most_common(1)[0][1] for g in groups) / n
                    for v in (t, p)]
            grade = lambda v, i: golds[d][i].grades.get(silver.canonical(v[i]["top"][0]), 0)
            diff = [i for i in ids if t[i]["top"][0] != p[i]["top"][0]]
            bt = sum(grade(t, i) > grade(p, i) for i in diff)
            bp = sum(grade(p, i) > grade(t, i) for i in diff)
            print(f"{m:32s} {d:12s} {len(ids):5d} {dn:+8.3f} {dh:+7.3f}  {coll[0]:.2f} → {coll[1]:.2f}   "
                  f"{len(diff):4d}: {bt} / {bp}")
            if a.show and d == "realistic":
                for i in diff[:a.show]:
                    g = sorted(golds[d][i].grades.items(), key=lambda kv: -kv[1])[:3]
                    print(f"    [{tasks[i]['parents'][-1]}] {tasks[i]['title']!r}: title → "
                          f"{t[i]['top'][0]} ({grade(t, i)}), parent → {p[i]['top'][0]} ({grade(p, i)}); judge {g}")


if __name__ == "__main__":
    main()
