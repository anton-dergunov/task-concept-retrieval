# Icon labelling

Ranking icons for each task by hand, on an iPad, phone or desktop. Since 2026-12-07 this is a
task in **goldset**, the author's labelling server and home-screen app
(`/Users/anton/labeller`, to move to `~/projects/tools/goldset`): open **Task icons** there.
Every tap is saved; without a connection it is kept on the device and sent later, and the
header says which. Until then the tool was a server of this repo's own on the NAS; its labels
were carried over, with their original times.

## How labelling works

- The chips under the header pick the dataset (Personal, Realistic, Personal-synth,
  Public-short, Public-expanded), each with its labelled count. Tasks come in a fixed
  pseudo-random order that alternates the test and dev halves, so whatever is labelled so far
  is a uniform random sample. Opening a dataset continues at its first task without a label.
- One task at a time: its title and body, with long bodies collapsed behind "more". Translated
  items (Public-*) show the title in all languages at once, so one label covers every version.
  When a task has a parent heading (project, section or list name), it follows the title in
  brackets.
- 30 candidate icons: 24 from several matchers (M3, M1, M2, B1), each run on both icon
  description versions (v1 and v2), and 6 random ones, in a shuffled order. The order is fixed
  per task, so every device shows the same grid. **More icons** at the end of the grid adds 70
  more: the matchers' next-best icons and another 14 random ones. Every icon is a distinct
  glyph; font aliases that draw the same picture are collapsed.
- **What to choose** follows [docs/icon-selection-principles.md](../docs/icon-selection-principles.md):
  rank 1 shows the task's central object or subject, rank 2 its context or activity, and
  properties (waterproof, urgent, small) are never the answer.
- **Tap** the good icons: each pick moves to the front of the grid, after the earlier picks,
  and its badge shows its rank (1, 2, 3, …). **Drag** a pick to reorder (mouse or touch). **Tap
  again** to deselect: the icon returns to its place and the ranks renumber. There is no limit
  on the number of picks.
- **Search** looks for icons by their descriptions (never by names). Icons picked from search
  stay at the front after the search is cleared. Search needs a connection.
- **No good icon** records an explicit negative, which the abstention gate needs. **Next** with
  nothing selected records "skip" (unsure). **⚑** flags a task for exclusion: garbled, too
  short to label, or leaking; tap it again to unflag.
- **Personal-synth** tasks are publication candidates: flag anything that looks like a real
  task of yours, a recognisable detail, or garbage. `python scripts/datasets/synth_personal.py
  publish` then writes only the unflagged ones to the public dataset.
- Keys (desktop): ← / → (or K / J) move between tasks, N goes to the next task without a label,
  `/` searches, Esc clears the search. Every task has its own link (`#item=<task id>`).

## Build, publish, import

```bash
export GOLDSET=/Users/anton/labeller/bin/goldset          # or goldset's bin/ on PATH
python scripts/build_label_bundle.py        # candidates for new tasks (needs the ML deps; grids of
                                            # existing tasks are kept, --refresh recomputes them)
python scripts/goldset_task.py push         # build labeller/goldset/tcr-icon-ranking/ and publish it
python scripts/import_labels.py             # pull the labels and write them into data/
```

- `labeller/bundle/` (from `build_label_bundle.py`) and `labeller/goldset/` (the task folder)
  are gitignored: both hold the private tasks, which go to the goldset server only.
- The page and the search plugin are [goldset_ui/](goldset_ui/) (`index.html`, `plugin.py`); the
  conversion between goldset's events and the record shape below is [tcr/goldset.py](../tcr/goldset.py).
- Publishing replaces the task's files and never touches its labels. Task ids are stable, so
  adding tasks to a dataset and pushing again keeps every label.
- `import_labels.py` copies goldset's full log to `data/private/goldset/` (gitignored), then
  writes public datasets' labels to `data/labels/` (committed) and private ones to
  `data/private/labels/`.
- `goldset_task.py migrate` sent the old labeller's logs into goldset once (615 events: 51
  Personal and 10 Public-short tasks answered); it refuses to run a second time.

## Label format

`data/labels/<dataset>.jsonl` (and `data/private/labels/`) is an event log in decision-time
order; the **latest record per `task_id` wins**. Each record contains:

| Field | Meaning |
|---|---|
| `status` | `labelled`, `none` (no good icon), `skip`, `flagged`, or `cleared` (selection undone) |
| `ranking` | Selected icons, best first |
| `expanded` | Whether "More icons" was opened |
| `shown` | The candidates in the order displayed: 30, or 100 when `expanded`. Used to measure position bias (click position vs. rank) |
| `prov` | For each shown or selected icon: which matcher proposed it and at what rank, `random`, or `search`. Used to measure pool bias and per-method recall-of-pool |
| `search_added` | Selected icons that came from search rather than the grid |
| `queries` | Search strings used |
| `ms_spent` | Time spent on the task, in milliseconds |
| `ts` | When the decision was made (on the device) |
| `client` | Device |

In goldset an event is `{item, status, value, cts, …}`: `done` with `value.none` is `none`,
`done` is `labelled`, `flag` is `flagged`. The value holds `ranking`, `expanded`, `queries`,
`search_added` and `grid`, a digest of the task's candidate grid: `shown` and `prov` are
rebuilt from the bundle on import, and an import warns if the grid changed since the label was
made. Events carried over from the old labeller keep their whole record in `value`.

## The icon review (finished)

1,125 of the 3,901 distinct glyphs were given a level by hand on the old labeller's `/curate` page in
September–October 2026: *reject* (can never be a task's subject), *somewhat* (readable, but
narrow or ambiguous) or *useful*. The log is `data/labels/icon_curation.jsonl`: one line per
change, `{icon, label, bulk, ts, client}`, the latest line per icon wins, and a `null` label
clears it. `import_labels.py` prints the levels against the v1 descriptions' `discard` and
`icon_usefulness`.
