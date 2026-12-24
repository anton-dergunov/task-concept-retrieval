# Plans

Work that is thought through but not started. Each file says why, what to do first, and what would make us stop. When a plan is done, its results go to `docs/` and the file is deleted.

| Plan | What it gives | Where it runs | Needs the author for |
|---|---|---|---|
| [human-labels-and-gate.md](human-labels-and-gate.md) | Shows whether the silver numbers mean anything to a person; sets the gate | goldset, Mac | the labelling |
| [small-model-for-rumbo.md](small-model-for-rumbo.md) | A better icon model for the phone and iPad with about a third less to download | Mac; one short Kaggle run is optional | checking the devices, the upload |
| [vlm-reranker.md](vlm-reranker.md) | A test of the one large untried idea: a small vision-language model that looks at the glyphs | Mac for step 0, then Kaggle | choosing who builds it |

**Suggested order** (Claude, 2026-12-24): labels first, because the other two are judged by them. The Rumbo work can run in parallel, since most of it needs no training. The VLM comes last: it is the most work, and the best exercise for writing the network by hand.

## Smaller ideas, not planned

- **Blog post on sessions I–L.** The results are ready: a glyph tower beats bigger text rerankers, a cheap text tower is enough, and glyph patches add nothing ([reranker-plan.md](../docs/reranker-plan.md) §12–16, heatmaps included).
- **Learn from use.** When an icon in the agenda is wrong, one key in Emacs records the task and the right icon in a private file. These are the only labels drawn from real use. It needs a small change in agentic-org-planner.
- **Trim the glyph tower's vocabulary too.** 0.39 GB of its 0.57 GB is the 256k-token embedding table. The method in the Rumbo plan applies unchanged, but the big model should keep its many languages.
