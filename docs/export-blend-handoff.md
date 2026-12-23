# Hand-off: the newest big model and its reranker in the Emacs agenda (2026-12-19)

> **Status (2026-12-19, same day):** steps 1–5 done, the bundle built and checked; the
> author's answers: mini-soft, short-lived process, new HF repos `task-icon-encoder-e5-large-v2`
> and `task-icon-reranker-mminilm`. Left: the HF upload, re-export with `--revision`, the bundle
> into `icons/task-matcher/`, the agenda in Emacs once (the author). Results: deployment.md
> "Format 2" and "Deployed".
>
> **2026-12-21:** session H2's Qwen reranker (reranker-plan.md §11) ties bge-soft in the blend
> (+0.006 nDCG@5 over mini-soft on the 1k subset, no hit@1 gain) at 10 s and 4.7 GB per task.
> mini-soft stays; nothing in the bundle changes.
>
> **2026-12-23:** finished. The format-2 bundle has been in the agenda's `icons/task-matcher/` since
> 2026-12-20, with its Hugging Face files pinned. The next bundle replaces mini-soft with
> GLY@sb-tkd: deployment.md "Format 3".

For a fresh session. Background: [reranker-plan.md](reranker-plan.md) §8–10;
the export so far: [deployment.md](deployment.md).

## Why

The agenda still runs the big model of 2026-11-22. Since then, two improvements have been
measured on silver dev (gold + g1–g6, 3,230 tasks):

| | nDCG@5 | hit@1 | CPU per task |
|---|---:|---:|---:|
| deployed: F1@all-large-all3k, title + parent as one text (`.v2+parent`) | 0.612 | 0.714 | ~0.2 s |
| F1@all-large-para-all3k-vkd2, title and parent views fused by max (`.v2+pfuse-max`) | 0.661 | 0.782 | ~0.3 s (two encodes) |
| the same + RR@mini-soft over its top 20, z-blend (`RR@mini-soft.v2+pfuse-max~bcv`) | 0.678 | 0.810 | +0.47 s, +1.1 GB RSS |

The blend's weight was chosen on held-out halves (0.40 / 0.35). bge-soft would add +0.007
nDCG@5 over mini-soft (1k subset, no hit@1 gain) at 4.3 s and 2.2 GB, so mini-soft is the
default. RR@qwen-soft (session H2) blends to the same place as bge-soft (+0.006 over mini-soft)
at 10.1 s and 4.7 GB, so it is no candidate either (reranker-plan.md §11). The author accepts up to ~1 min per task (icons are cached and backfilled;
reranker-plan.md §7).

The author has allowed changes to agentic-org-planner whenever the work needs them
(2026-12-19; CLAUDE.md). That repo is at `/Users/anton/projects/products/agentic-org-planner`.
Suggest a commit message there too; the author commits in both repos.

## The current state

- **Bundle:** `agentic-org-planner/icons/task-matcher/`, tag `F1-df69a05fab6d`, manifest
  `format: 1`:
  - `dense.npy` + `prior.npy` (zero), with the query inputs title + parents as one text;
  - the encoder fp16 ONNX on Hugging Face (`AntonDergunov/task-icon-encoder-e5-large-interim`);
  - the gate: Platt on the z-signal, `min_prob` 0.2 (100% coverage, precision 0.714).
- **Runner:** `agentic-org-planner/scripts/org_task_icon_matcher.py` (265 lines; onnxruntime,
  tokenizers, numpy). `Matcher.decide` scores `dense @ q + prior`, gates on `confidence`
  ((max − mean) / std over all icons), and returns one name or None. It is called on
  stdin/stdout by a short-lived process per agenda render.
- **This repo's side:**
  - `scripts/export_bundle.py --method F1 --run <tag>` exports (`export_f1_bundle`,
    `gate_from_silver`, `check_f1`).
  - `tcr/bundle.py`: `export_f1_onnx`, `export_f1`, and `BundleMatcher`, the in-repo mirror of
    the runner.
- **What the new parts are, exactly:**
  - **First stage** (`scripts/rerank_eval.py` `load_first`, `silver_eval.py --parent-fuse
    max`). The title view is `query_text(title)` and the parent view
    `query_text(title, parents=…)`, each encoded with "query: " and max length 64. The score
    is the max of the two cosines per icon; with no parent, the parent view is the title view.
    Checkpoint: `.cache/models/F1-all-large-para-all3k-vkd2`.
  - **Cross-encoder:** `.cache/models/RR-mini-soft` (mMiniLM-L12 mmarco, 118M, sequence
    classification, one logit).
    - Input: `tok(query, icon_doc, truncation="only_second", max_length=256)`.
    - The query is the parent view when there is one, else the title (`rerank_eval.py`:
      `r["parent"] or r["title"]`).
    - `icon_doc` comes from `tcr/finetune.py`, over the v2 descriptions. The CE path does not
      pre-cut the documents; only the pair truncation applies.
    - It scores the first stage's top 20 (`PairScorer`, `scripts/train_rerank.py`).
  - **Blend** (`rerank_eval.py` `blend`): `w × z(CE) + (1 − w) × z(fused)`, z-scores within
    the 20, with `w` the reranker's weight. Fit the final `w` on full dev (the sweep's
    in-sample best is in `results/rerank/sweep.jsonl`).

## Steps

1. **First stage, two views.** Export F1@all-large-para-all3k-vkd2's encoder (fp16 ONNX,
   `export_f1_onnx`) and icon matrix. The manifest goes to `format: 2`, with
   `query.views: ["title", "parent"]` and `fuse: "max"`. Check the bundle against the stored
   `F1@all-large-para-all3k-vkd2.v2+pfuse-max` rankings: top-1 agreement (the large model's
   fp16 bundle agreed on 100% before) and silver unchanged.
2. **Cross-encoder to ONNX.**
   - Export `RR-mini-soft` (fp32 → fp16, inputs `input_ids`, `attention_mask`, and
     `token_type_ids` if the tokenizer emits them), with its `tokenizer.json` set to pair
     truncation 256 and no padding.
   - Check it against the PyTorch pair scores in `.cache/tcr/rerank/RR-mini-soft.jsonl` on
     ~200 dev tasks: max |Δ| and the top-5 order. If fp16 reorders near-ties, as int8 did
     for e5, keep fp32: 470 MB is fine for the big model.
   - The bundle ships the 4,2xx icon documents (`docs.jsonl`, in `names.txt` order).
   - Do not batch across tasks; within a task, the 20 pairs in one batch, as measured.
3. **Blend weight and gate.**
   - Fit `w` on full dev.
   - The gate needs a signal on the blended list. Candidates: the blended top-1 z-margin
     within the 20, or the first stage's full-list z. Fit Platt on each against "judge
     grade ≥ 2" with g1–g6, choose by calibration and coverage at `min_prob` 0.2, and print
     the coverage/precision table (as `gate_from_silver` does).
   - Keep `min_prob` 0.2 unless the author says otherwise.
4. **Runner (agentic-org-planner).**
   - Teach `org_task_icon_matcher.py` format 2: two encodes, max-fused, then the CE over the
     top 20, then the blend and the gate.
   - It must keep reading format-1 bundles.
   - The CE graph is loaded lazily, once per process.
   - Mirror the same logic in `tcr/bundle.py` `BundleMatcher`, so `--check` can compare them.
5. **Checks.**
   - The bundle (`BundleMatcher`) against `RR@mini-soft.v2+pfuse-max~bcv` on dev: top-1
     agreement, silver nDCG@5 / hit@1 (≈ 0.678 / 0.810 with the full-dev `w`).
   - The runner against `BundleMatcher` on all 623 Realistic tasks: identical picks.
   - The runner, one task and 623 tasks in one process: wall time and max RSS (before:
     4.9 s and 1.8 GB for one task; 210 ms per task and 2.6 GB for 623), under `nice`.
   - The agenda in Emacs once, by the author.
6. **Publish.**
   - New HF repos for the two encoders (`hf` is logged in as AntonDergunov; the author
     uploads, deployment.md "Publishing the encoder"), then re-export with `--revision`.
   - The bundle into `icons/task-matcher/`. The new tag discards the agenda's cached icons
     (intended).
7. **Docs.**
   - deployment.md: "Deployed" gets the new model, the format 2 description and the checks
     table.
   - reranker-plan.md §10: item 2 done.
   - CLAUDE.md "Current step".
   - Commit messages for both repos.

## To ask the author at the start

- mini-soft (default) or bge-soft (score bge-soft on full dev first: ~2 h of MPS).
- Should Emacs keep one short-lived process per render? Loading two graphs makes a single
  task slower (≈ +1–2 s of load). A long-lived process would hide that, but holds ~3 GB.

## Prompt for the fresh session

> Read docs/export-blend-handoff.md and do it: export F1@all-large-para-all3k-vkd2 with fused
> title/parent views plus the RR@mini-soft blend as a format-2 bundle, change the runner in
> agentic-org-planner, run the checks. Ask me the two questions at the start first.
