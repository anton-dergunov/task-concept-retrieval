# Deploying a matcher to the agenda

How a method from this repository reaches the agenda in
[agentic-org-planner](https://github.com/anton-dergunov/agentic-org-planner) without taking this repository, torch or
sentence-transformers with it.

## The bundle

`scripts/export_bundle.py` writes a **bundle**: a directory of precomputed icon data plus
a manifest. The agenda's runner (`scripts/org_task_icon_matcher.py` in agentic-org-planner)
needs only `onnxruntime`, `tokenizers` and `numpy` to score with it.

| File | Holds |
|---|---|
| `manifest.json` | format, `tag` (the agenda's cache identity), the ONNX encoder and tokenizer (URL + sha256, downloaded on first use), which task fields the model reads (`query.inputs`) and how they are normalized, fusion and gate settings |
| `names.txt` | icon names; row *i* of every matrix is icon *i* |
| `dense.npy` | M1 collapsed into one matrix (fp16): Σ_f w_f·cos(q, e_f)/Σw is linear in the normalized query, so it equals `D @ q` |
| `prior.npy` | the additive quality prior |
| `bm25.npz` | B1 as a sparse vocab × icons matrix: Okapi's per-(term, icon) weight does not depend on the query, so a query's score is the sum of its tokens' rows |

Formats 2 and 3 add the second stage's icon side: `docs.jsonl` (icon descriptions, format 2)
or `glyph.npy` (glyph vectors, format 3).

The M3 bundle is about 4 MB. The encoder is downloaded separately (235 MB). An F1 bundle
(fine-tuned dual encoder, "F1 bundles" below) is dense-only: no `bm25.npz`, a zero prior.

## Exporting

```bash
.venv/bin/python scripts/export_bundle.py --method M3 \
    --out ../../products/agentic-org-planner/icons/task-matcher --check
```

`--check` compares the bundle with the in-repo method on the Realistic tasks. `M3x` in
`tcr.cli` / the web UI scores with the bundle in `TCR_BUNDLE` (default `.cache/bundle`).
It is not a method for `tcr.eval`: the bundle indexes `example_tasks`, which the bootstrap
eval holds out as queries.

## What the export has to get right

- **Encoder precision.** The icon side is encoded with the same ONNX encoder the runner
  uses. With the int8 export the bundle agreed with M3 on only 80% of top-1 picks. e5
  packs icon scores tightly (median top-1/top-2 margin 0.003), and int8's noise (query
  cosine 0.996 to fp32) reorders those near-ties. fp16 and fp32 both agree on 99.7%, so
  the bundle uses fp16.
- **No batching.** With dynamic int8 quantization, a text's vector depends on its batch
  mates: activations are scaled over the whole input tensor. Both sides encode one text
  per call, so this cannot arise even if a quantized encoder is used again.
- **Graph optimizations.** onnxruntime 1.27's layer-norm fusion fails to load the fp16
  encoder. Both sides use `ORT_ENABLE_BASIC`, so they also run the identical graph. The
  runner (onnxruntime 1.27) and `BundleMatcher` (1.30) give identical answers on all 623
  Realistic tasks.
- **Query text.** The agenda sends the task title with its org markup (keyword, priority
  and tags removed), plus the parents and body when `query.inputs` lists them.
  `compose_query` / `normalize` build the matcher's text from those, and the runner mirrors
  them. A model trained on markup would declare `"normalize": "none"`.

## Two models (author, 2026-11-22)

Until 2026-11-22 the plan was to ship one model, e5-small. The plan now has two models with
different budgets. Both should be as good as possible; the big one comes first.

| | big model | small model |
|---|---|---|
| where | the author's MacBook Air M1 16 GB, Emacs agenda | Android phone / iPad |
| use | background prediction while the agenda renders: ~20 tasks per view, usually only a couple new (the rest cached) | rare fallback, when the big model has not given a task an icon yet |
| budget | ~200 ms per task, up to 300–400 ms; load time is offset; must not burden a busy Mac | memory first, then size and speed |
| candidate now | **F1@all-large-all3k** (e5-large, 560M; deployed 2026-11-22) | **F1@all-kd-final** (e5-small, 118M; marked for Rumbo) |
| silver nDCG@5 / hit@1 (g1–g4, +parent; f1-dual-encoder.md §13) | 0.567 / 0.714 | 0.534 / 0.659 |
| translated set, nDCG@5 in 7 languages | 0.568–0.594 | 0.470–0.511 |

**Measured on the Mac** (2026-11-22; PyTorch fp32 on CPU, one title + parent per call after
warm-up, 60 Realistic tasks, the checkpoint's icon vectors precomputed; the Mac was busy,
load average ~15):

| model | threads | median ms | p95 ms | load s | peak RSS |
|---|---:|---:|---:|---:|---:|
| e5-large (F1@all-large-all3k) | 4 | 98 | 114 | 3.7 | 1.9 GB |
| e5-large | 2 | 103 | 348 | 4.3 | 2.0 GB |
| e5-small (F1@all-kd-final) | 4 | 9 | 11 | 4.7 | 0.9 GB |
| e5-small | 2 | 9 | 10 | 4.1 | 0.9 GB |

e5-large fits the budget about 2–3× over. On 2 threads its median stays ~100 ms, but under
load the tail grows (p95 348 ms), so the runner should keep 4 threads, or encode new tasks
one at a time at low priority. The remaining ~100–300 ms could pay for a second stage,
e.g. a small cross-encoder reranking the top-k (fine-tuning-plan.md "Two stages").

### In the agenda (2026-12-24): format 3

**F1@all-large-para-all3k-vkd2 + GLY@sb-tkd**, bundle tag `F1GLY-39606110c3d1` (12.5 MB; the
encoder 1.1 GB, unchanged; the glyph tower fp16 ONNX 567 MB), both pinned on Hugging Face. Silver dev: nDCG@5 0.694, hit@1
0.829. What it does and the checks: "Format 3" below.

### Before it (2026-12-19): format 2

**F1@all-large-para-all3k-vkd2 + RR@mini-soft**, bundle tag `F1RR-d5c3a3b74ded` (8.5 MB; the
encoder fp16 ONNX 1.1 GB, the cross-encoder fp16 ONNX 236 MB; "Format 2" below). It has been in
the agenda's `icons/task-matcher/` from 2026-12-20 to 2026-12-24, with its models pinned on
Hugging Face. Silver dev (3,230 tasks, gold + g1–g6): nDCG@5 0.679, hit@1 0.812,
against 0.612 / 0.714 for the bundle it replaces. Checks on the Mac, under `nice` and load
7–19:

| check | result |
|---|---|
| ONNX cross-encoder (fp16) vs PyTorch pair scores, 200 dev tasks × 20 | max \|Δ logit\| 0.005; same CE top-1 100%, top-5 order 99.5%, blended top-1 100% |
| bundle vs stored `RR@mini-soft.v2+pfuse-max~bw0.4` (PyTorch), 300 dev tasks (fixed subset) | top-1 99.3% (2 differ, one between near-identical glyphs); silver 0.673 / 0.833 on both; \|Δ first_z\| median 0.0008 |
| the runner (Homebrew python3, onnxruntime 1.27) vs `BundleMatcher` (1.30), 200 Realistic tasks | 200 / 200 identical |
| the runner, one task (load + both models) | 5.8 s, max RSS 2.5 GB, peak footprint 4.8 GB (format 1: 4.2 s, 2.2 GB, 2.8 GB) |
| the runner, 200 tasks in one process | 426 s (≈ 2.1 s per task), max RSS 3.5 GB, peak footprint 5.2 GB |
| the cross-encoder alone, one task's 20 pairs | 1.4–2.5 s depending on load; fp32 is no faster than fp16 (1.4 vs 1.6 s side by side) |

The cross-encoder dominates: each pair is cut at 256 tokens, so a task runs 20 × 256 tokens.
It costs ~1.3–1.6 GB of memory whatever onnxruntime's arena settings, as the hand-off's
"+1.1 GB" for PyTorch predicted. The full checks (all 3,230 dev tasks, all 623 Realistic) would
take ~1.5 h of Mac CPU at this speed and were cut to the subsets above.

**When it lands, the new tag discards every cached icon**, so the agenda re-matches every
task it shows, in batches, at ~2 s per task (format 1: ~0.2 s). Rendering never waits for
it, but the first agenda views after the switch keep the Mac busy for a few minutes.

### Deployed (2026-11-22)

**Big model: F1@all-large-all3k is the agenda's matcher**, bundle tag `F1-df69a05fab6d`, in
agentic-org-planner's `icons/task-matcher/` (5.9 MB). The encoder is fp16 ONNX (1.1 GB) and
is published as an interim model (below). On the Mac, under load ~19:

| check | result |
|---|---|
| bundle vs stored PyTorch rankings, Realistic dev (315) | top-1 100.0%, \|Δz\| median 0.001; silver unchanged (0.562 / 0.698) |
| the agenda's runner (Homebrew python3, onnxruntime 1.27) vs `BundleMatcher` (1.30), all 623 Realistic tasks | 623 / 623 identical |
| `BundleMatcher`, one text per call | p50 119 ms, p95 201 ms |
| the runner, one task (load + encode) | 4.9 s, max RSS 1.8 GB |
| the runner, 623 tasks in one process | 132 s (≈ 210 ms per task), max RSS 2.6 GB |
| the export itself | ~1.5 min, peak memory 7.4 GB |

The agenda sends a couple of new tasks per render to a short-lived process, so the
load time dominates and the RSS is held only for those seconds. The gate is deliberately
low (the author wants to see what F1 picks): it shows the top-1 when P(acceptable) ≥ 0.2,
which on silver dev is 100% of tasks (precision 71.4%); see "F1 bundles".

**Small model: F1@all-kd-final, marked for Rumbo** (plan-viewer `docs/plans/NEXT.md`,
session 7): the fallback for tasks Emacs has not given an icon yet. Exported to
`.cache/bundles/F1-all-kd-final-{fp16,int8}/`, the encoder in `.cache/onnx/F1-all-kd-final/`:

| precision | size | top-1 vs PyTorch (2,208 dev tasks) | silver nDCG@5 / hit@1 | p50 on the Mac |
|---|---:|---:|---:|---:|
| PyTorch fp32 (reference) | 470 MB | — | 0.526 / 0.653 | |
| fp16 | 235 MB | 99.9% | 0.526 / 0.653 | |
| int8 (dynamic) | 118 MB | 70.1% | 0.498 / 0.615 | 4.7 ms |

int8's silver drop is overstated a little, since its new picks are more often unjudged (counted
as misses), but it is real: dynamic int8 reorders e5's near-ties ("Encoder precision" above).
Still to settle for the small model: the on-device runtime and its fp16 support, and
vocabulary trimming (backlog of next-data-and-distillation.md: 118M → ~35M with EN/ES/RU
tokens, which conflicts with the many-languages goal).

## F1 bundles

```bash
nice .venv/bin/python scripts/export_bundle.py --method F1 --run all-large-all3k \
    --out ../../products/agentic-org-planner/icons/task-matcher --check
nice .venv/bin/python scripts/export_bundle.py --method F1 --run all-kd-final --precision int8 \
    --out .cache/bundles/F1-all-kd-final-int8 --check --dataset realistic,personal,public_short
```

- **Encoder:** the checkpoint's transformer is exported to ONNX (`last_hidden_state`, as
  Xenova's export, so the runner is unchanged), fp32 first, then converted to fp16 or int8.
  It goes in `.cache/onnx/F1-<run>/`, the folder that is uploaded to Hugging Face.
  The files are hard-linked where `fetch` and the agenda runner look for them
  (`<sha256[:16]>-<file>`), so neither downloads a file that is not uploaded yet.
- **Tokenizer:** the checkpoint's `tokenizer.json` keeps training's padding (to a multiple
  of 8). The runner feeds every id with attention mask 1, so pads were mean-pooled into the
  vector, and top-1 agreement fell to 78% even with fp32. The export ships it with padding
  and truncation off, edited as JSON, because `tokenizers`' own save is not byte-stable.
- **Icon side:** FineTunedMatcher's matrix (fp32 PyTorch vectors, mostly from the GPU), as
  fp16. F1 has no prior and no BM25, so the bundle is dense-only.
- **Query:** title + nearest parent (`query.inputs`), with `max_length` 64, as in training.
- **Gate:** silver's hit@1 of the shown top-1 (judge grade ≥ 2, extra grades g1–g4) is
  fitted against the stored z-signal of `F1@<run>.v2+parent` on the dev split (Platt). The
  threshold is the z where P(acceptable) = `--min-prob` (default 0.2). The export prints
  coverage and precision at other values:

  | P ≥ | e5-large z ≥ | shown | precision | e5-small z ≥ | shown | precision |
  |---:|---:|---:|---:|---:|---:|---:|
  | 0.2 | 3.16 | 100.0% | 71.4% | 3.00 | 99.9% | 66.0% |
  | 0.3 | 3.64 | 99.7% | 71.5% | 3.49 | 99.5% | 66.1% |
  | 0.5 | 4.40 | 90.2% | 74.6% | 4.26 | 83.0% | 71.6% |
  | 0.7 | 5.15 | 56.5% | 82.2% | 5.03 | 40.9% | 80.3% |

  The real threshold waits for human labels (next-label-free-work.md §4).
- **Tag:** the encoder files' URLs are not part of the tag, because their sha256 already names
  them, so pinning a Hugging Face revision keeps the agenda's cached icons.

## Format 2: two query views and a reranker

```bash
nice .venv/bin/python scripts/rerank_eval.py deploy --model RR@mini-soft     # w and the gate
nice .venv/bin/python scripts/export_bundle.py --method F1 --run all-large-para-all3k-vkd2 \
    --rerank RR@mini-soft --out ../../products/agentic-org-planner/icons/task-matcher --check
```

A format-2 bundle runs reranker-plan.md §8's best system:

1. **First stage, two views.** The title view and, when the task has a parent, the parent
   view (`<parent>: <title>`) are each encoded and scored against every icon. The score is
   the elementwise max (silver's `pfuse-max`). With no parent the title is encoded once.
2. **Gate.** `gate.signal` is `first_z`: (max − mean) / std of the fused scores over all
   icons, Platt-fitted on silver dev. When it is under the threshold the runner answers
   "no icon" before loading the cross-encoder. Of the three candidate signals it had the
   best AUC and calibration (`rerank_eval.py deploy` prints all three):

   | signal | AUC | log loss | threshold at P = 0.2 | shown |
   |---|---:|---:|---:|---:|
   | first_z, the first stage's full-list z | 0.737 | 0.427 | 2.70 | 100% |
   | blend_z, the blended top-1 | 0.656 | 0.459 | −0.42 | 100% |
   | ce_top, the cross-encoder's top logit | 0.627 | 0.468 | −3.14 | 100% |

   At `min_prob` 0.2 every dev task shows an icon, as before (precision 81.2%). At 0.7,
   first_z would show 80.6% of tasks at 86.3% precision.
3. **Cross-encoder.** RR@mini-soft scores (query, icon description) for the top 20, the
   query being the parent view when there is one. The descriptions are `docs.jsonl`
   (`tcr.finetune.icon_doc`, in `names.txt` order). The tokenizer truncates only the
   description (`only_second`, 256 tokens in all) and pads within the task's batch of 20;
   tasks are never batched together. The graph is loaded lazily, once per process.
4. **Blend.** `w · z(cross-encoder) + (1 − w) · z(first stage)`, z-scores within the 20,
   `w` = 0.40 (the best of the 0.05 grid on all of dev; the held-out halves chose 0.40 and
   0.35). On silver dev: nDCG@5 0.679, hit@1 0.812 (first stage alone 0.661 / 0.782).

The manifest keeps `query.inputs` (`title`, `parents`): the agenda reads it to decide which
fields to send, so Emacs needed no change. `rerank` holds the cross-encoder's files (URL +
sha256), `k`, `weight` and the tokenizer settings; `gate` holds the signal and threshold,
which are part of the tag; `gate_fit` records how they were fitted.

No rejected glyph can enter the 20: v2 has no description for any of them, so the
bundle's candidate lists are exactly the evaluated ones.

**fp16 export of e5-large.** The fp32 trace passes the 6 GB a job may use on the Mac
(memguard pauses it). The encoder is now traced from the fp16 model. That trace is not fp16
throughout: constant folding stores the transposed Linear weights as fp32, the layers after
them compute in fp32, and the file is 1.7 GB. onnxruntime's fp16 converter then makes every
float tensor fp16, as it did for the fp32 trace (1.1 GB). Peak memory ~3.7 GB.

## Format 3: a glyph tower instead of the cross-encoder

```bash
nice .venv/bin/python scripts/rerank_eval.py deploy --model GLY@sb-tkd      # w and the gate
nice .venv/bin/python scripts/export_bundle.py --method F1 --run all-large-para-all3k-vkd2 \
    --rerank GLY@sb-tkd --revision 28c9ba4e7260f87ca8e66af261f71b125e8ac9b9 \
    --out .cache/bundles/F1GLY-sb-tkd
nice .venv/bin/python scripts/export_bundle.py ... --check-only second      # then: --check-only bundle
```

**First stage + GLY@sb-tkd over its top 20, two-way; RR@mini-soft is dropped** (chosen
2026-12-23, built 2026-12-24). Why: reranker-plan.md §16. On silver dev (held-out blend weights):

| | nDCG@5 | hit@1 |
|---|---:|---:|
| format 2: + RR@mini-soft | 0.678 | 0.810 |
| **format 3: + GLY@sb-tkd** | **0.694** | **0.829** |
| + both | 0.697 | 0.833 |
| + GLY@so-img | 0.697 | 0.829 |
| + GLY@head-tkd | 0.684 | 0.817 |

The first stage, the gate and the blend are format 2's. The second stage (`GlyphScorer` in
`scripts/train_rerank.py` is the reference):

1. **Text.** The parent view when the task has a parent, else the title, as for the
   cross-encoder, then **lowercased**. No "query: " prefix.
2. **Tokens.** The run's own `tokenizer.json`, cut and padded to exactly 64 tokens with pad id 0.
   The model takes **no attention mask**. This is the opposite of the e5 encoder's rule, and a
   runner that skips the padding gives wrong vectors without an error.
3. **Text tower.** SigLIP 2 base's text model and the 768 → 1152 map, one ONNX graph,
   `input_ids` → `text_vector`. The runner normalizes it, as it does the e5 vector.
4. **Glyphs.** `glyph.npy`, 2,862 × 1152, normalized, fp16, in `names.txt` order. No image tower
   ships.
5. **Blend.** `w · z(text @ glyphs) + (1 − w) · z(first stage)` within the 20, `w` = 0.55 (the best
   on all of dev; the held-out halves chose 0.60 and 0.55).

**Gate.** `first_z` again: AUC 0.748 against 0.698 for `blend_z`, and the lower log loss (0.401
against 0.421). The threshold at P = 0.2 is 2.71, and every dev task shows an icon (precision
82.9%). At 0.7 it would show 83.5% at 87.3%. The glyph tower has no counterpart of `ce_top`.

**Checks** (on the Mac, under `nice`; load 5–37):

| check | result |
|---|---|
| ONNX tower (fp16) vs PyTorch, all 3,230 dev tasks × 20 | max \|Δ cos\| 0.0001; same blended top-1 99.75%; silver 0.6939 / 0.8285 against 0.6941 / 0.8291 |
| bundle vs the stored `GLY@sb-tkd.v2+pfuse-max~bw0.55`, 300 dev tasks (fixed subset) | top-1 99.7% (1 differs); silver 0.678 / 0.820 against 0.678 / 0.823 |
| the runner (Homebrew python3, onnxruntime 1.27) vs the in-repo matcher (1.30), 200 Realistic tasks | 200 / 200 identical |
| the runner, one task (load + both models) | 4.5–5.2 s, max RSS 2.4 GB, peak footprint 3.6 GB (format 2: 5.8 s, 2.5 GB, 4.8 GB) |
| the runner, 200 tasks in one process | 0.4–0.6 s per task, max RSS 2.9 GB, peak footprint 3.7 GB (format 2: 2.1 s, 3.5 GB, 5.2 GB) |

The first two ran on the first export, before the lookup fix below. That fix leaves the tower's
output bit-identical (20 random inputs); the runner's rows were measured after it.

**Two things kept memory down.** The first build peaked at 6.3 GB, over the 6 GB at which the Mac's
watchdog pauses a job:
- **The token lookup.** SigLIP reshapes `input_ids` before the lookup, and onnxruntime runs an fp16
  CPU node in fp32 when its input comes from another node. So it cast the whole 256,000-token
  table on every call: 2.5 GB, and 130 ms instead of 84. The export makes the lookup read the graph's
  input directly (`_lookup_from_input` in `tcr/bundle.py`). The output is bit-identical.
- **One model at a time.** The runner scores the first stage for every task, frees that encoder, and
  only then loads the tower.

Trimming the tower's vocabulary (0.39 GB of the 0.57) is left for later, since it costs languages.

## Publishing the encoder (Hugging Face)

The author uploads the files. The repos are public and marked interim in their model cards
(`README.md` in each upload folder).

```bash
pip install -U huggingface_hub            # the `hf` CLI
hf auth login                             # a *write* token from https://huggingface.co/settings/tokens
hf repos create AntonDergunov/task-icon-encoder-e5-large-interim --public
hf upload AntonDergunov/task-icon-encoder-e5-large-interim .cache/onnx/F1-all-large-all3k . \
    --commit-message "Interim F1@all-large-all3k encoder (fp16 ONNX) and bundle"
hf repos create AntonDergunov/task-icon-encoder-e5-small-interim --public
hf upload AntonDergunov/task-icon-encoder-e5-small-interim .cache/onnx/F1-all-kd-final . \
    --commit-message "Interim F1@all-kd-final encoder (fp16 and int8 ONNX) and bundles"
python3 -c "from huggingface_hub import HfApi; a = HfApi(); \
  [print(r, a.model_info(r).sha) for r in ('AntonDergunov/task-icon-encoder-e5-large-interim', \
   'AntonDergunov/task-icon-encoder-e5-small-interim')]"
```

The format-2 bundle (2026-12-19) has two new repos, so the interim repo the old bundle
downloads from stays untouched:

```bash
hf repos create AntonDergunov/task-icon-encoder-e5-large-v2 --public
hf upload AntonDergunov/task-icon-encoder-e5-large-v2 .cache/onnx/F1-all-large-para-all3k-vkd2 . \
    --commit-message "F1@all-large-para-all3k-vkd2 encoder (fp16 ONNX) and format-2 bundle"
hf repos create AntonDergunov/task-icon-reranker-mminilm --public
hf upload AntonDergunov/task-icon-reranker-mminilm .cache/onnx/RR-mini-soft . \
    --commit-message "RR@mini-soft cross-encoder (fp16 ONNX)"
python3 -c "from huggingface_hub import HfApi; a = HfApi(); \
  [print(r, a.model_info(r).sha) for r in ('AntonDergunov/task-icon-encoder-e5-large-v2', \
   'AntonDergunov/task-icon-reranker-mminilm')]"
nice .venv/bin/python scripts/export_bundle.py --method F1 --run all-large-para-all3k-vkd2 \
    --rerank RR@mini-soft --revision <encoder sha> --rerank-revision <reranker sha> \
    --out ../../products/agentic-org-planner/icons/task-matcher
```

The format-3 bundle (2026-12-24) keeps the encoder repo and its revision, and adds one repo for
the glyph tower, with the bundle inside:

```bash
hf repos create AntonDergunov/task-icon-glyph-text-siglip2-base --public
hf upload AntonDergunov/task-icon-glyph-text-siglip2-base .cache/onnx/GLY-sb-tkd . \
    --commit-message "GLY@sb-tkd glyph text tower (fp16 ONNX) and format-3 bundle"
python3 -c "from huggingface_hub import HfApi; \
  print(HfApi().model_info('AntonDergunov/task-icon-glyph-text-siglip2-base').sha)"
nice .venv/bin/python scripts/export_bundle.py --method F1 --run all-large-para-all3k-vkd2 \
    --rerank GLY@sb-tkd --revision 28c9ba4e7260f87ca8e66af261f71b125e8ac9b9 --rerank-revision <sha> \
    --out ../../products/agentic-org-planner/icons/task-matcher
```

The manifests' URLs then pin the revision: re-export with `--revision <sha>` (the ONNX is
reused, the tag stays the same). A HEAD request on each URL checks the file:
`curl -sIL <url> | grep -i x-linked-etag` shows its sha256. A different HF user name
needs `--hf-repo`.

## A new model

Any method that fits the same shape (text encoder + precomputed icon matrix, optionally
BM25 fused by RRF) exports as a new bundle. That includes a fine-tuned dual encoder,
exported to ONNX and hosted where the manifest's URL points. Copying it into the agenda
changes the `tag`, which discards the agenda's cached icons.
