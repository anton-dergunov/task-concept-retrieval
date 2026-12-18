# A second stage for the big model: cross-encoder and late interaction (plan)

For the author and for the session that builds it. Status: **round 7 built (2026-12-18)**,
§7: both a cross-encoder family and a set-wise reranker, trained in Kaggle session F
([kaggle-next-session.md](kaggle-next-session.md)); §1–6 are the plan of 2026-11-23. It
builds on the fine-tuned dual encoder (F1, [f1-dual-encoder.md](f1-dual-encoder.md)), which
stays as the first stage. The run guide is [f1-kaggle-run.md](f1-kaggle-run.md). Deployment
limits are in [deployment.md](deployment.md) "Two models".

## 1. Why

The big model usually finds a right icon, and then often puts another one first. Silver dev
split, pooled over 3,230 tasks, plain gold (results/silver/2026-11-22):

| method | hit@1 | hit@3 | hit@5 | hit@10 | judge's #1 in top-10 |
|---|---:|---:|---:|---:|---:|
| F1@all-large-all3k.v2+parent | 0.650 | 0.840 | 0.895 | **0.945** | 0.683 |
| F1@all-kd-final.v2+parent | 0.608 | 0.802 | 0.864 | 0.930 | 0.648 |
| M3.v2 | 0.437 | 0.635 | 0.715 | 0.807 | 0.452 |

A perfect reorder of the big model's top 10 would lift hit@1 from 0.65 to 0.945. The model
is a dual encoder: it turns the task and each icon into one vector each, before it sees
the other. It cannot read the task and the icon together, nor weigh icons against each
other, and the judge does both. The noise ceiling (argon-experiments.md "Batch 1 results")
puts the judge itself at nDCG@5 0.888 against the model's 0.502. That number is optimistic,
since the judge is compared with itself, but the gap is real.

The second stage reads the task together with each of the first stage's top K icons and
reorders them. Two designs follow. The cross-encoder is the strong, costly one. Late
interaction is the cheap one, which could also replace the first stage.

## 2. Design A: cross-encoder reranker

- **Input:** `query: <task text, with its parent heading>` and the icon document
  (`tcr.finetune.icon_doc`, the same text F1 encodes), one pair per candidate. It outputs
  one relevance score per pair.
- **Candidates:** the big model's top K, with K = 10 at first. K = 20 is the experiment: it
  is slower, and hit@20 is still unmeasured, since the stored rankings keep a top 10.
- **Base model:** it must be multilingual (EN/ES/RU, plus the other languages of the
  translated set). Candidates, smallest first:
  - an mMiniLM cross-encoder (~118M parameters);
  - multilingual-e5-small or -base, trained as a cross-encoder from its encoder weights;
  - bge-reranker-v2-m3 (568M).

  Check each one's licence before use. Some multilingual rerankers are licensed for
  non-commercial use only.
- **Training:** one list per training text. The candidates are the first stage's top K
  from the teacher scores that `train_f1.py --score` already writes (`teacher/<run>.npz`,
  top 64 per text), plus the icons the judge graded.
  - **Targets** are the judge's grades: 3, 2, 1, and 0 for icons it saw and left out.
    Icons it never saw are masked out of the loss, or given the first stage's score as a
    soft target. Which is better is one of the experiments.
  - **Loss:** a listwise softmax cross-entropy over the list with graded targets (ListNet).
    A pointwise head (binary, grade ≥ 2) gives a calibrated probability for the gate.
  - The first stage is frozen; only the reranker trains. Its validation is F1's validation
    split (`split == "val"`).
- **Final score:** the reranker's score, optionally blended with the first stage's (one
  weight, fitted on dev). The abstention gate is refitted on the reranker's probability.
- **Latency:** this is the risk. The big model's encoder already takes ~120–200 ms per task
  on the M1, and the budget is ~200 ms, up to 300–400 ms. K pairs of ~100–250 tokens each
  must fit in what is left. Measure first (§5, step 0): an untrained model of each size, in
  ONNX, on the M1, K = 10 and 20, with the icon document cut to 128 and 256 tokens.
- **Where it can fail:** it reorders only what the first stage found (5.5% of tasks have
  no good icon in the top 10). A reranker trained on one first stage's candidates may need
  retraining when that first stage changes.

## 3. Design B: late interaction (ColBERT-style)

- **Model:** the F1 encoder keeps one vector per token instead of mean-pooling them, through
  a linear projection to ~128 dimensions. The score of a pair is the sum over query tokens
  of the best-matching icon token (MaxSim). The icon's token vectors are computed once, at
  export, as the icon vectors are now.
- **Cost:** one query encoder pass, as now, plus MaxSim over the candidates. That is
  milliseconds for a top 50, or for all 4,257 icons. Memory: 4,257 icons × ≤ 256 tokens ×
  128 dimensions in fp16 is ≤ 280 MB, less after trimming padding and stop tokens. That is
  acceptable on the Mac, too much for the small model on Android or iPad.
- **Training:** start from an F1 checkpoint, with the same rows, contrastive loss and hard
  negatives as train_f1.py, plus the projection. Optionally distil the first stage's or the
  cross-encoder's scores. PyLate (sentence-transformers based) has ColBERT training and
  MaxSim. Check its licence and its fit with train_f1.py's data first; a MaxSim head in
  train_f1.py may be simpler.
- **Use:** either rerank the dual encoder's top 50, or replace the dual encoder outright
  (one model, retrieval by MaxSim over every icon).
- **Expected gain:** between the dual encoder and the cross-encoder. Token-level matching
  helps with the central object ("keys", "flight") but still does not let icons compete
  with each other.

## 4. Data: no new Argon labels needed to train, some to measure

**Training** needs nothing new. Every training row in `queries.jsonl` already has graded
icons. The judge-seen icons give graded negatives, and `--score` gives each text its
first-stage candidates. Rewrites, translations and the minimal-pair rows (`mp-*`) carry
grades too.

Argon data that would help but is not required:
- **#5 (VLM reranker, batch 2):** Argon ranks the big model's top 20 for ~2,000 training
  tasks. That is complete listwise labels on exactly the lists a reranker sees, so it is
  the best training data this plan could get. It is also a teacher to distil.
- **#3's contrast set** (scripts/contrast_eval.py) tests whether reading the pair together
  helps where a word changes the icon.

**Validation** has a hole, and it matters more for a reranker than it did for F1. Gold
grades only the icons the judge saw. After g1–g4, the big model's top 10 still holds **2.5
ungraded icons per dev task on average**: 2,622 of 3,230 tasks hold at least one, ~8,000
distinct (task, icon) pairs. A reranker that moves one of them to first place scores a miss
on silver, even when it is right, so silver would understate the second stage.

The fix is to grade them, as g1–g4 did for top-1s, with the same tool at depth 10:

```bash
python scripts/grade_unjudged.py prepare --name g5 --depth 10 --skip g1,g2,g3,g4 \
    --methods F1@all-large-all3k.v2+parent,F1@all-kd-final.v2+parent
```

That is ~8,000 icons over ~2,600 tasks. g1 cost ~$0.003 per icon, so **~$10–25**, and it
needs Argon, so **before 2026-11-30**: add it to batch 2 (v3b), within round 6's $76.11.
Afterwards, score with `silver_eval.py --extra-grades g1,g2,g3,g4,g5`. Without it, report
`hit@1 judged` and `hit@1 ub` next to hit@1 and treat small gains as unproven. The test
split stays untouched until the final numbers.

## 5. Steps

0. **Latency on the M1 (Mac, ~half a day, no training).** Cross-encoders of each candidate
   size in ONNX fp16/int8, K = 10/20, two document lengths. MaxSim with a random
   projection over the top 50 and over all icons. This decides which base model is
   allowed at all.
1. **Data (Mac).** `f1_data.py build` adds, per training row, the first stage's top K
   candidates from the teacher scores. Then measure hit@20 of the big model on dev (a
   20-deep ranking via `silver_eval.py`'s TOP_K).
2. **Cross-encoder (Kaggle).** The base model chosen in step 0, ListNet + a pointwise head,
   unjudged icons masked; a variant with soft first-stage targets; then K = 20.
3. **Late interaction (Kaggle).** From F1@all-large-all3k: rerank the top 50, then full
   retrieval.
4. **Score (Mac).** Silver with g5, the contrast set, latency and memory per method. The
   gate refitted on silver dev.
5. **If it wins:** the export path in deployment.md (two ONNX graphs, or one with MaxSim),
   only when the author asks.

## 6. Open questions

- How much of the gap is reordering (this plan) and how much is retrieval (the 5.5% with
  no good icon in the top 10)? hit@20 answers part of it.
- Does a reranker learn Argon's taste better than the author's? The author's own labels
  stay the check (argon-experiments.md "Not on the list").
- Can the small model use any of this? Probably not: the phone's limit is memory, and both
  designs add to it. The small model keeps the dual encoder.

## 7. Round 7: what was built (2026-12-18)

**What changed since the plan.** (a) The VLM lists exist: 16,707 training rows (14,730
tasks, sets train / cand / cand2 / cand2f) whose task has the big model's top 20 graded 0–3
by Argon (or Flash), the complete listwise labels §4 hoped for. (b) g5 and g6 are done, so
silver grades most of what a reranker can promote. (c) The latency budget is relaxed: the
author accepts up to ~1 min per task, since icons are cached and only backfilled. (d) The
first stage is now F1@all-large-para-all3k-vkd2 with query-time fusion. On silver dev
(gold + g1–g6; `rerank_eval.py first`) it has hit@1 0.782, a good icon (grade ≥ 2) in its
top 5 for 94.9% of tasks, top 10 97.7%, **top 20 98.8%**: K = 20 leaves little out. Its
nDCG@5 is 0.661 there; the VLM reaches 0.808 over F1@all-large-all3k's top 20 (whose own
nDCG@5 is 0.612).

**Two families, one data path** (`scripts/train_rerank.py`, standalone like train_f1.py):

| arm | kind | what it asks |
|---|---|---|
| RR@mini | cross-encoder, mMiniLM-L12 (mmarco, 118M) | the small cross-encoder |
| RR@mini-vlm | same, VLM lists only | do the judge's lists add anything to the VLM's? |
| RR@mini-soft | same, unknown icons get the teacher's soft targets | mask vs distil the unknowns |
| RR@bge | cross-encoder, bge-reranker-v2-m3 (568M) | a strong multilingual reranker, fine-tuned |
| RR@qwen | decoder, Qwen3-Reranker-0.6B, LoRA | an LLM reranker against an encoder one |
| SET@large | 2-layer transformer over the first stage's query and top-20 icon vectors | candidates compete, ~1 ms |
| SET@large-nofs | same without the score / rank features and the residual | does it only learn to trust stage 1? |
| PW@large | same features, MLP per candidate, no attention | what competition adds |
| SET@small | SET over the small model's vectors and top 20 | can the phone's model use it? |
| RR0@mini, RR0@bge, RR0@qwen | the untrained bases | what fine-tuning adds (bge and Qwen: from their runs' base evaluation on val) |

All three base models are Apache-2.0 (checked on their model cards, 2026-12-18).

- **Lists.** A VLM row: the 20 icons the VLM saw, all graded. A judge row (85,739 graded
  pool / para / adv / mp rows, sampled per epoch): the teacher's top 20 for the row's view
  plus up to 4 graded icons it missed; known = the judge's grades and hard negatives.
  Query = the parent form when there is one; icon side = F1's icon document, cut to 192
  tokens. At 160 tokens Shows + Means + For would survive whole in every document, but most
  of the look-alike contrast, which is what a reranker needs among similar glyphs, would not.
- **Loss.** ListNet over the known icons (gains 2^g − 1), or over the whole list with 30% of
  the target from the teacher's softmax (`-soft`), plus 0.2 × a pointwise BCE (grade ≥ 2)
  for a later gate.
- **Groups.** A cross-encoder step reads 8 candidates per list (the best-graded one and a
  random draw of the known rest), as bge's own recipe trains with groups of 8–16. Full
  lists would cost ~10 h per epoch for bge on a T4 (a pair costs as much as an F1 passage:
  ~3.4k training tokens/s for an e5-large-sized model).
- **Set model.** Per candidate: its icon vector, the products with the title and parent
  query vectors, and the three first-stage scores and a rank embedding; a query token;
  self-attention over the 21 tokens; the output layer starts at zero plus α × the fused
  first-stage score, so the untrained model is exactly the first stage (checked: same val
  nDCG@5). The rows are encoded once per session with the first stage
  (`runs/vectors/<first>-<hash>.npz`, brought back to `data/private/f1/vectors/`).
- **Validation, the same for all kinds:** pool val rows (no first stage trained on them),
  each with the deployed big model's own top 20 (both views, fused by max). Base
  evaluation = the untrained model (for set models, the first stage).
- **Known risk.** The first stage trained on these training rows, so its scores there are
  better than on new text; a model that reads them (the set models) may learn to trust them
  too much. `-nofs` and dev tell.

**Scoring on the Mac** (`scripts/rerank_eval.py`; `scripts/rerank_round7_score.sh` runs it
all after the session): the dev tasks' top 20 from the first stage (checked: top 5 equal to
the stored pfuse-max ranking on all 3,230 tasks), pair scores cached per model, stored
silver rankings `<model>.v2+pfuse-max` (and `+vlm20` over the VLM's own lists; the identity
reranker reproduces 0.661 and 0.612 exactly). Dev includes Personal, so it stays on the Mac.
Measured per task (20 pairs as one batch):

| model | CPU, 4 threads | MPS |
|---|---:|---:|
| mMiniLM (118M) | 0.49 s | 0.23 s |
| bge-reranker-v2-m3 (568M) | 4.6 s | 2.2 s |
| Qwen3-Reranker-0.6B | ~12 s | 6.0 s |
| set model | 1 ms | — |

MPS agrees with CPU (max |Δ| 0.0001, same top 5 on 20–30 tasks); fp16 and larger batches
do not speed MPS up (compute-bound). All of these fit the relaxed budget; even bge would
add ~2–5 s to a backfilled icon. Scoring all of dev would take ~2 h for bge and ~5 h for
Qwen on MPS, so those two are scored on a fixed 1,000-task subset (paired against the
first stage on the same tasks), and on full dev only if one wins. In the 30-row smoke
tests the zero-shot rerankers were far below the first stage (mMiniLM 0.31, Qwen 0.45
against 0.53 on val): rerankers trained on web search do not know what makes a good
icon, so fine-tuning is the experiment.
