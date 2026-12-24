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

## 8. Session F results (2026-12-18/19)

Session F ran on account 2 (~4 h). Eight of nine arms finished; RR@qwen died at start (Kaggle's
torchao 0.10 makes its older peft raise when it builds LoRA layers). Scored on the Mac
(`rerank_round7_score.sh`; `results/rerank/2026-12-19.md`).

**Validation on Kaggle** (pool val rows, the deployed big model's top 20; its own order 0.633,
0.620 on bge's 600):

| arm | base (untrained) | best nDCG@5 | at |
|---|---:|---:|---|
| RR@bge | 0.399 | 0.559 | the last of 4 evaluations (1 epoch, 120 min; +0.002 over the third) |
| RR@mini / -soft / -vlm | 0.368 | 0.512 / 0.565 / 0.510 | epoch 1.5 / 1.75 / 1.75 of 2–3 |
| SET@large / -nofs / PW@large | 0.633 (= first stage) | 0.622 / 0.614 / 0.620 | every trained epoch below base |
| SET@small | 0.596 | 0.586 | every trained epoch below base |

**Silver dev** (gold + g1–g6, 3,230 tasks; bge on the fixed 1,000-task subset, where the first
stage has 0.663). "Blended" = w × the reranker's z-scores + (1 − w) × the first stage's,
within the list. The weight is chosen on one half of dev and scored on the other, then the
halves swap (`rerank_eval.py sweep`, stored as `~bcv`), so these are held-out numbers. The
chosen weights were 0.3–0.5.

| method | alone nDCG@5 | Δ alone | blended nDCG@5 | Δ blended [95%] | hit@1 blended |
|---|---:|---:|---:|---:|---:|
| first stage (pfuse-max) | 0.661 | — | — | — | 0.782 |
| RR0@mini (untrained) | 0.415 | −0.245 | 0.661 | +0.000 | 0.782 |
| RR@mini | 0.559 | −0.101 | 0.676 | +0.015 [+0.012, +0.018] | 0.809 |
| RR@mini-vlm | 0.562 | −0.099 | 0.675 | +0.014 [+0.011, +0.017] | 0.801 |
| RR@mini-soft | 0.590 | −0.071 | 0.678 | +0.017 [+0.014, +0.021] | 0.810 |
| RR@bge (1k) | 0.614 | −0.049 | 0.684 | +0.021 [+0.015, +0.027] | 0.812 |
| SET@large / -nofs / PW@large | 0.661 / 0.652 / 0.658 | −0.000 / −0.009 / −0.002 | — | — | — |
| SET@small (vs the small model's 0.602) | 0.598 | −0.004 | — | — | — |

The blend gains hold on every set (mini-soft: Personal +0.013, Realistic +0.021, Public
+0.029). Blending bge and mini-soft together with the first stage gives +0.023, no more than
bge alone. CPU latency per task (4 threads, 20 pairs in one batch): set model 1.2 ms, mMiniLM
0.47 s (1.1 GB RSS), bge 4.3 s (2.2 GB).

What it shows:

- **Alone, no cross-encoder reaches the dual encoder.** Fine-tuning lifts mMiniLM from 0.415
  to 0.56–0.59 and bge to 0.61, and the curves flatten within about an epoch. The first stage
  has trained for 10 epochs on more than 100k rows, distilled from several teachers. A
  cross-encoder starts from web search and sees 16.7k VLM lists and a few thousand judge lists
  per epoch.
- **But its errors are different, so a blend wins:** +0.015 to +0.021 nDCG@5 and about three
  points of hit@1 (0.782 → 0.81), held out. The untrained model adds nothing, so the
  complementary signal comes from fine-tuning. bge (568M) buys only ~0.005 over mMiniLM
  (118M) in the blend, at 9× the latency, and two rerankers add no more than one.
- **Data and target ablations hardly matter in the blend.** The judge lists add nothing over
  the VLM lists (-vlm 0.675 vs 0.676). Soft targets help a lot alone (+0.031) and little
  blended (+0.002): they pull the cross-encoder towards the first stage, which the blend
  already provides.
- **The set models learned nothing that transfers.** Every trained epoch scored below the
  untrained model (which equals the first stage) on val, and on dev they tie or lose. The
  likely reason is the known risk noted in §7: the first stage trained on these rows, so its
  vectors and scores are better on them than on new text. A model reading them learns to
  trust them, and the residual left in the labels is mostly noise. Without the score features
  (-nofs) it does worse, and without attention (PW) no better. Session G tests this directly.
- Over the VLM's own 20 icons, mMiniLM scores 0.570, against the VLM's 0.808 and
  F1@all-large-all3k's own order at 0.612. The VLM reads the glyph and the text cross-encoder
  does not.

## 9. Session G (prepared and run 2026-12-19)

Four arms the author chose after session F:

| arm | what it asks |
|---|---|
| RR@qwen | the failed arm, with the torchao fix: does an LLM reranker add more to the blend than an encoder? |
| RR@mini-res | train the correction directly: score = CE + β · z(first stage score), β learnt (init 1, its own learning rate 1e-2), instead of blending afterwards. The training lists use the shipped teacher's z-scores (F1@all-large-all3k), and val and dev use the deployed first stage's. Compare with RR@mini~bcv. If the first stage's scores are inflated on training rows, β grows and the CE learns little: the same trap as the set models, now visible in one number. |
| RR@bge-soft | bge with soft targets and a second epoch (its first was still rising slightly). Expect little in the blend (soft gave +0.002 there). |
| SET@small-oof | stacking with out-of-fold predictions: two small first stages (the -vkd2 recipe), each trained without one half of the source tasks (`train_f1.py --fold`; a task's translations, rewrites and minimal pairs go with it; the free signal, made from icon descriptions, stays whole). Every training row of the set model gets vectors from the model that never saw it. Val rows and dev use the full small model, as at test time. If SET@small-oof beats SET@small and the first stage on val, inflation was the problem. |

Caveats: the fold models still learn from teachers trained on everything (an indirect leak),
and a half-data model is weaker than the full one the set model reads at test time. Both
make the test conservative. Scoring: `rerank_round7_score.sh` (SET@small-oof and RR@mini-res
on full dev, RR@bge-soft and RR@qwen on the 1k subset; `sweep` blends all of them).

### Results

Session G ran on account 2 (~6.5 h of runs; GPU 0 sat idle for the last 4.6 h after RR@qwen failed). Three of the four arms finished. RR@qwen got
past the torchao problem and through its base evaluation, then died at its first training step:
Qwen's scores came back in fp16, and writing them into the fp32 score table failed
(`index_put`: Float vs Half). The yes − no projection was written with `.float()` on both sides,
but it ran inside `torch.autocast`, which casts every matmul to fp16 whatever its inputs. Fixed
for session H (§10): the projection now runs after autocast, and the step casts too. A CPU test
under bf16 autocast reproduces the old dtype and passes with the fix. Scored on the Mac
(`rerank_round7_score.sh`; `results/rerank/2026-12-19.md`).

**Validation on Kaggle** (pool val rows, the deployed big model's top 20; its own order 0.633,
0.620 on the 600 rows bge and Qwen use):

| arm | base (untrained) | best nDCG@5 | at |
|---|---:|---:|---|
| RR@qwen | 0.445 | — | failed at step 1 (above); the best untrained base of the three (mMiniLM 0.368, bge 0.399) |
| RR@mini-res | 0.578 (CE + 1 × z) | 0.620 | epoch 0.75 of 2, then down to 0.603; β 1 → 0.32 in the first quarter epoch, ~0.28 after |
| RR@bge-soft | 0.399 | 0.601 | the end of epoch 2, still rising (0.596 → 0.601 over the last quarter); bge after its 1 epoch: 0.559 |
| SET@small-oof | 0.596 (= the small first stage) | 0.559 | epoch 1, then lower every epoch (0.494 at epoch 5); SET@small: 0.586 |

The two fold models (`F1@all-kd-final-vkd2-oofA/-oofB`, half of the pool each) reach 0.548 and
0.541 on F1's own val, against the full small model's 0.582.

**Silver dev** (as in §8; bge on the 1,000-task subset, where the first stage has 0.663; blend
weight chosen on held-out halves):

| method | alone nDCG@5 | Δ alone | blended nDCG@5 | Δ blended [95%] | w chosen | hit@1 blended |
|---|---:|---:|---:|---:|---|---:|
| first stage (pfuse-max) | 0.661 | — | — | — | — | 0.782 |
| RR@mini (§8) | 0.559 | −0.101 | 0.676 | +0.015 [+0.012, +0.018] | 0.30 / 0.35 | 0.809 |
| RR@mini-soft (§8) | 0.590 | −0.071 | 0.678 | +0.017 [+0.014, +0.021] | 0.40 / 0.35 | 0.810 |
| **RR@mini-res** | 0.653 | −0.008 | 0.669 | +0.008 [+0.006, +0.011] | 0.50 / 0.30 | 0.795 |
| RR@bge (1k, §8) | 0.614 | −0.049 | 0.684 | +0.021 [+0.015, +0.027] | | 0.812 |
| **RR@bge-soft** (1k) | 0.647 | −0.015 | 0.688 | +0.025 [+0.018, +0.033] | 0.50 / 0.55 | 0.812 |
| SET@small (vs the small model's 0.602) | 0.598 | −0.004 | — | — | — | — |
| **SET@small-oof** (vs 0.602) | 0.568 | −0.034 | — | — | — | — |

On the same 1,000 tasks, bge-soft's blend beats mini-soft's by +0.007 nDCG@5 [+0.001, +0.013]
(Realistic +0.025), with no hit@1 gain (34 tasks won, 39 lost; `silver_paired.py`).

To read β, the pair caches give two more numbers. The CE scores' spread within a list (median
std): mini-res 0.21, mini 0.43, mini-soft 0.54. Their mean correlation with the first stage's
fused score: mini-res 0.24, mini 0.41, mini-vlm 0.42, mini-soft 0.48.

### What it shows

- **Training the correction directly loses to blending afterwards.** β did not grow, which the
  inflation trap predicted. It fell to 0.28 while the CE's spread halved, so mini-res puts a
  median share of 0.57 on the first stage (β / (β + σ_CE), IQR 0.51–0.61). The held-out sweep
  picks 0.65–0.70 for RR@mini. The CE part did become what it was meant to be: a correction,
  the least correlated with the first stage of all the CEs (0.24). Alone it comes closest to
  the first stage (0.653). Yet blended it adds half as much as RR@mini (+0.008 vs +0.015), and
  re-blending it at test time wants even more first stage (w 0.3–0.5 on the composite). The
  reason is the base it learnt against. The training lists carry the shipped teacher's
  z-scores (F1@all-large-all3k, 0.612 on dev); val and dev carry the deployed first stage's
  (0.661). So the CE learnt to fix a weaker model's mistakes, and β was fitted to that weaker
  partner. The obvious fix is a trap: ship the deployed model's own scores for the training
  rows, but it trained on those rows, so its scores there are inflated. Residual training is
  stuck between a mismatched base and an inflated one. A blend fitted afterwards, on held-out
  dev against the base it will meet at test, avoids both. **The lesson: fit a combiner against
  the model it will be combined with at test time.** This says nothing for inflation either:
  inflated training scores would have pushed β up, and it came out lower than dev wants.
- **SET@small-oof did not test inflation; it hit a different wall.** It is worse than
  SET@small, and worse each epoch. The set model reads raw icon vectors and the query × icon
  products (`SetData.batch`), not only scores. Out-of-fold training mixed two fold models'
  vector spaces, and val and dev read a third, the full model's. Encoders fine-tuned
  separately do not share coordinates, even from the same starting weights. Out-of-fold
  stacking is made for scalar predictions; applied to representations it creates a train/test
  shift, which the model learns more of the longer it trains. The fold models are also weaker
  (0.548 / 0.541 vs 0.582), so the set model also learns to trust the first stage less than the
  full model deserves. Whether inflation is why SET@small fails stays open. A clean test needs
  features that mean the same in every model: per-list z-scores, ranks, the agreement of the
  title and parent views (§10, item 3).
- **"The residual is mostly noise" (§8) was wrong.** The judge as a method reaches 0.888 and the
  VLM 0.808 against the first stage's 0.661, so there is a lot left to learn. The set models'
  inputs do not carry it. A second stage has to see something the first did not: the tokens of
  task and icon together (the cross-encoders, which all help in the blend), or the glyph (the
  VLM, far ahead of everything text-only).
- **bge-soft: the soft-target pattern again.** Soft targets (plus the second epoch: the two are
  confounded) lift bge a lot alone (0.614 → 0.647) and little blended (+0.004), as with
  mMiniLM (+0.031 alone, +0.002 blended). The better a reranker is alone, the more weight
  the blend gives it (0.50–0.55 for bge-soft, 0.30–0.40 for the mMiniLM arms). bge-soft is
  the best blend so far, but only by 0.007 over mini-soft on the same tasks, at 9× the latency
  (4.3 s vs 0.47 s on CPU) and twice the memory.
- **Qwen: no answer yet.** Its untrained base is the best of the three, which is promising for
  an LLM reranker, but whether it adds more to the blend than an encoder is session H's question.

## 10. What next (2026-12-19)

1. **Session H (Kaggle, both GPUs in parallel): ran 2026-12-19/20, both runs diverged.**
   RR@qwen with the dtype fix on GPU 0, RR@qwen-soft (unknown icons get the teacher's soft
   targets, as bge-soft did) on GPU 1. The dtype fix held: both trained, at 4.7 s per step.
   By the first evaluation (step 1044, a quarter epoch) val nDCG@5 had risen from the
   untrained 0.445 to **0.522** (mask) and **0.535** (soft). For comparison, RR@mini reached
   0.512 only after 1.5 epochs, mini-soft 0.565 after 1.75, and bge 0.559 after one epoch,
   so Qwen was learning faster than any of them. Then the BCE term jumped: 0.6 → 6.1 within
   100 steps around step 700 (soft), 0.6 → 1.8–2.8 around step 1,200 (mask). ListNet stayed
   flat at ~1.95. After 51 non-finite losses each run stopped itself, at steps ~1,450 and
   ~1,750. The likely cause is fp16. Both loss terms are finite for finite scores, so the
   scores themselves went non-finite. Qwen3 was trained in bf16, the T4 runs autocast in
   fp16, and large activations overflow it. The BCE jump is the scores' absolute level
   blowing up. ListNet does not see a common shift of all scores, so it did not move.
   Nothing was saved: no run wrote done.json, `ks.finish()` returned early, and
   `ks.end_session()` refused to end the session. So the best checkpoints (step 1044) were
   lost, and the GPUs would have idled until morning.

   **Session H2** reruns both arms with three changes (train_rerank.py, 2026-12-20). First,
   a batch whose fp16 scores are not finite is scored again in fp32, and the run moves to
   fp32 for good if that keeps happening or the AMP scaler's scale falls below 1. Second,
   Qwen's BCE weight is 0: BCE is the only term that sees the absolute level, and nothing
   uses it (the blend reads per-list z-scores, the gate the first stage's z). Third, the
   learning rate is halved, 2e-4 → 1e-4. The step lines now log |s|, the scaler's scale,
   skipped steps and fp32 retries. The session also saves and ends itself in any state
   (f1-kaggle-run.md §3). Cells in [kaggle-next-session.md](kaggle-next-session.md).
   Scored on the 1k subset, blended, and set against mini-soft and bge-soft.
   **H2 ran 2026-12-20/21; both runs finished** (fp32 from step 440, a third of an epoch):
   §11.
2. **The newest models in Emacs. Built 2026-12-19** (deployment.md "Format 2"): a format-2
   bundle, F1@all-large-para-all3k-vkd2 with two views fused by max + RR@mini-soft over its
   top 20, w 0.40 fitted on all of dev, the gate on the first stage's full-list z (best AUC
   and calibration of three signals; still 100% shown at P ≥ 0.2). Silver dev 0.679 / 0.812;
   the ONNX bundle agrees with PyTorch on 99.3% of top-1s (300 dev tasks), silver unchanged.
   Left for the author: the HF upload and the copy into the agenda. The plan as it was:
   the agenda still ran F1@all-large-all3k (2026-11-22) with one view. Next: the first stage F1@all-large-para-all3k-vkd2, its two views fused by max,
   blended with RR@mini-soft (w ≈ 0.4), and the gate refitted on the blend. The runner
   (agentic-org-planner) learns a second ONNX graph. The work is in a fresh session, from
   [export-blend-handoff.md](export-blend-handoff.md). Default reranker: mini-soft. bge-soft
   only if scoring on full dev (~2 h of MPS) confirms it and its 4.3 s per task is accepted.
   Qwen (session H2, §11) ties bge-soft in the blend at 10 s and 4.7 GB per task, so it does
   not replace mini-soft.
3. **The clean inflation test, as a learned blend** (Mac CPU, seconds; good as an author
   exercise in PyTorch). It is a small listwise model (ListNet) over per-candidate scalar
   features:
   - the first stage's z-scores (title, parent, fused);
   - the rank;
   - whether the two views agree;
   - optionally the cross-encoders' z-scores.

   It is cross-fitted on dev halves, like the sweep. Two uses:
   - (a) Train it on pool rows with the fold models' z-scores (scalars mean the same across
     models), then score dev with the full model's. If it beats the first stage, inflation
     was what sank the set models.
   - (b) On dev with mini-soft + bge-soft + Qwen, it replaces the grid-searched weight and
     may combine several rerankers where a plain average did not (§8: +0.023, no more than
     bge alone).
4. **Further, in the author's order when picked up** (each is a self-contained exercise):
   - **A glyph-aware second stage.** The text CE reaches 0.570 on the VLM's lists, against the
     VLM's 0.808: the gap is the glyph. Options: give the CE I1 glyph vectors as a feature, or
     train a small image-text reranker on the VLM's lists.
   - **Late interaction** (Design B, §3), never built.
   - **A gate from the CE's BCE head** instead of the blend's z-margin, once human labels
     exist.

## 11. Session H2 (run 2026-12-20/21)

Two arms, one per T4, each capped at 270 min: RR@qwen (unknown icons masked) and RR@qwen-soft
(unknown icons get the teacher's soft targets). Both ran with the three changes of §10: fp32
fallback, BCE weight 0, lr 1e-4. Both finished, wrote done.json, and reached the bucket.
Scored on the Mac (`rerank_round7_score.sh`; `results/rerank/2026-12-21.md`), on the fixed
1,000-task subset like bge.

**What happened to fp16.** This time no score went non-finite: 0 fp32 retries, and |s| stayed
at or below 3 throughout (mean 0.6–1.2), with BCE off. Instead, between steps 420 and 440 both
runs skipped 9–13 optimizer steps in a row (inf gradients). The AMP scaler halved its scale
each time, from 256 (soft) and 4,096 (mask) down to 0.5, and at step 440 both runs switched to
fp32 for good. The same step in both runs, with the same seed and so the same batches, points
to particular batches overflowing the backward pass, not to a slow drift of the scores' level.
§10's diagnosis was half right: fp16 was the cause, but here the overflow was in the
gradients, with the scores bounded. Qwen3 was trained in bf16, and the T4 has no bf16.
The fallback did its job: both runs went on without a NaN. The cost: fp32 on a T4 is ~2.6×
slower (4.9 → ~13 s/step). At the cap the runs had done a third of an epoch (1,393 and 1,440
of 4,176 steps), and the last evaluation was the best in both, so both were still rising.

**Validation on Kaggle** (the 600 pool val rows; the deployed big model's own order 0.620 there):

| arm | base (untrained) | step 1044 | last (best) | epoch |
|---|---:|---:|---:|---:|
| RR@qwen | 0.445 | 0.522 | 0.545 (step 1,393) | 0.33 |
| RR@qwen-soft | 0.445 | 0.555 | 0.560 (step 1,440) | 0.34 |

For comparison: session H's mask run also had 0.522 at step 1044, at twice the learning rate;
mini-soft reached 0.565 after 1.75 epochs, bge 0.559 after 1, bge-soft 0.601 after 2.

**Silver dev, the 1,000-task subset** (gold + g1–g6; the first stage has 0.663 there; blend
weight chosen on held-out halves, `~bcv`):

| method | alone nDCG@5 | Δ alone | blended nDCG@5 | Δ blended [95%] | w chosen | hit@1 blended |
|---|---:|---:|---:|---:|---|---:|
| RR@bge (§8) | 0.614 | −0.049 | 0.684 | +0.021 [+0.015, +0.027] | | 0.812 |
| RR@bge-soft (§9) | 0.647 | −0.015 | 0.688 | +0.025 [+0.018, +0.033] | 0.50 / 0.55 | 0.812 |
| **RR@qwen** | 0.616 | −0.047 | 0.683 | +0.020 [+0.013, +0.027] | 0.45 / 0.50 | 0.809 |
| **RR@qwen-soft** | 0.639 | −0.024 | 0.687 | +0.025 [+0.018, +0.031] | 0.40 / 0.50 | 0.810 |

Paired, on the same tasks (`silver_paired.py`, blended rankings; mini-soft's from full dev,
restricted to the subset):

| A vs B | Δ nDCG@5 [95%] | Personal | Realistic | hit@1 A / B only |
|---|---:|---:|---:|---:|
| qwen-soft vs mini-soft | +0.006 [−0.000, +0.012] | +0.006 [−0.003, +0.016] | +0.020 [+0.003, +0.040] | 41 / 48 (p 0.53) |
| qwen vs mini-soft | +0.002 [−0.005, +0.009] | +0.002 [−0.009, +0.011] | +0.031 [+0.013, +0.050] | 42 / 50 (p 0.47) |
| qwen-soft vs bge-soft | −0.001 [−0.008, +0.005] | +0.003 [−0.008, +0.013] | −0.005 [−0.024, +0.015] | 46 / 48 (p 0.92) |
| qwen-soft vs qwen | +0.004 [+0.000, +0.008] | +0.005 [−0.001, +0.011] | −0.011 [−0.025, +0.001] | 19 / 18 |

CPU latency per task (4 threads, 20 pairs in one batch): Qwen 10.1 s p50 (11.0 s p95), 4.67 GB
peak RSS. mMiniLM: 0.47 s and 1.1 GB; bge: 4.3 s and 2.2 GB.

### What it shows

- **Per step, Qwen learns fastest.** After a third of an epoch, Qwen alone equals bge after a
  full epoch (0.616 vs 0.614 on the subset), and qwen-soft is close to bge-soft after two
  (0.639 vs 0.647). Its untrained base was also the best of the three (0.445, against 0.399
  and 0.368). An LLM reranker is the most sample-efficient starting point here.
- **In the blend, model size stops mattering.** Three very different second stages blend to
  about the same place: mMiniLM (118M encoder) +0.015 to +0.017, bge (568M encoder) +0.021 to
  +0.025, Qwen (0.6B decoder, LoRA) +0.020 to +0.025. qwen-soft and bge-soft tie exactly
  (−0.001, hit@1 46 / 48). What a text cross-encoder adds to the dual encoder seems capped by
  what text can see. The VLM, which sees the glyph, adds +0.196 over its lists (§8, §9). The
  next real gain is more likely a glyph-aware second stage (§10 item 4) than a bigger text
  model.
- **Soft targets, the same pattern a third time.** Alone they add +0.023 (0.616 → 0.639); in
  the blend, +0.004. The same as mMiniLM (+0.031 / +0.002) and bge (+0.033 / +0.004, with a
  second epoch). Soft targets pull a reranker towards the first stage, and the blend already
  provides that.
- **Realistic is the one place Qwen beats mini-soft clearly** (+0.020 and +0.031). Realistic
  is the set closest to the agenda's tasks. But the intervals are wide, Personal shows nothing (+0.006, +0.002), and the two Qwen arms disagree
  there (qwen-soft vs qwen −0.011). A hint to check on human labels, not a result.
- **Undertrained, and a full epoch does not fit.** In fp32 one epoch is ~15 h, more than a
  12 h Kaggle session. In fp16 it would be ~5.7 h, but fp16 overflows. Finishing it would be
  for learning (e.g. a loss-scaling or clamping study of bf16-trained models on fp16
  hardware), not for the agenda: the blend has already caught up with bge-soft, and bge's
  second epoch (with soft targets) added only +0.004 to its blend.

### The verdict for the export: mini-soft stays

- **Gain:** over mini-soft, qwen-soft adds +0.006 nDCG@5 (interval touching 0) and nothing in
  hit@1 (41 / 48). This is the same as bge-soft's +0.007, already judged not worth its cost
  (§9, export-blend-handoff.md).
- **Cost:** 10 s per task on CPU (21× mini-soft) and 4.7 GB peak RSS (vs 1.1 GB), on top of
  the first stage. The ~1 min budget (§7) allows the time. The memory is the problem: the big
  model must not burden a busy 16 GB Mac (deployment.md "Two models").
- **Against bge-soft:** a tie, at more than twice bge's time and memory. If any reranker ever
  replaces mini-soft, it is bge-soft first, after scoring on full dev.
- **Export:** Qwen would need a new export path (a decoder with merged LoRA, the yes/no logits
  at the last token), and fp16 ONNX risks the same overflow.

So the format-2 bundle stays as built (first stage + RR@mini-soft, w 0.40). Next: §10 items 3
and 4 stand. Item 3(b), the learned blend, now has three rerankers' pair scores on the 1k
subset (mini-soft, bge-soft, Qwen). If combining them helps at all, that is where it would
show.

## 12. Session I: a second stage that sees the glyph (prepared 2026-12-21)

§8–11 left one pattern: three text rerankers of very different size and kind blend to about
the same place (+0.015 to +0.025 nDCG@5), while the VLM, which looks at the glyph images,
reorders the same lists far better (0.808 vs 0.612). Every trained model reads only the
icons' descriptions. Session I asks whether the glyph is the missing signal (§10 item 4),
from two sides, each with a clean comparison. Cells: [kaggle-next-session.md](kaggle-next-session.md).

| arm | what it is | compared with |
|---|---|---|
| GLY@sb | SigLIP 2 base: task text tower against frozen glyph vectors; the text tower is fine-tuned on mini-soft's lists and loss (full lists, 32 per step, 5 epochs, lr 2e-5) | its untrained base (zero-shot SigLIP) |
| GLY@sb-img | + the last 4 of 12 vision blocks trained (lr 1e-5; their inputs cached once per glyph; 8 lists per step, 2 epochs) | GLY@sb: does adapting the image side to glyphs help? |
| GLY@sb-vlm | GLY@sb on the VLM lists only (graded looking at the glyphs; the judge read descriptions), 8 epochs | GLY@sb: which labels carry the glyph signal |
| GLY@so | SigLIP 2 so400m text tower (lr 1e-5) | GLY@sb: does tower size matter? |
| RR@mini-soft-gly | mini-soft's exact recipe, plus 4 picture tokens: the glyph's SigLIP 2 base vector → MLP (projector, lr 1e-3, last layer zero-initialised) → 4 input embeddings added to 4 `<mask>` tokens at the start of the icon document | RR@mini-soft: the only change is the glyph |
| RR@mini-soft-glyshuf | the same, each icon given another icon's glyph (a fixed derangement) | rules out "4 more tokens and a projector" |

**Scoring.** All on full dev (SigLIP scores a task in ~17 ms on MPS). `sweep` blends each with
the first stage; the new `sweep3` adds each to the deployed blend (first stage + mini-soft),
both weights chosen on held-out halves, and compares it paired with mini-soft's own two-way
blend on the same tasks.

**Step 0 (Mac, 2026-12-21): zero-shot SigLIP 2 base** as a second stage over the first stage's
top 20 (`GLY0@sb`, glyph vectors from method I1):

| | nDCG@5 alone | two-way blend | three-way (with mini-soft) vs mini-soft's blend |
|---|---:|---:|---:|
| cased input (as method I1) | 0.413 | +0.001 [−0.000, +0.002] | −0.000 [−0.001, +0.001] |
| lowercased (as SigLIP 2 was trained) | **0.437** | +0.002 [+0.000, +0.004] | +0.000 [−0.001, +0.001] |

- Zero-shot SigLIP alone matches untrained mMiniLM (0.415) at a fraction of the cost, but
  adds nothing to the deployed blend. Untrained mMiniLM added nothing either (§8) and +0.017
  after fine-tuning, so training is the test.
- **Lowercasing is worth +0.024 alone.** SigLIP 2 was trained on lowercased text; method I1
  (`tcr/methods/image.py`) never lowercased, so its numbers since 2026-11-17 understate it.
  The glyph scorer lowercases; I1 itself is unchanged (its cached query vectors would change).

**Reading the results.** The glyph helps if RR@mini-soft-gly beats both RR@mini-soft and the
shuffle control (val and blended dev), or if a GLY arm adds ≥ +0.005 nDCG@5 (interval above
0) in `sweep3`. Then, and only then, a format-3 bundle (deployment cost: GLY@sb's text tower
is ~1.1 GB in fp32, mostly its 256k-token embedding table; the picture tokens add nothing to
mini-soft's cost but a lookup and a small MLP).

**Engineering notes.** SigLIP's layout differs between transformers 4 (Kaggle) and 5 (Mac);
the code handles both, and a run ships its own tokenizer so both read the same tokens. The
vision tail run over cached block inputs reproduces the whole tower exactly (max |Δcos|
0.0000 on the Mac in fp32). On the Mac's CPU, caching all glyphs' block inputs at batch 64
held ~3 GB of activations and the memory watchdog paused the smoke test; the batch is 16 on
CPU. `kaggle_session.py` now routes `GLY@` runs to train_rerank.py.

### Results (run 2026-12-21/22, scored 2026-12-22)

All six runs finished on Kaggle (none hit its cap; GLY@sb-img stopped at its 2 epochs with
its last evaluation the best). Scored on full dev on the Mac (`rerank_round7_score.sh
cheap`; `results/rerank/2026-12-22.md`).

**Validation on Kaggle** (the same 1,000 pool val lists for every run; the first stage has
0.633 there):

| arm | base | best | at | train min |
|---|---:|---:|---|---:|
| RR@mini-soft (session F) | 0.368 | 0.565 | 1.75 epochs | |
| RR@mini-soft-gly | 0.365 | 0.570 | 2 epochs | 46 |
| RR@mini-soft-glyshuf | 0.365 | 0.568 | 2 epochs | 45 |
| GLY@sb | 0.384 | 0.599 | 4.75 of 5 epochs (flat from 3) | 11 |
| GLY@sb-img | 0.384 | 0.614 | 2 of 2 epochs (still rising) | 83 |
| GLY@sb-vlm | 0.384 | 0.529 | 4.5 of 8 epochs | 6 |
| GLY@so | 0.421 | 0.616 | 4.75 of 5 epochs (flat from 4) | 45 |

**Silver dev, all 3,230 tasks** (gold + g1–g6; the first stage 0.661 / hit@1 0.782):

| method | alone nDCG@5 | judged@1 | two-way `~bcv` | Δ vs first [95%] | three-way `~bcv3` (+ mini-soft) | Δ vs mini-soft's `~bcv` [95%] | hit@1 w / l | CPU ms / GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RR@mini-soft | 0.590 | 0.943 | 0.678 | +0.017 [+0.014, +0.021] | — | — | | 472 / 1.1 |
| RR@mini-soft-gly | 0.592 | 0.938 | 0.679 | +0.018 | 0.679 | +0.001 [−0.000, +0.002] | 31 / 26 | 592 / 1.1 |
| RR@mini-soft-glyshuf | 0.591 | 0.941 | 0.679 | +0.018 | 0.679 | +0.001 [−0.000, +0.003] | 34 / 20 | |
| GLY0@sb (zero-shot) | 0.437 | 0.887 | 0.663 | +0.002 | 0.678 | +0.000 [−0.001, +0.001] | 32 / 21 | |
| GLY@sb | 0.608 | 0.936 | 0.684 | +0.023 | 0.689 | +0.011 [+0.008, +0.015] | 141 / 91 | 43 / 1.2 |
| GLY@sb-img | 0.628 | 0.949 | 0.685 | +0.024 | 0.691 | +0.012 [+0.009, +0.015] | 129 / 78 | ≈ GLY@sb |
| GLY@sb-vlm | 0.588 | 0.931 | 0.677 | +0.016 | 0.686 | +0.008 [+0.005, +0.011] | 110 / 66 | ≈ GLY@sb |
| **GLY@so** | 0.627 | 0.940 | **0.690** | +0.029 [+0.025, +0.033] | **0.695** | **+0.017 [+0.014, +0.020]** | 144 / 85 | 230 / 2.4 |

For scale: on the 1k subset bge-soft blends to 0.688 and qwen-soft to 0.687 (§11), at 4.3 s
and 10 s per task.

Paired, per eval set (`silver_paired.py`):

| A vs B | Δ nDCG@5 [95%] | Personal | Realistic | hit@1 A / B only |
|---|---:|---:|---:|---:|
| GLY@so + mini-soft (`~bcv3`) vs mini-soft (`~bcv`) | +0.017 [+0.014, +0.020] | +0.011 [+0.007, +0.016] | +0.015 [+0.005, +0.025] | 144 / 85 |
| GLY@so `~bcv` vs mini-soft `~bcv` (a swap) | +0.012 [+0.008, +0.016] | +0.008 [+0.002, +0.014] | +0.007 [−0.005, +0.019] | 168 / 133 |
| GLY@so vs mini-soft, alone | +0.037 [+0.029, +0.045] | +0.029 [+0.017, +0.040] | +0.013 [−0.012, +0.038] | 468 / 364 |
| mini-soft-gly vs glyshuf, alone | +0.001 [−0.001, +0.003] | +0.000 | +0.000 | 64 / 51 |
| mini-soft-gly vs glyshuf, `~bcv` | −0.001 [−0.002, +0.001] | −0.001 | +0.002 | 18 / 28 |

### What it shows

- **The glyph helps, through its own tower.** By §12's rule, every trained GLY arm adds to the
  deployed blend with its interval above 0. GLY@so adds +0.017 nDCG@5 (hit@1 144 / 85), on
  Personal and Realistic both. That is three times the margin by which bge-soft or Qwen beat
  mini-soft (+0.006 / +0.007), and it costs 230 ms. GLY@so on its own, blended with the first
  stage, beats every text reranker's blend, the big ones on the subset included. Alone it reorders
  the top 20 better than any text cross-encoder (0.627 against mini-soft's 0.590 and
  bge-soft's 0.647 on the subset). It does this with no description at all: a task's text
  against a frozen picture vector. A text CE and the glyph tower see different things, and
  that is why the three-way blend gains where adding a second text CE did not (§8).
- **Picture tokens add nothing, and the reason is not that they were ignored.** gly = glyshuf
  = mini-soft, alone and blended. The projector did not stay at its zero start. Its output
  per token has a norm of 5.3 (gly) and 11.1 (glyshuf), against 2.2 for an mMiniLM word
  embedding. Its per-icon part (the output minus its mean over icons) has a norm of 1.9 and
  1.5, about one word embedding. So both arms feed the CE a distinct vector per icon, and a
  shuffled glyph is just as distinct. Whatever the CE drew from the tokens, an icon's
  identity serves it as well as its picture. A 118M text CE that already reads a description
  of the glyph gets nothing new from a compressed SigLIP vector of it. The same vector,
  matched by SigLIP's own text tower, does carry it.
- **Size and the image side.** so400m over base: +0.006 in the blend, +0.019 alone. Training
  the last 4 vision blocks: +0.001 in the blend, +0.020 alone, at 2 epochs and still rising.
  The VLM lists alone (16.7k rows) teach less than the full pool (32.7k), 0.588 vs 0.608.
  At equal row counts it is unknown which labels carry the glyph better.
- **Zero-shot is not the test, again.** GLY0@sb added nothing (+0.000); trained, +0.011. The
  same as mMiniLM (§8).
- **Is it the glyph or the icon's identity?** The picture-token result raises the question
  for GLY too. With frozen glyph vectors, a text tower could in principle learn to point at
  2,862 nearly orthogonal vectors as class labels. The control is GLY@sb with shuffled glyph
  vectors (the derangement the CE control used). Zero-shot SigLIP's 0.437 says the vectors
  carry meaning, but only the control can say how much of the trained gain is the picture.

## 13. The learned blend (§10 item 3b, built and run 2026-12-22)

`scripts/learned_blend.py`, Mac CPU, seconds to minutes per variant. Every candidate in the
first stage's top 20 gets a row of scalars:
- the first stage's own: z(fused), z(title view), z(parent view), the raw fused cosine and
  its gap to the top-1, rank, which view won and by how much, whether the task has a
  parent, and the full-catalog confidence (max − mean) / std;
- the icon's usefulness prior;
- each reranker's z-score within the list.

A per-candidate scorer turns the row into a score: linear, or an MLP (2 × 32, GELU, dropout
0.1). It is trained with ListNet against the silver grades, full-batch AdamW, the step count
set on an inner 15% split, and 5 seeds averaged. It is cross-fitted on the same dev halves
as `sweep`/`sweep3`, so every number is held out and comparable with `~bcv` / `~bcv3`.
Stored as `LB@<variant>.v2+pfuse-max~cf`; report `results/rerank/2026-12-22-lblend.md`.

| variant | features | n | nDCG@5 | hit@1 | Δ vs mini-soft `~bcv` (deployed) [95%] | Δ vs GLY@so `~bcv3` [95%] |
|---|---|---:|---:|---:|---:|---:|
| lin2 | z(fused), mini-soft | 3230 | 0.679 | 0.813 | +0.000 [−0.000, +0.001] | |
| mlp-first | first-stage features + prior | 3230 | 0.663 | 0.785 | −0.016 (vs first: +0.002) | |
| lin3-so | z(fused), mini-soft, GLY@so | 3230 | 0.696 | 0.832 | +0.018 [+0.015, +0.021] | +0.001 [−0.000, +0.002] |
| mlp-so | first-stage + prior + mini-soft + GLY@so | 3230 | 0.698 | 0.833 | +0.020 [+0.017, +0.024] | +0.003 [+0.001, +0.005] |
| lin-all-so | z(fused) + all 9 full-dev rerankers | 3230 | 0.699 | 0.838 | +0.021 [+0.017, +0.025] | +0.004 [+0.001, +0.006] |
| **mlp-all-so** | first-stage + prior + all 9 | 3230 | **0.702** | 0.833 | **+0.024 [+0.020, +0.028]** | +0.007 [+0.004, +0.010] |
| lin-sub1k-so | z(fused), mini-soft, GLY@so, bge-soft, qwen-soft | 1000 | 0.710 | 0.844 | +0.029 [+0.022, +0.036] | +0.013 [+0.008, +0.019] |
| mlp-sub1k-so | first-stage + prior + those 5 | 1000 | 0.708 | 0.848 | +0.027 [+0.019, +0.035] | +0.011 [+0.005, +0.018] |

judged@1 stays at 0.988–0.992 for every variant (0.991 for the first stage), so the learned
blends do not climb by picking icons the judge never saw.

### What it shows

- **The grid search left nothing on the table.** A learned linear blend lands exactly where
  the grid did: lin2 vs `~bcv` +0.0004, lin3-so vs `~bcv3` +0.0009. This is also the
  pipeline's check. Its weights (standardized): first stage 0.32, GLY@so 0.26, mini-soft
  0.17.
- **Nonlinearity adds little.** The MLP over the same inputs adds +0.002 (mlp-so vs lin3-so),
  and +0.003 when all rerankers are in. The first stage's own features reorder nothing alone
  (mlp-first +0.002 over the first stage): its rank, view agreement, confidence and the
  icon prior carry no signal that its cosine does not. That answers 3(b)'s question for
  this data: a linear z-score blend is the right deployable form.
- **Stacking text rerankers now pays, because the glyph is there.** In §8 a second text CE
  added nothing over the first. With GLY@so in the blend, the linear stack of every
  full-dev reranker adds +0.004 over the three-way blend. On the 1k subset, bge-soft and
  qwen-soft add +0.013 (lin-sub1k-so: Qwen's weight 0.21, as large as GLY@so's). The
  ceiling on this subset is 0.710 against the deployed 0.681, but at ~15 s per task and up
  to 9 GB with all three loaded (Qwen + bge + GLY@so), well beyond the agenda's budget.
- **The deployable gain is the GLY tower.** first + mini-soft + GLY@so (3 weights, linear) =
  0.696, +0.018 over what the agenda runs, for +230 ms and +2.4 GB (fp32; GLY@sb: +0.011 for
  43 ms and 1.2 GB). Most of the learned blend's gain is that one model.
- **A caveat on reading permutation importance.** In the MLPs the first stage's z(fused)
  scores ~0: shuffling one of six near-copies of the same cosine (z(fused), z(title),
  z(parent), raw fused, gap to top-1, rank) leaves the others to carry it. The linear
  weights tell the truer story (first stage 0.32). Correlated features hide each other from
  this measure.

### Next

1. **The GLY shuffle control** (Kaggle, ~15 min on one T4): GLY@sb with the glyph vectors
   deranged across icons, as the picture-token control was. If it matches GLY@sb, the gain
   is icon identity learned from the training lists, not the picture. That must be settled
   before the glyph tower goes into the agenda. Prepared as session J (§14).
2. **If the control fails** (the shuffled run is clearly worse): a format-3 bundle. The first
   stage + mini-soft + GLY@so (or GLY@sb if memory decides), blended linearly with weights
   fitted on all of dev (`rerank_eval.py deploy` grows a third input), and the gate refitted.
   The GLY text tower exports to ONNX. Its icon side is a fixed matrix of glyph vectors
   shipped in the bundle, so no image tower runs in the agenda.
3. **The glyph tower, pushed** (one Kaggle session): so400m with the last vision blocks
   trained, for more epochs (sb-img was still rising). Image-side training added +0.020 alone
   but only +0.001 in the blend, so this is for learning more than for the agenda.

## 14. Session J: picture or identity, and the glyph tower pushed (prepared 2026-12-22)

§13's item 1 with item 3 in the same session. Cells: [kaggle-next-session.md](kaggle-next-session.md).

| arm | what it is | compared with |
|---|---|---|
| GLY@sb-shuf | GLY@sb with each icon given another icon's glyph vector (the derangement of RR@mini-soft-glyshuf, seed 0; the same training order as GLY@sb) | GLY@sb |
| GLY@so-shuf | the same for GLY@so, the model meant for a format-3 bundle | GLY@so |
| GLY@sb-s1 | GLY@sb with seed 1 (another list order) | GLY@sb: how far two runs of one recipe land apart |
| GLY@so-img | GLY@so plus its last 4 of 27 vision blocks trained (lr 1e-5, cached block inputs, 8 lists per step, 3 epochs; the blocks checkpointed to fit a T4) | GLY@so, and GLY@sb-img vs GLY@sb |

**Why a control is needed.** With frozen glyph vectors, a text tower can learn which tasks
go with which of 2,862 nearly orthogonal vectors, as a 2,862-way classifier, without using
what the vectors show. The picture-token CE did exactly that (§12). The shuffled arm keeps
everything but the link between an icon and its picture. Zero-shot it starts lower (0.19 on
the Mac smoke run against GLY@sb's 0.38), so the question is where training takes it.

**The reading rule (fixed before the results).** For each pair (sb, so), compare the shuffled
arm's `sweep3` gain over mini-soft's blend, paired, with the unshuffled run's.
- **The picture matters** if the shuffled arm adds clearly less: the paired Δ (shuffled −
  unshuffled, both `~bcv3`) has its interval below 0 and is larger than the gap between
  GLY@sb and GLY@sb-s1.
- **Identity** if it adds about as much (within the seed gap). GLY would still help the agenda,
  since dev's tasks are unseen and a learned per-icon classifier generalizes to new tasks. But
  the story changes, and a cheaper text-only classifier over the first stage's vectors might
  do the same (the set models over frozen vectors did not, §9, which makes this unlikely).
- In between (the shuffled arm keeps part of the gain): the gain splits into picture and
  identity, and the split is what gets reported.

GLY@so-img is read alone and in `sweep3` against GLY@so. Image-side training added +0.020
alone on base but only +0.001 in the blend (§12), so a gain in the blend is not expected.

**Engineering.** `GlyphScorer` deranges fixed glyph vectors when `glyph_shuffle` is set (it
refuses it with a trained vision tail). A run saves the shuffled matrix under the original
names, so the Mac scores it as trained (checked on the smoke run). `GlyphTail` recomputes its
blocks in backward when `checkpointing` is set. Same outputs and gradients as without
(tested); estimated ~13 of the T4's 15 GB for so400m at 8 lists, against ~19 GB without.

### Results (run and scored 2026-12-22)

All four runs finished on Kaggle. GLY@so-img hit its 360-min cap at step 12,200 of 12,264
(2.98 epochs), with its last evaluation the best. GLY@sb-shuf stopped on patience at 4.25
epochs. Scored on full dev on the Mac (`rerank_round7_score.sh cheap`;
`results/rerank/2026-12-22.md`); paired numbers from `silver_paired.py`.

**Validation on Kaggle** (the same 1,000 pool val lists; the first stage has 0.633 there;
session I's runs for reference):

| arm | base | best | at | train min | peak GB |
|---|---:|---:|---|---:|---:|
| GLY@sb (I) | 0.384 | 0.599 | 4.75 of 5 epochs | 11 | 3.6 |
| GLY@sb-s1 | 0.384 | 0.595 | 4 of 5 | 11 | 2.9 |
| GLY@sb-shuf | 0.245 | 0.551 | 3.25 (stopped at 4.25) | 10 | 3.6 |
| GLY@sb-img (I) | 0.384 | 0.614 | 2 of 2 | 83 | 9.9 |
| GLY@so (I) | 0.421 | 0.616 | 4.75 of 5 | 45 | 10.4 |
| GLY@so-shuf | 0.247 | 0.556 | 5 of 5 | 50 | 10.4 |
| **GLY@so-img** | 0.421 | **0.651** | 2.98 of 3 (cap; +0.002 per quarter epoch at the end) | 361 | 12.9 |

**Silver dev, all 3,230 tasks** (gold + g1–g6; the first stage 0.661 / hit@1 0.782; mini-soft's
two-way blend, what the agenda runs, 0.678):

| method | alone nDCG@5 | judged@1 | two-way `~bcv` | Δ vs first | three-way `~bcv3` (+ mini-soft) | Δ vs mini-soft's `~bcv` [95%] | hit@1 w / l |
|---|---:|---:|---:|---:|---:|---:|---:|
| GLY@sb (I) | 0.608 | 0.936 | 0.684 | +0.023 | 0.689 | +0.011 [+0.008, +0.015] | 141 / 91 |
| GLY@sb-s1 | 0.611 | 0.940 | 0.683 | +0.022 | 0.690 | +0.012 [+0.009, +0.014] | 104 / 54 |
| GLY@sb-shuf | 0.548 | 0.904 | 0.673 | +0.012 | 0.684 | +0.006 [+0.003, +0.008] | 95 / 61 |
| GLY@so (I) | 0.627 | 0.940 | 0.690 | +0.029 | 0.695 | +0.017 [+0.014, +0.020] | 144 / 85 |
| GLY@so-shuf | 0.552 | 0.903 | 0.675 | +0.014 | 0.683 | +0.005 [+0.002, +0.007] | 102 / 78 |
| **GLY@so-img** | **0.664** | 0.965 | **0.697** | +0.036 [+0.032, +0.041] | **0.700** | **+0.021 [+0.018, +0.025]** | 193 / 106 |

Paired, per eval set:

| A vs B | view | Δ nDCG@5 [95%] | Personal | Realistic | hit@1 A / B only |
|---|---|---:|---:|---:|---:|
| sb-shuf vs sb | alone | −0.060 [−0.067, −0.053] | −0.046 | −0.092 | 315 / 550 |
| so-shuf vs so | alone | −0.075 [−0.082, −0.068] | −0.067 | −0.096 | 296 / 577 |
| sb-s1 vs sb | alone | +0.003 [−0.001, +0.007] | +0.006 | +0.001 | 209 / 223 |
| sb-shuf vs sb | `~bcv3` | **−0.005 [−0.009, −0.003]** | −0.001 [−0.006, +0.004] | −0.011 [−0.020, −0.002] | 100 / 116 |
| so-shuf vs so | `~bcv3` | **−0.012 [−0.015, −0.009]** | −0.009 [−0.014, −0.005] | −0.012 [−0.021, −0.003] | 92 / 127 |
| sb-s1 vs sb | `~bcv3` | +0.000 [−0.002, +0.003] | +0.004 | +0.002 | 64 / 64 |
| so-img vs so | alone | +0.037 [+0.032, +0.042] | +0.035 | +0.045 | 316 / 183 |
| so-img vs so | `~bcv` | +0.007 [+0.004, +0.010] | +0.002 | +0.014 | 115 / 87 |
| so-img vs so | `~bcv3` | +0.004 [+0.001, +0.007] | −0.001 | +0.010 | 117 / 89 |
| so-img vs the first stage | alone | +0.003 [−0.004, +0.010] | −0.026 [−0.036, −0.015] | +0.000 | 354 / 324 |
| so-img `~bcv3` vs so-img `~bcv` (what mini-soft adds) | | +0.003 [+0.000, +0.005] | −0.000 | +0.004 | 77 / 53 |
| so-img `~bcv` vs mini-soft `~bcv` (a swap) | | +0.019 [+0.015, +0.023] | +0.010 [+0.004, +0.016] | +0.021 [+0.007, +0.035] | 187 / 124 |

### What it shows

- **The picture matters: by the reading rule, for both towers.** Shuffling the glyph vectors
  costs −0.005 (sb) and −0.012 (so) in the three-way blend, intervals below 0. Two runs of
  one recipe land +0.000 apart there (sb vs sb-s1), and +0.003 alone. Alone, shuffling costs
  −0.060 and −0.075, on Personal and Realistic both.
- **But the shuffled arms keep part of the gain, so it splits.** Over mini-soft's blend
  sb-shuf adds +0.006 of GLY@sb's +0.011, and so-shuf +0.005 of GLY@so's +0.017. About half of
  base's gain is the picture, and ~70% of so400m's. The rest is icon identity: a text tower
  learning which tasks go with which of 2,862 fixed vectors, as a classifier would. The
  shuffled vectors still carry SigLIP's geometry, now attached to the wrong icons (look-alike
  glyphs sit close, their icons need not), which works against the classifier. So the
  identity share is if anything understated.
- **Identity alone goes surprisingly far.** Trained against vectors that show the wrong
  picture, the text tower climbs from 0.25 to 0.55 on val. On dev it reaches 0.548 / 0.552
  alone, not far below mini-soft's 0.590, which reads every icon's description. 32.7k
  training lists are enough to learn a per-icon classifier for most icons that matter.
- **So400m's extra over base is all picture.** Shuffled, the two towers land at the same
  place (0.548 vs 0.552 alone, +0.006 vs +0.005 in the blend): they learn identity equally
  well. Unshuffled, so400m is ahead by +0.019 alone and +0.006 in the blend. The bigger image
  tower's vectors say more about the glyph, and its text tower learns to read them.
- **GLY@so-img is the first second stage that matches the first stage on its own** (0.664 vs
  0.661, val 0.651 vs 0.633). That holds on the public sets only: on Personal it is −0.026
  alone. In the blends it adds less than alone, as always: +0.007 over GLY@so two-way and
  +0.004 three-way, Realistic +0.010, Personal −0.001. With so-img in the blend, mini-soft adds
  only +0.003 [+0.000, +0.005]: the three-way weights put 0.10–0.20 on mini-soft against
  0.45–0.50 on GLY. **First stage + GLY@so-img, two-way, is +0.019 over what the agenda runs,
  without mini-soft.** Training the vision tail costs nothing at inference. The glyph vectors
  are computed once at export, so so-img runs at GLY@so's 230 ms and 2.4 GB.
- **A confound in every `-img` result, §12's included.** Both `-img` presets train at 8 lists
  per step, against 32 for their text-only partners, at the same learning rate: 4× the
  optimizer steps per epoch. At equal steps (4,088), so-img leads GLY@so by +0.013 on val
  (0.624 vs 0.611), against +0.035 best to best. On base the steps may explain all of it:
  at 4,088 steps sb-img is *behind* GLY@sb (0.585 vs 0.596), and it ends ahead only after
  twice GLY@sb's steps. So part of what §12 and this section call "training the image side"
  may be the smaller batch. Session K (§15) separates the two.
- **Engineering.** The checkpointed vision tail fit as estimated (12.9 GB peak, 1.69 s/step).
  The shuffled runs saved their deranged matrix under the original names and scored on the
  Mac as trained.

### Next

1. **A format-3 bundle (Mac, independent of session K).** §13 item 2's condition holds: the
   shuffled control is clearly worse. The candidate is the first stage + GLY@so-img, two-way
   (0.697, and it drops mini-soft's 470 ms), or three-way with mini-soft (0.700, +0.003 for
   470 ms and 1.1 GB). The fitted weights and the gate come from `rerank_eval.py deploy` with
   a GLY input. The text tower exports to ONNX; the trained tail's glyph vectors ship as a
   fixed matrix, so no image tower runs in the agenda. The open question is memory: 2.4 GB in
   fp32, most of it the 256k-token embedding table. fp16 would halve it, and pruning the
   vocabulary to the tokens EN/ES/RU text uses would cut most of the table.
2. **Session K on Kaggle (§15):** batch size or vision tail. It decides how the `-img` gains
   read, and whether the deployed tower's recipe needs the tail at all.

## 15. Session K: batch size or vision tail (prepared 2026-12-22)

§14 found that both `-img` arms took 4× the optimizer steps of their text-only partners. This
session runs each text-only partner on its `-img` arm's exact schedule. In the same session,
it tries a deeper image side at the same batch size. Cells:
[kaggle-next-session.md](kaggle-next-session.md).

| arm | what it is | compared with |
|---|---|---|
| GLY@so-b8 | GLY@so at 8 lists per step for 3 epochs (lr 1e-5): GLY@so-img's schedule step for step, no vision tail | GLY@so-img: the vision tail's own effect; GLY@so: the batch's |
| GLY@sb-b8 | GLY@sb at 8 lists per step for 2 epochs (lr 2e-5): GLY@sb-img without its tail | GLY@sb-img, GLY@sb |
| GLY@sb-img8 | GLY@sb-img with the last 8 of 12 vision blocks trained (checkpointed) | GLY@sb-img: does a deeper image side help? Same batch, so not confounded |

**The reading rule (fixed before the results).** The vision tail's effect is `-img` − `-b8`.
The batch's effect is `-b8` − its 32-list partner. Both are paired, alone and in `~bcv3`.
The yardstick is §14's seed gap, sb vs sb-s1: +0.003 [−0.001, +0.007] alone, +0.000 in
`~bcv3`.
- **The tail is real** if so-img − so-b8 is above that gap with its interval above 0 (alone,
  and in `~bcv3` at least +0.003). Then a deeper tail (sb-img8 vs sb-img) is worth pushing on
  so400m.
- **The steps did it** if so-b8 lands within the gap of so-img. The deployed tower's recipe is
  then text-only at 8 lists (45 min instead of 6 h), and sb-img8 is read only as "depth with
  no tail effect to deepen".
- In between, the split is what gets reported, as for the shuffle in §14.

**Engineering.** The new presets need no new code; `GlyphTail` checkpoints any depth. A Mac
smoke run of a vision tail now uses 2 lists per step: GLY@sb-img8's smoke at 8 lists (8 fp32
blocks over up to ~160 glyphs a step) was paused by the memory watchdog (6 GB).

### Results (run 2026-12-22, scored 2026-12-23)

All three runs finished on Kaggle, none at its cap. Scored on full dev on the Mac
(`rerank_round7_score.sh cheap`; `results/rerank/2026-12-23.md`); paired numbers from
`silver_paired.py`.

**Validation on Kaggle** (the same 1,000 pool val lists; the first stage has 0.633 there;
earlier runs for reference):

| arm | lists per step | trained vision blocks | best | at | train min | peak GB |
|---|---:|---:|---:|---|---:|---:|
| GLY@sb (I) | 32 | 0 | 0.599 | 4.75 of 5 epochs | 11 | 3.6 |
| GLY@sb-b8 | 8 | 0 | 0.584 | 2 of 2 | 11 | 2.4 |
| GLY@sb-img (I) | 8 | 4 of 12 | 0.614 | 2 of 2 | 83 | 9.9 |
| GLY@sb-img8 | 8 | 8 of 12 | 0.611 | 2 of 2 | 193 | 6.0 (checkpointed) |
| GLY@so (I) | 32 | 0 | 0.616 | 4.75 of 5 | 45 | 10.4 |
| GLY@so-b8 | 8 | 0 | 0.625 | 2.25 of 3 (flat after) | 61 | 8.8 |
| GLY@so-img (J) | 8 | 4 of 27 | **0.651** | 2.98 of 3 | 361 | 12.9 |

**Silver dev, all 3,230 tasks** (gold + g1–g6; the first stage 0.661 / hit@1 0.782; mini-soft's
two-way blend 0.678):

| method | alone nDCG@5 | judged@1 | two-way `~bcv` | Δ vs first | three-way `~bcv3` (+ mini-soft) | Δ vs mini-soft's `~bcv` [95%] | hit@1 w / l |
|---|---:|---:|---:|---:|---:|---:|---:|
| GLY@sb-b8 | 0.607 | 0.934 | 0.681 | +0.021 | 0.688 | +0.010 [+0.007, +0.013] | 126 / 80 |
| GLY@sb-img (I) | 0.628 | 0.949 | 0.685 | +0.024 | 0.691 | +0.012 [+0.009, +0.015] | 129 / 78 |
| GLY@sb-img8 | 0.629 | 0.947 | 0.686 | +0.025 | 0.690 | +0.012 [+0.009, +0.015] | 143 / 84 |
| GLY@so-b8 | 0.640 | 0.950 | 0.692 | +0.031 | 0.696 | +0.017 [+0.014, +0.021] | 159 / 81 |
| **GLY@so-img** (J) | **0.664** | 0.965 | **0.697** | +0.036 | **0.700** | **+0.021 [+0.018, +0.025]** | 193 / 106 |

Paired, per eval set:

| A vs B | view | Δ nDCG@5 [95%] | Personal | Realistic | hit@1 A / B only |
|---|---|---:|---:|---:|---:|
| so-img vs so-b8 (**tail**) | alone | **+0.024 [+0.020, +0.029]** | +0.021 | +0.037 | 265 / 184 |
| | `~bcv` | +0.005 [+0.002, +0.008] | +0.004 [−0.000, +0.009] | +0.009 [−0.001, +0.018] | 98 / 96 |
| | `~bcv3` | **+0.004 [+0.001, +0.007]** | +0.001 [−0.003, +0.005] | +0.006 [−0.002, +0.014] | 99 / 90 |
| so-b8 vs so (**batch**) | alone | +0.013 [+0.009, +0.017] | +0.013 | +0.008 [−0.006, +0.022] | 219 / 167 |
| | `~bcv` | +0.002 [−0.001, +0.005] | −0.002 | +0.006 | 91 / 65 |
| | `~bcv3` | +0.000 [−0.002, +0.003] | −0.002 | +0.004 | 64 / 45 |
| sb-img vs sb-b8 (**tail**) | alone | **+0.021 [+0.016, +0.025]** | +0.020 | +0.030 | 264 / 192 |
| | `~bcv` | +0.003 [+0.001, +0.006] | −0.002 | +0.003 | 106 / 95 |
| | `~bcv3` | +0.003 [+0.000, +0.005] | +0.001 | −0.002 | 68 / 63 |
| sb-b8 vs sb (**batch**) | alone | −0.001 [−0.005, +0.004] | +0.000 | −0.012 [−0.027, +0.003] | 216 / 206 |
| | `~bcv3` | −0.001 [−0.004, +0.001] | +0.001 | +0.002 | 70 / 74 |
| sb-img8 vs sb-img (**depth**) | alone | +0.001 [−0.003, +0.004] | +0.001 | −0.008 [−0.018, +0.003] | 166 / 175 |
| | `~bcv3` | −0.000 [−0.002, +0.002] | −0.002 | −0.001 | 59 / 51 |

### What it shows

- **The tail is real, by the reading rule.** Trained vision blocks add +0.024 (so400m) and
  +0.021 (base) alone, seven to eight times the seed gap. In the three-way blend so400m's
  tail adds +0.004 with its interval above 0, which clears the +0.003 the rule asked for.
- **Of so-img's +0.037 over GLY@so, about two thirds is the tail (+0.024) and one third the
  batch (+0.013).** In the three-way blend all of it is the tail: the batch gives +0.000.
- **§14's suspicion about base was wrong.** The steps explain none of it: sb-b8 lands on
  GLY@sb (−0.001), and lower on val (0.584 vs 0.599, after 2 epochs against 5). sb-img's gain
  over GLY@sb is the tail. The comparison at equal steps misled because sb-img saw each
  list fewer times by then.
- **Four blocks are enough on base.** Eight add nothing alone (+0.001) or blended (−0.000),
  at 193 min against 83. So a deeper tail on so400m is not worth a session. Checkpointing
  is: 8 checkpointed blocks peak at 6.0 GB, 4 plain ones at 9.9.
- **What does not move: hit@1, and Personal.** In the blends the tail reorders below the top
  (hit@1 99 / 90), and on Personal alone its `~bcv3` gain is +0.001 with 0 inside the interval.
- **This recipe is close to saturated.** A probe with fixed weights (in-sample, first stage
  0.5): so-img 0.698; so-img averaged with so-b8, 0.698; with sb-img, 0.697; three GLY towers
  together, 0.698. sb-img averaged with sb-img8 gains +0.001. A perfect reorder of the same 20 icons
  would score 0.917 / hit@1 0.988, so the candidates are not the limit. What the second stage
  knows about a task and a glyph is.

### Next

Another run of the same kind will not close that gap. Two questions are worth a session, and
session L (§16) asks both: whether the gain needs so400m's 2.4 GB text tower at all, and whether
squeezing a glyph into one vector is what holds GLY back. The format-3 bundle waits for the
first answer, since it decides which tower ships.

## 16. Session L: a cheaper text tower, and glyph patches (prepared 2026-12-23)

The author chose both directions of §15's "Next", with a blog post in mind. One GPU each.
Cells: [kaggle-next-session.md](kaggle-next-session.md).

### Track 1: does the gain need so400m's text tower?

GLY@so-img costs 230 ms and 2.4 GB per task, nearly all of it the text tower. The picture side
is a fixed matrix of 2,862 vectors. So these arms keep GLY@so-img's trained glyph vectors
(1152-d, `i1/gly-so-img.npz` in the data) and train only a cheaper text side to reach them.

| arm | text side | compared with |
|---|---|---|
| GLY@sb-tv | SigLIP 2 base + a linear map 768 → 1152; GLY@sb's schedule | GLY@sb: what better glyph vectors give the same tower |
| GLY@sb-tkd | the same, distilled from so-img's text tower | sb-tv: distillation; so-img: what is still lost |
| GLY@e5s-tkd | e5-small (the small model, F1@all-kd-final-vkd2; lr 5e-5) + a linear map 384 → 1152, distilled | sb-tkd: does SigLIP's own text pretraining matter? |
| GLY@head-tkd | the big first stage's query vector, frozen, + a linear map and a 1-hidden-layer MLP (3.4M parameters), distilled | the first stage: glyph signal for almost no extra time or memory |

- **The maps start in closed form.** SigLIP base: the orthogonal map (Procrustes) from its own
  glyph vectors to so-img's, so it starts as the scorer it already was. The e5 sides: a ridge
  fit from their icon vectors (text) to the glyph vectors. No task is used in either. The
  ridge fit alone, untrained, reaches 0.453 nDCG@5 on the 1,000 val lists for e5-small, above
  zero-shot SigLIP base (0.384). Its strength (1e-4) was picked on those val lists.
- **Distillation.** KL between the teacher's and the student's softmax over all 2,862 glyphs,
  weight 1, on the step's 32 texts plus 32 unlabelled ones (40,000 texts from the `distill-*`
  and `free-*` rows, none of them a val text).
- **It needs a temperature.** so-img learnt its scale on lists of 20, so over the whole
  catalogue its softmax is nearly flat: at temperature 1 its top 20 hold 5% of the mass and
  the loss starts at 0.2, with little to teach. At 0.25 they hold 80% (entropy 3.0 nats
  against 7.7). `kd_tau` is 0.25.

### Track 2: is one vector per glyph the bottleneck?

GLY squeezes a glyph into one vector before it meets the task. Late interaction (ColBERT;
ColPali does it with image patches) keeps them all: each task token takes the cosine of its
best patch, and the score is the mean over the task's tokens, in a learnt 128-d space:

score = e^t · cos(task, glyph) + e^t₂ · mean over tokens of max over patches cos(token, patch)

| arm | patches | compared with |
|---|---|---|
| GLY@sb-li | all 16 × 16, frozen | GLY@sb |
| GLY@sb-li1 | one, their mean | **the control**: the same parameters and token vectors, no spatial detail |
| GLY@sb-li4 | 4 × 4, averaged | what a 16 times smaller index costs (12 MB against 187 MB in fp16) |
| GLY@sb-lo | all, MaxSim alone (no pooled cosine) | sb-li |
| GLY@sb-img-li | all, with the last 4 vision blocks trained; GLY@sb-img's schedule | GLY@sb-img: the real test, since frozen patches were never trained to match a text |
| GLY@so-li | all, so400m, frozen | GLY@so |

### The reading rules (fixed before the results)

Paired, on silver dev; the yardstick is §14's seed gap (+0.003 alone, +0.000 in `~bcv3`).
- **Patches matter** if sb-li beats sb-li1 *and* sb-img-li beats sb-img, alone, by more than
  that gap with intervals above 0. For the agenda they must also add ≥ +0.003 in a blend. Only
  then is so400m with trained patches (~6 h) worth a session. If sb-li1 gains as much as
  sb-li over GLY@sb, the gain is the token vectors, not the patches.
- **A cheap tower is enough** if its two-way blend is within 0.005 of GLY@so-img's 0.697. Then
  it ships in the format-3 bundle instead of so-img.
- **The free head** is worth shipping if its two-way blend adds ≥ +0.005 over the first stage.
  A caveat: the first stage trained on these same rows, which sank the set models (§9). The
  teacher's targets and the unlabelled texts may or may not get around that.

### Engineering

`GlyphScorer` takes other text sides (`text_tower` siglip / e5 / first), a map into another
run's glyph space (`glyph_from`), a teacher (`kd_teacher`) and MaxSim (`li`). A run saves what
the Mac needs: `glyph.json` (its settings), `extra.pt` (the map, the token projection) and
`patches.npz` (projected patches), so no image tower runs there. Earlier runs load
unchanged: GLY@sb and GLY@so-img reproduce their cached pair scores to 2e-5. Padding is masked by
the tokenizer's pad id (0); SigLIP 2's config names another one (1, the end token). The
teacher's text vectors are computed once per session and shared by the three distilled arms. On the Mac,
a smoke run of GLY@sb-img-li needs `--checkpointing true --max-steps 3` and a process of its own:
without checkpointing its training step passes 6 GB and the memory watchdog pauses it.

### Results (run and scored 2026-12-23)

All ten runs finished on Kaggle, none at its cap. Scored on full dev on the Mac
(`rerank_round7_score.sh cheap`; `results/rerank/2026-12-23.md`); paired numbers from
`silver_paired.py`.

**Validation on Kaggle** (the same 1,000 pool val lists; the first stage has 0.633 there;
earlier runs for reference):

| arm | base | best | at | train min | peak GB |
|---|---:|---:|---|---:|---:|
| GLY@so-img (J) | 0.421 | 0.651 | 2.98 of 3 epochs | 361 | 12.9 |
| GLY@sb (I) | 0.384 | 0.599 | 4.75 of 5 | 11 | 3.6 |
| GLY@sb-tv | 0.452 | 0.631 | 5 of 5 | 11 | 3.6 |
| GLY@sb-tkd | 0.452 | 0.640 | 3.75 (stopped at 4.75) | 18 | 4.0 |
| GLY@e5s-tkd | 0.478 | 0.635 | 4.75 of 5 | 8 | 1.5 |
| GLY@head-tkd | 0.480 | 0.641 | 3.75 (stopped at 4.75) | 2 | 2.6 |
| GLY@sb-li | 0.381 | 0.601 | 5 of 5 | 13 | 4.4 |
| GLY@sb-li1 (control) | 0.383 | 0.599 | 5 of 5 | 12 | 2.9 |
| GLY@sb-li4 | 0.382 | 0.602 | 5 of 5 | 12 | 3.0 |
| GLY@sb-lo | 0.242 | 0.563 | 5 of 5 | 13 | 4.4 |
| GLY@sb-img (I) | 0.384 | 0.614 | 2 of 2 | 83 | 9.9 |
| GLY@sb-img-li | 0.381 | 0.613 | 2 of 2 | 94 | 9.8 |
| GLY@so (I) | 0.421 | 0.616 | 4.75 of 5 | 45 | 10.4 |
| GLY@so-li | 0.420 | 0.621 | 5 of 5 | 50 | 12.5 |

**Silver dev, all 3,230 tasks** (gold + g1–g6; the first stage 0.661 / hit@1 0.782; mini-soft's
two-way blend, what the agenda runs, 0.678):

| method | alone nDCG@5 | judged@1 | two-way `~bcv` | hit@1 | Δ vs first | three-way `~bcv3` (+ mini-soft) | Δ vs mini-soft's `~bcv` [95%] | hit@1 w / l |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GLY@so-img (J) | 0.664 | 0.965 | 0.697 | 0.829 | +0.036 | 0.700 | +0.021 [+0.018, +0.025] | 193 / 106 |
| GLY@sb-tv | 0.636 | 0.952 | 0.689 | 0.821 | +0.028 | 0.693 | +0.014 [+0.011, +0.018] | 139 / 89 |
| **GLY@sb-tkd** | 0.655 | 0.964 | **0.694** | 0.829 | +0.033 | 0.697 | +0.019 [+0.015, +0.022] | 152 / 77 |
| GLY@e5s-tkd | 0.650 | 0.976 | 0.689 | 0.821 | +0.028 | 0.693 | +0.014 [+0.011, +0.018] | 147 / 80 |
| GLY@head-tkd | 0.651 | 0.965 | 0.684 | 0.817 | +0.023 | 0.689 | +0.010 [+0.007, +0.013] | 114 / 81 |
| GLY@sb-li | 0.608 | 0.935 | 0.684 | 0.812 | +0.023 | 0.690 | +0.011 [+0.008, +0.014] | 123 / 82 |
| GLY@sb-li1 | 0.610 | 0.936 | 0.683 | 0.811 | +0.022 | 0.690 | +0.011 [+0.008, +0.015] | 132 / 98 |
| GLY@sb-li4 | 0.613 | 0.939 | 0.685 | 0.814 | +0.024 | 0.690 | +0.011 [+0.008, +0.015] | 146 / 94 |
| GLY@sb-lo | 0.557 | 0.915 | 0.675 | 0.804 | +0.014 | 0.683 | +0.005 [+0.003, +0.008] | 91 / 63 |
| GLY@sb-img-li | 0.628 | 0.947 | 0.685 | 0.815 | +0.024 | 0.692 | +0.013 [+0.010, +0.017] | 138 / 88 |
| GLY@so-li | 0.628 | 0.942 | 0.690 | 0.821 | +0.029 | 0.695 | +0.017 [+0.014, +0.020] | 155 / 89 |

**Track 1, paired per eval set:**

| A vs B | view | Δ nDCG@5 [95%] | Personal | Realistic | hit@1 A / B only |
|---|---|---:|---:|---:|---:|
| sb-tv vs sb (**better glyph vectors**) | alone | +0.028 [+0.022, +0.033] | +0.028 | +0.035 | 336 / 247 |
| | `~bcv` | +0.005 [+0.002, +0.008] | +0.005 | +0.007 | 119 / 104 |
| sb-tkd vs sb-tv (**distillation**) | alone | +0.019 [+0.015, +0.023] | +0.019 | +0.020 | 266 / 130 |
| | `~bcv` | +0.005 [+0.002, +0.008] | +0.001 | +0.005 | 101 / 74 |
| sb-tkd vs so-img (**what is still lost**) | alone | −0.009 [−0.013, −0.004] | −0.010 | −0.004 | 192 / 191 |
| | `~bcv` | **−0.004 [−0.007, −0.000]** | −0.004 | −0.006 | 96 / 96 |
| | `~bcv3` | −0.003 [−0.005, +0.000] | +0.001 | −0.004 | 92 / 104 |
| sb-tv vs so-img | `~bcv` | −0.009 [−0.012, −0.005] | −0.005 | −0.010 | 85 / 112 |
| e5s-tkd vs so-img | `~bcv` | −0.008 [−0.012, −0.005] | −0.004 | −0.007 | 98 / 124 |
| head-tkd vs so-img | `~bcv` | −0.013 [−0.017, −0.010] | −0.003 | −0.027 | 105 / 146 |
| e5s-tkd vs sb-tkd | `~bcv` | −0.005 [−0.008, −0.002] | +0.001 | −0.001 | 104 / 130 |
| head-tkd vs sb-tkd | alone | −0.004 [−0.010, +0.002] | +0.015 [+0.006, +0.025] | −0.036 [−0.055, −0.018] | 247 / 277 |
| | `~bcv` | −0.010 [−0.014, −0.006] | +0.001 | −0.021 [−0.034, −0.010] | 112 / 153 |
| sb-tkd `~bcv` vs mini-soft `~bcv` (**a swap**) | | **+0.015 [+0.011, +0.020]** | +0.006 [−0.001, +0.012] | +0.015 [+0.003, +0.028] | 203 / 140 |
| sb-tkd `~bcv3` vs sb-tkd `~bcv` (**what mini-soft adds**) | | +0.003 [+0.001, +0.005] | +0.005 [+0.002, +0.009] | +0.006 [−0.000, +0.013] | 77 / 65 |

**Track 2, paired per eval set:**

| A vs B | view | Δ nDCG@5 [95%] | Personal | Realistic | hit@1 A / B only |
|---|---|---:|---:|---:|---:|
| sb-li vs sb-li1 (**patches, frozen**) | alone | **−0.002 [−0.004, +0.000]** | −0.003 | −0.000 | 82 / 89 |
| | `~bcv` | +0.001 [−0.001, +0.002] | −0.002 | +0.004 | 34 / 30 |
| | `~bcv3` | −0.000 [−0.002, +0.002] | +0.002 | −0.003 | 48 / 41 |
| sb-img-li vs sb-img (**patches, trained**) | alone | **+0.000 [−0.002, +0.002]** | −0.001 | −0.001 | 66 / 65 |
| | `~bcv` | +0.000 [−0.001, +0.002] | +0.000 | −0.001 | 21 / 29 |
| | `~bcv3` | +0.001 [−0.000, +0.002] | +0.001 | −0.001 | 19 / 20 |
| so-li vs so | alone | +0.001 [−0.000, +0.003] | +0.003 | +0.001 | 52 / 43 |
| | `~bcv3` | −0.000 [−0.001, +0.001] | −0.001 | −0.002 | 24 / 17 |
| sb-li vs sb | alone | +0.001 [−0.001, +0.003] | +0.001 | +0.000 | 67 / 70 |
| sb-li1 vs sb (**token vectors**) | alone | +0.003 [+0.000, +0.005] | +0.004 | +0.001 | 94 / 90 |
| sb-li4 vs sb-li (**smaller index**) | alone | +0.005 [+0.002, +0.007] | +0.005 | +0.001 | 118 / 93 |
| | `~bcv3` | +0.000 [−0.002, +0.002] | −0.003 | +0.005 | 45 / 34 |
| sb-lo vs sb-li (**no pooled cosine**) | alone | −0.051 [−0.058, −0.044] | −0.026 | −0.072 | 307 / 477 |

CPU latency per task (PyTorch fp32, 4 threads, 10 tasks): sb-tkd 39 ms and 1.1 GB, e5s-tkd
11 ms and 1.0 GB, sb-li 38 ms and 1.6 GB, against 230 ms and 2.4 GB for so400m's text tower
and 470 ms and 1.1 GB for mini-soft. head-tkd takes 0.5 ms and 0.55 GB, on top of the first
stage's own encoding, which this does not count.

### What it shows

**Track 1: a cheap tower is enough.**

- **GLY@sb-tkd passes the rule, the others do not.** Two-way it has 0.694 against so-img's
  0.697: −0.004, inside the 0.005 allowed. The interval, [−0.007, −0.000], reaches past
  0.005, so a loss a little over the bar is not excluded. hit@1 is even (96 / 96). It runs in
  39 ms instead of 230 and in half the memory. sb-tv (−0.009), e5s-tkd (−0.008) and head-tkd
  (−0.013) miss the bar.
- **Most of so400m's advantage was in the glyph vectors, not in its text tower.** The same
  base tower gains +0.028 alone when it aims at so-img's vectors, and another +0.019 when
  so-img's text tower also teaches it. That closes 0.047 of the 0.056 between GLY@sb and
  so-img. In the blend each step is worth +0.005.
- **"Distillation" here is two things at once:** the teacher's soft targets, and 40,000
  unlabelled texts that sb-tv never saw. This session does not separate them.
- **SigLIP's own text pretraining matters little.** e5-small, less than half the size, comes
  within 0.005 of sb-tkd in the blend, and level with it on Personal and Realistic. Size and
  pretraining differ together here, so even that small gap is not all SigLIP's.
- **The free head passes its own rule** by a wide margin: +0.023 [+0.019, +0.027] over the
  first stage, where +0.005 was asked. A 3.4M-parameter head on a vector the agenda already
  computes beats mini-soft's blend by +0.005 [+0.002, +0.009]. The set models failed on
  the same frozen vectors (§8), so those vectors did hold more; the target, a glyph space
  taught by another model, is what differs most. The head's weakness is Realistic: −0.021
  against sb-tkd in the blend. On Personal the two are level.

**Track 2: patches do not matter.**

- **Both halves of the rule fail.** Neither frozen patches (sb-li vs its one-vector control,
  −0.002) nor trained ones (sb-img-li vs sb-img, +0.000) add anything, and no blend moves by
  more than 0.001. so400m says the same (+0.001). So there is no session for so400m with
  trained patches. sb-li4's +0.005 over sb-li alone is the only positive interval. It is +0.003
  over the control, the size of the seed gap, and nothing in the three-way blend.
- **The models learnt to ignore the patch term.** `scripts/patch_heatmaps.py stats`, over all
  315 Realistic dev tasks and their 20 candidates (`results/rerank/heatmaps/stats.json`):

  | arm | patch term's spread within a list (std) | pooled term's | best patch on ink | on or beside ink | top 5 of 256 positions hold |
  |---|---:|---:|---:|---:|---:|
  | sb-li | 0.091 | 0.674 | 10.3% | 12.6% | 78% |
  | sb-img-li | 0.005 | 0.628 | 0.1% | 1.3% | 99.5% |
  | so-li | 0.061 | 0.735 | 0.0% | 0.0% | 100% |
  | sb-lo | 0.453 | — | 1.8% | 5.0% | 85% |
  | if patches were picked at random | | | 25.7% | 48.7% | 2% |

- **The tokens look at blank background, at the same few places for every glyph.** Five
  fixed positions hold 78% to 100% of the best patches, nearly always where the glyph is not. sb-lo is the telling case: it has only MaxSim to rank with, it reaches 0.557,
  and it does so from blank patches. So those patches must carry information about the whole
  glyph. That fits what Darcet et al. report (*Vision Transformers Need Registers*,
  arXiv 2309.16588): ViTs, text-supervised ones included, turn some patches in uniform
  background into stores of global information. MaxSim then reads a second pooled vector, and
  GLY already has a better one.
- **That explanation was not tested.** A test would be a tower with registers, or MaxSim
  restricted to patches with ink. Neither looks worth a session for the agenda: icons are one
  simple shape on white, and what a task needs from them is the shape's meaning.

One seed per arm throughout; the seed gap (§14) is the only yardstick for that.

### The heatmaps

`scripts/patch_heatmaps.py draw` → `results/rerank/heatmaps/` (PNG and SVG; public task text
only). Each map is one token's cosine with the glyph's 16 × 16 patches, the outline is the glyph,
and the dot is the patch that MaxSim keeps.

![Four tasks, GLY@sb-li](../results/rerank/heatmaps/sb-li-examples.png)

*GLY@sb-li on four Realistic tasks, each with its first-stage top icon. The tasks were not
picked by hand: they are the first four in a hash order that are English, 3 to 8 tokens long,
with a top icon graded 3 and four different icons. The dots repeat the same positions from glyph to glyph, mostly on
blank background, and several words share one map.*

![One task, three models](../results/rerank/heatmaps/three-models.png)

*The first of those tasks in three models. Training the last four vision blocks makes the words'
maps more alike, not less. With MaxSim alone, every word takes one patch at the right edge.*

Two checks behind them. The maps add up to the models' cached scores to within 3e-5. And the
patches are where they are drawn: on ten held-out glyphs, one linear map from the frozen image
tower's states reproduces sb-li's stored patches with cosine 1.000, but at most 0.28 when the
grid is flipped or transposed. The glyphs must be the 256 px renders of `glyph_png`, which the
towers saw. `data/icons/` draws them up to three patches lower.

### Next

1. **The format-3 bundle: first stage + GLY@sb-tkd, two-way, without mini-soft** (chosen
   2026-12-23, built and checked 2026-12-24: [deployment.md](deployment.md) "Format 3"). Against what the agenda
   runs it is +0.015 nDCG@5, hit@1 0.829 against 0.810, and it replaces the cross-encoder's
   470 ms (1.4–2.5 s in the bundle) with 39 ms. Keeping mini-soft as well would add +0.003 for all
   of that time and memory. The free head is the fallback if memory decides.
2. **More glyph towers are not the way on.** An in-sample probe with fixed weights: sb-tkd 0.694;
   averaged with the head 0.695, with e5s-tkd 0.695, with so-img 0.699. Every GLY arm of
   sessions I to L with the right pictures ends between 0.683 and 0.700 three-way, while a perfect order of the same 20 icons would score 0.917 (§15).
