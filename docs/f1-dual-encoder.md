# F1: the fine-tuned dual encoder

Design of method **F1** ([next-label-free-work.md](next-label-free-work.md) step 2,
[fine-tuning-plan.md](fine-tuning-plan.md) §5): `intfloat/multilingual-e5-small`
fine-tuned on the LLM judge's labels of the training pools and on the free signal in the
v2 icon descriptions. This file explains every choice and why it was made; the run guide
is [f1-kaggle-run.md](f1-kaggle-run.md) (round 1: [f1-colab-run.md](f1-colab-run.md)), the
results and rounds 2–3 are at the end; what comes next is in
[next-data-and-distillation.md](next-data-and-distillation.md).

**Names.** *F1* is a method name, like B0, M1, M3 ("fine-tuned, first version"); it has
nothing to do with the F1 score. A training run is named `F1@<pool tasks>`: `F1@0`
trains on the free signal only, `F1@1k` and `F1@3k` on that many judged pool tasks,
`F1@all` on all of them. Those four hold out 5% of the icons (below); `F1`, the method
itself, is trained on everything.

## 1. What is trained

A dual encoder: one network turns a text into a 384-dimensional unit vector, and the
score of (task, icon) is the cosine of the task's vector and the icon's vector.

- **Task side:** `query: ` + the normalized title, sometimes with its nearest parent
  heading (`query: Family: Call nagi`), built by `tcr.org_tasks.query_text`, exactly as
  the other methods build their queries.
- **Icon side:** `passage: ` + a text made from the icon's v2 description (§3).
- **One network for both sides** (e5 is trained that way; the prefixes tell it which
  side it is encoding). Icon vectors are computed once; at query time only the task is
  encoded, so F1 costs the same as M1 on the agenda's render path.

The base model already scores pairs (that is M1's encoder). Fine-tuning moves the vectors
so that a task lands next to the icons the judge picked for tasks like it.

## 2. Training data

| data | judge run | tasks | role |
|---|---|---|---|
| Personal-style pool, first generation | `pool-synth-j4` | 4,986 | 90% train, 10% validation |
| Personal-style pool, step 0c extension | `pool-synth2-j4` | 1,890 | 90% train, 10% validation |
| MS-LaTTE pool | `pool-mslatte-j4` | 3,000 | 90% train, 10% validation |
| ES / RU translations of the pool tasks | (step 0a) | ×2 | same split as their task |
| v2 free signal | — | ~75k queries | train only |
| the five **eval sets** (Personal, Personal-synth, Realistic, Public-short, Public-expanded) | `*-j4` | — | **never** trained on; their dev halves are the silver leaderboard |

**Judge labels of the pools.** For each pool task the judge looked at its ~100-icon
candidate pool plus its own searches (~113 icons on average), marked ~22 as relevant in
its first stage and graded ~9 in its final ranking: grade 3 (the icon *is* the task's
idea), 2 (good), 1 (acceptable). The task text is read from each judge run's snapshot
(`tcr.silver.run_tasks`), never from the pool files, which were rewritten after judging.
Icon names go through `tcr.silver.canonical` (aliases count once), and glyphs rejected
in the manual icon review are dropped (`tcr.silver.load_gold`). F1 uses the v2 icon set
(2,862 glyphs after discards and aliases); a grade on a glyph outside it (one that only
v1 describes) is dropped.

**Translations.** Every pool task is English; Public-short is 18% Spanish or Russian.
Step 0a translated title and parent headings. A translation is skipped when step 0a
flagged that language as too close to an eval title (`contaminated`), and when it equals
the English title (brand names: "Path of exile"), since it would only duplicate the
English row. A translated task keeps the English task's grades: the icon depends on the
idea, not the language.

**Parents.** The Personal-style pool has generated parent headings (step 0b), MS-LaTTE
tasks have their list name where it is informative (27%), translations have translated
parents. Each time a task with a parent is drawn, the parent is used with probability
0.5, so the model learns both the bare title and the "Parent: title" form; the eval sets
contain both, and on silver the parent did not help M3, so neither form is favoured.

**The v2 free signal**: texts that are already in the v2 descriptions, written by Gemini
in the v2 passes, so they cost nothing now. Counted by summing list lengths over the
2,862 icons:

- *example tasks*: ~16 English (some with a parent: "Client Scheduling: Send
  availability link") + 3 Spanish + 3 Russian per icon = 63,630. A query whose positive
  is that icon, grade 3.
- *context tasks*: ~4 per icon = 11,401. Tasks where the icon fits only as context
  ("Move Tuesday's 1:1 with Maya" for the calendar: the central object is the meeting),
  grade 2.
- *near-misses*: ~6 per icon = 17,605. Tasks that look as if they belong to the icon but
  do not (a look-alike glyph, a shared word: "Buy fresh Medjool dates" for the calendar).
  Used as hard negatives (§4).

The free signal outnumbers the judged pool rows about 3 to 1, and every free-signal
query knows only one positive. So each epoch draws a fresh sample of 25,000 free-signal
queries rather than all of them; the judge labels keep the larger weight, and the
learning curve (§6) varies only the judge data.

**What never goes in.** No eval-set task and no eval-set judge label. The data build
checks that no eval task id is in a pool, and drops any training text equal to an eval
title after normalization (`tcr.describe_v2.contamination_hits`, exact). The near-duplicate
check by embedding ran upstream: the v2 guard for the free signal, step 0a's
`contaminated` flags for the translations.

## 3. The icon document

```
passage: Shows: <primary object; modifiers>. Means: <readings>. For: <task intents>.
<distinguishing> <reasoning>
```

- **Shows** (the depiction) lets the model connect "router" or "envelope" in a title to
  the drawn object; **Means** (readings, strongest first) and **For** (task intents)
  carry the ideas; **distinguishing** (from the contrast pass, on 951 glyphs) says how a
  glyph differs from its look-alikes, which is what separates the calendar variants;
  **reasoning** last, so truncation at 256 tokens cuts it first (median length 216
  tokens, 90th percentile 268).
- **Left out:** example tasks, context tasks and near-misses. They are query-side text
  and they are the training queries: an icon document containing its own example tasks
  would let the model match a training query to a copy of itself, which teaches nothing
  that carries over to new tasks. Icon names, tags and categories are never used (hard
  rule 1).
- The field labels ("Shows:", "Means:") are plain words, so the encoder can tell the
  drawn object from the meaning.

## 4. The loss: masked, graded, multi-positive InfoNCE

**A batch** holds 128 queries. For each query one positive icon is drawn, with
probability proportional to grade² among its graded icons (so a grade-3 icon is drawn
2.25 times as often as a grade-2 one, 9 times a grade-1 one), and one hard negative. The
batch's icon passages are the union of these, deduplicated: up to 256 icons, each encoded
once.

**Scores.** s(i, j) = 20 · cos(query i, icon j) for every query i and every icon j in
the batch (scale 20 = temperature 0.05, the sentence-transformers default).

**Target for query i:** a distribution over the batch's icons, proportional to the
judge's grade for every icon graded for i that happens to be in the batch, not just the
one drawn for it. **Loss:** cross-entropy between that target and softmax(s(i, ·)).

**Masks.** Some in-batch icons must count neither as positive nor as negative for a
query; they are removed from its softmax:

- icons the judge marked relevant in its first stage but did not grade: it considered
  them and set them aside, which is not the same as "wrong" (they include second-best
  readings and near look-alikes);
- for a free-signal query, the look-alikes of its icon (`_meta.lookalikes` in the v2
  files): "Buy 2026 wall calendar" is an example of one calendar glyph but fits all of
  them, and nobody graded the others.

Everything else in the batch is a negative: other queries' positives (in-batch
negatives) and the hard negatives.

**Hard negatives** for a pool task are icons the judge saw and did not mark relevant:
seen − relevant − graded. They come from the candidate pool, i.e. they are what B1, M1
and M3 rank highly for the task, so they are exactly the mistakes the current methods
make.

**Worked example** (scale omitted). Queries: q1 "Call grandma" (graded: `call` 3,
`phone_in_talk` 3, `elderly_woman` 2; relevant but ungraded: `wifi_calling`), q2
"Renew passport" (graded: `badge` 3), q3 "Buy 2026 wall calendar" (free signal,
`calendar_month` 3; look-alikes: `calendar_today`). Drawn: q1 → `call` + hard negative
`agriculture`; q2 → `badge` + hard negative `flight`; q3 → `calendar_month`. Batch icons:
`call`, `agriculture`, `badge`, `flight`, `calendar_month`. If `phone_in_talk` had been
drawn by another query it would also be in q1's target, at weight 3/(3+3).

| | call | agriculture | badge | flight | calendar_month |
|---|---|---|---|---|---|
| q1 target | 1 | 0 | 0 | 0 | 0 |
| q2 target | 0 | 0 | 1 | 0 | 0 |
| q3 target | 0 | 0 | 0 | 0 | 1 |

Had `wifi_calling` or `calendar_today` been in the batch, it would be masked for q1 or
q3 respectively.

**The icon→query direction** (weight 0.3). Each icon that is some query's positive also
gets a row: its scores against the batch's queries plus one of its own near-misses, with
the target spread over the queries that graded it. This is the only place where the
near-misses enter: "Buy fresh Medjool dates" is a negative for the calendar it was
written for, but it may well be a positive for a fruit icon, so it competes only in its
own icon's row.

**Why not sentence-transformers' MultipleNegativesRankingLoss**, the usual start: it
takes one positive per query and treats every other in-batch passage as a negative.
Here a query has ~9 graded icons; with only 2,862 icons and popular ones (phone, calendar,
document) the positive of one query is often a positive of another in the same batch,
and MNRL would push the model away from correct icons. Graded targets also match how the
leaderboard scores (nDCG with the grades as gains).

**Other settings.** AdamW, learning rate 2e-5, 5% warmup then linear decay, fp16 on a
GPU, query length ≤ 64 tokens, icon text ≤ 256. The word-embedding matrix (96M of the
model's 118M parameters, one row per token of a 250k multilingual vocabulary) is frozen:
training sees mostly English, and updating only the rows of tokens it sees would drift
those away from the untouched Spanish and Russian ones; it also cuts optimizer memory by
80%. The 12 transformer layers (21M parameters) are trained.

## 5. Validation

- **Held-out tasks:** 10% of the pool tasks by a hash of the task id, with all their
  languages and parent forms. Every half epoch: nDCG@5 and hit@1 against the judge's
  grades over all 2,862 icons, reported for English and for ES/RU apart. Training stops
  when pooled nDCG@5 has not improved for three evaluations (1.5 epochs), at most six
  epochs, and the best evaluation's weights are kept. The base model is evaluated at
  step 0 as the reference.
- **Held-out icons:** 143 icons (5%, by a hash of the name) never appear in training,
  neither as a positive, a negative nor a free-signal target. *Unseen-icon recall@10*:
  over held-out tasks whose grade-3 icons include a held-out one, how often that icon is
  in the top 10, against the base model. Fine-tuning learns a mapping from task
  language to description language; this checks that the mapping carries over to icons
  it never saw, i.e. that F1 still works for icons added later or seldom used. The method
  `F1` itself is trained with all icons.
- **The silver leaderboard** (step 1) is the comparison with the other methods. Its tasks
  are the eval sets' dev halves, which training never sees.

## 6. The learning curve

`F1@0`, `F1@1k`, `F1@3k`, `F1@all` differ only in how many judged pool tasks they train
on (drawn by hash, proportionally from the two pools); the free signal and every setting
are the same. Plotted as silver nDCG@5 against pool tasks, it says (a) what the judge
labels add over the free signal (`F1@0` vs the rest), and (b) whether more judged tasks
would still help: a curve still rising at `all` means another judged pool would pay
off; a flat one means the money goes elsewhere.

## 7. Comparing F1 with M3.v2 fairly

The judge graded only icons in its candidate pool, which B1, M1, M2 and M3 built. F1 is
not a pool builder: when its top-1 is an icon the judge never saw, silver counts a miss
whether the icon is good or not. B0 shows the size of the problem: 31% of its top-1s were
unjudged. So F1's hit@1 is reported as an interval:

- **lower bound:** unjudged top-1s counted as misses (the usual hit@1);
- **upper bound:** unjudged top-1s counted as hits (`hit1_ub`).

Decision: lower bound above M3.v2 with McNemar p < 0.05 → F1 wins; upper bound below
M3.v2 → F1 loses; in between, the unjudged top-1s are graded. Before that, count them and
estimate the cost. The grading is an add-on, not a rerun of the judge: the task, the
judge's own graded icons as anchors (glyph and one-line description) and the new icon,
graded 0–3 on the same rubric, with ~50 already-graded icons mixed in blind to measure
agreement with the judge. Public tasks go to the free `gemini` tier; Personal tasks to
Claude (an Opus subagent), never to the free tier.

nDCG@5 has the same bias. The judged@1 column shows how large it is.

## 8. Alternatives set aside (later experiments)

- **Frozen icon tower** (train only the query side against fixed description vectors):
  every step becomes cheap and unseen icons work by construction, but the icon side
  cannot adapt; a good fallback if the shared model overfits.
- **Learned per-icon vectors** initialised from the description embedding (§5 "hybrid"):
  a classification head that still starts from the descriptions; held-out icons would
  keep their initial vectors. Natural next step if F1 wins.
- **A memory bank of icon vectors** (all 2,862 in every softmax, refreshed every few
  hundred steps): a full softmax instead of in-batch negatives. Worth it only if
  in-batch negatives turn out too easy.
- **Bigger encoders** (e5-base/large, bge-m3, Qwen3-Embedding-0.6B) as teachers to distil
  into e5-small: step 5 of next-label-free-work.md.

## 9. Where it runs

A probe on the M1 Mac (MPS, 16 GB shared memory) did not finish a single timing step of
e5-small training in 10 minutes and made the laptop unusable, most likely from memory
pressure. So the Mac only builds the data (`scripts/f1_data.py`), runs a tiny CPU smoke
test, and scores checkpoints on silver (which needs the private gold labels). Every real
run is on Colab: `scripts/train_f1.py` needs only torch and transformers, is shipped
inside the data tarball, picks the GPU itself and resumes after a lost session. The
private Personal-style pool goes into the tarball, approved by the author (2026-11-14);
no eval data does.

## Code

| file | what |
|---|---|
| `tcr/finetune.py` | icon document, training rows, splits, `FineTunedMatcher` |
| `scripts/f1_data.py` | builds `data/private/f1/f1_data.tar.gz` |
| `scripts/train_f1.py` | training (standalone; runs on Kaggle or Colab) |
| `scripts/f1_report.py` | learning-curve plot and tables from `results/f1/` |
| `scripts/f1_review.py` | private HTML page: F1's picks on 50 held-out pool tasks, next to the judge's and M3.v2's |
| `tcr/methods/__init__.py` | `F1` → `.cache/models/F1/`, `F1@<tag>` → `.cache/models/F1-<tag>/` |
| `scripts/silver_eval.py` | scores F1; merges with stored rankings of earlier runs |

## Results

Round 1 ran on Kaggle (one T4; Colab had ended the job after 3 hours), 2026-11-15. Silver
leaderboard: [results/silver/2026-11-15.md](../results/silver/2026-11-15.md); training logs
and the learning curve: [results/f1/](../results/f1/) (`scripts/f1_report.py` →
`learning_curve.png`, `learning_curve.md`).

**F1 wins on silver** (decision rule of §7). Pooled over the 3,230 dev tasks:

| method | nDCG@5 | hit@1 [lower, upper] | judged@1 | Δ nDCG@5 vs M3.v2 | hit@1 wins / losses |
|---|---:|---:|---:|---:|---:|
| F1@all.v2+parent | 0.436 | 0.557 [0.557, 0.683] | 0.875 | +0.100 [+0.090, +0.109] | 769 / 380, p < 0.001 |
| F1.v2+parent | 0.433 | 0.548 [0.548, 0.674] | 0.874 | +0.097 | 754 / 395, p < 0.001 |
| F1@all.v2 | 0.428 | 0.544 | 0.864 | +0.092 | 726 / 381 |
| M3.v2 | 0.337 | 0.437 | 0.998 | ref | |

- The lower bound alone beats M3.v2 (p < 0.001), so the unjudged top-1s need no grading
  for this decision. F1 leads on every eval set; the gain is largest on Personal (+0.13
  nDCG@5 with the parent) and smallest on Public-expanded (+0.04).
- 12.5% of F1's top-1s were never shown to the judge, so its absolute level lies between
  the bounds. Telling F1 variants apart will need these graded (§7), since they all share
  the bias.
- **F1 ≈ F1@all**: holding out 5% of the icons costs nothing measurable. Unseen-icon
  recall@10 rises from 0.27 (base) to 0.59, so F1 still works for icons it never trained on.
- **The parent heading** helps F1 on Personal (+0.024 nDCG@5) and hurts on Realistic
  (−0.03); pooled +0.008. For M3 it did nothing.

**Learning curve (§6):**

| pool tasks | 0 | 1k | 3k | 8.9k |
|---|---:|---:|---:|---:|
| silver nDCG@5 (pooled) | 0.330 | 0.364 | 0.393 | 0.428 |
| held-out pool nDCG@5 | 0.283 | 0.348 | 0.391 | 0.450 |

- The free signal alone (F1@0) only reaches M3.v2 (0.330 vs 0.337). The judge labels add
  the +0.10.
- **No plateau in the data:** roughly +0.03 silver nDCG@5 per tripling of judged tasks,
  still rising at 8.9k. More training signal would pay off. Since the Gemini budget is
  spent, that signal has to come from distillation (next-label-free-work.md, "Later").
- **Within a run:** three quarters of the gain arrive in the first half epoch
  (0.15 → 0.37 held-out), then +0.08 over the next 5.5 epochs. F1@all's best evaluation is
  its last one: the linear LR decay to 0 ended it, not early stopping, and validation
  never dropped (no overfitting). So round 1 was cut short by its LR schedule, not
  limited by data. F1@1k and F1@3k did converge (best near epoch 5).
- **Speed:** 1.48 s/step on a T4 with gradient checkpointing, three times the estimate.
  F1 / F1@all took ~60 min each, the five runs ~3.5 hours on one of Kaggle's two GPUs.

## 10. Round 2 (ran 2026-11-16 on Kaggle's two T4s)

Changes in `scripts/train_f1.py` (hand-off: [f1-kaggle-run.md](f1-kaggle-run.md)):

- **Longer, faster learning** (`F1@all-lr`): LR 5e-5, 10 epochs.
- **Full-catalogue negatives** (`F1@all-bank`, `--bank-negs`): in round 1 each query's
  softmax covered only the ~184 icons in its batch, while evaluation ranks it against all
  2,862. Now every other icon joins as a negative from a bank of stale vectors,
  re-encoded every 100 steps, with no gradient through them. A bank icon is masked when it
  is already in the batch, held out, graded for the query or set aside by the judge, the
  same masks as §4.
- Both together (`F1@all-lrbank`).
- **A bigger encoder** (`F1@all-base`, `--model intfloat/multilingual-e5-base`): if it wins
  clearly, it becomes the teacher to distil into e5-small.
- **Two GPUs:** one process per GPU, each with a queue (`--run A,B,C`).
- **Speed:** `--checkpointing auto` runs one worst-case step (passages padded to 256)
  without gradient checkpointing and keeps it off if the step fits in 85% of the GPU's
  memory. Inputs are padded to a multiple of 8, and peak memory is logged.
- **Lighter scoring:** each best checkpoint carries its icon vectors (`icon_matrix.npz`,
  with a hash of each icon's document), which `FineTunedMatcher` uses when the documents
  are unchanged, so the Mac encodes only the queries.

### Round 2 results

Silver leaderboard: [results/silver/2026-11-16.md](../results/silver/2026-11-16.md); logs in
[results/f1/](../results/f1/). Each run against the one it changes, on the same 3,230 pooled
dev tasks, all with the parent heading (ΔnDCG@5 with its bootstrap 95% interval; hit@1:
tasks only the first gets right / only the second, McNemar p):

| comparison | ΔnDCG@5 | Personal | hit@1 | held-out nDCG@5 |
|---|---:|---:|---:|---:|
| F1@all-lr vs F1@all | **+0.023** [+0.018, +0.028] | +0.021 | 265 / 199, p = 0.003 | 0.494 vs 0.450 |
| F1@all-base vs F1@all-lr | **+0.014** [+0.008, +0.022] | +0.018 | 426 / 343, p = 0.003 | 0.505 vs 0.494 |
| F1@all-base vs F1@all | +0.037 [+0.030, +0.044] | +0.038 | 473 / 324, p < 0.001 | 0.505 vs 0.450 |
| F1@all-bank vs F1@all | −0.022 [−0.028, −0.017] | −0.040 | 271 / 318, p = 0.058 | 0.414 vs 0.450 |
| F1@all-lrbank vs F1@all-lr | −0.018 [−0.024, −0.013] | −0.024 | 244 / 281, p = 0.12 | 0.480 vs 0.494 |
| F1@all + I1-sb (w 0.2) vs F1@all | +0.012 [+0.009, +0.016] | +0.001 | 212 / 143, p < 0.001 | – |

Best pooled: **F1@all-base.v2+parent**, nDCG@5 0.474, hit@1 0.603 [upper bound 0.751],
judged@1 0.852; F1@all-lr.v2+parent 0.459 / 0.578; M3.v2 0.337 / 0.437.

- **The higher LR is the better recipe.** At 5e-5 with 10 epochs, F1@all-lr peaked at
  epoch 5 (held-out 0.494) and early stopping ended it at epoch 6; at 2e-5 the schedule
  had decayed to 0 while validation still rose. It also ran without gradient
  checkpointing (12.7 GB peak), at 0.98 s/step instead of 1.48: 41 minutes.
- **e5-base wins, by less than the LR did.** Same old recipe (2e-5, 6 epochs) as F1@all,
  so e5-base with the new LR is untested (round 3). It is ahead of F1@all-lr on every set
  except Personal-synth (−0.004). Its judged@1 is lower
  (0.852 vs 0.877) and its upper bound higher (0.751 vs 0.700): it picks more icons the
  judge never saw, so the gap is if anything understated. Speed: 3.35 s/step with
  checkpointing (the worst case did not fit in 85% of the T4), 138 minutes.
- **Size and speed of e5-base** (measured on the M1 Mac, PyTorch CPU, 2 threads, one query
  at a time): 278M parameters (192M in the frozen word embeddings, 86M in the 12
  transformer layers; e5-small 118M = 96M + 22M), 768-d vectors, 34 ms p50 / 69 ms p95 per
  query against 9.6 / 14.5 ms, checkpoint 1.1 GB against 470 MB. Decision (author,
  2026-11-17): the deployed model stays e5-small; bigger models are teachers, with the
  option of shipping a bigger one (or several sizes) if it is much better.
- **Full-catalogue negatives hurt**, most on Personal, and also on held-out pool tasks.
  The likely cause is false negatives: every icon outside the judge's ~113 seen ones
  becomes a negative, including good ones it never saw (12–15% of top-1s are such icons).
  In-batch negatives are mostly icons graded for *other* tasks, a safer sample. Soft
  targets from a teacher give those icons mass instead (round 3).
- **Image fusion** helps a little pooled, nothing on Personal; I1-sb alone is weak (0.168,
  but judged@1 0.44, so heavily underestimated). No jina-clip-v2 vectors came back (the run
  guide expected its remote-code load to be the fragile one); SigLIP 2 so400m glyph
  vectors exist, not scored yet.
- The parent heading helps every run on Personal (+0.017 for e5-base) and hurts on
  Realistic (−0.012), as in round 1.

## 11. Round 3: teachers and distillation (built 2026-11-17)

Plan, budget and schedule: [next-data-and-distillation.md](next-data-and-distillation.md);
run guide: [f1-kaggle-run.md](f1-kaggle-run.md). Changes in `scripts/train_f1.py`:

- **Teachers:** `F1@all-base-lr` (e5-base, LR 3e-5, 10 epochs) and `F1@all-large`
  (multilingual-e5-large, 560M parameters, same prefixes and pooling; 2e-5, 5 epochs).
  On a T4, e5-large fits only with `--chunk-tokens 2048` (in its preset). The batch's texts
  are encoded in chunks of about 2k tokens, each under an outer activation checkpoint that
  keeps only the output vectors and reruns the chunk in the backward pass. The loss still
  sees the whole batch, so the gradients are those of batch 128 (the effect of GradCache,
  checked on CPU to 3e-7 relative), and activation memory no longer grows with the number
  of icons in the batch.
- **Teacher scores** (`--score`, or automatically before a student run): the best finished
  teacher by held-out nDCG@5 encodes every training text, title and parent forms, and keeps
  its top 64 icons with scaled scores (`<out>/teacher/<run>.npz`, rows of queries.jsonl).
- **Distillation loss** (`--kd-weight`, `--kd-temp`): KL(teacher ‖ student) over the whole
  catalogue, fresh vectors for the batch's icons and the stale bank (§10) for the rest,
  held-out icons excluded on both sides; added to the graded loss of §4, which stays.
  Unlabelled rows count only here. This is the bank of §10 with soft targets: an icon the
  judge never saw is no longer a plain negative.
- **New rows** (`tcr/finetune.py`, `scripts/f1_data.py`): `distill-mslatte`, the 5,729
  MS-LaTTE tasks in no pool or eval set; later `distill-cand` (generated Personal-style
  tasks) and `para-*` rewrites of judged tasks, used with the original's grades where the
  teacher still ranks a grade-3 icon in its top 10 (`--para graded`) or with teacher
  targets only (`--para kd`); and tasks of the actively selected pools (`--sel`). None of
  them changes the rows earlier runs train on (checked: the rebuilt queries.jsonl has
  round 2's rows byte for byte, plus the new ones).
- **Students:** `F1@all-kd` (e5-small, the LR recipe, KD on the existing texts) and
  `F1@all-kd-ms` (+ MS-LaTTE). Rounds 4–5 add the rewrites, the candidates and the new
  Argon labels (presets `round4`, `round5`).

### Round 3 results (ran 2026-11-18/19; extra grades 2026-11-20)

Silver leaderboards: [results/silver/2026-11-19.md](../results/silver/2026-11-19.md) (plain)
and [results/silver/2026-11-20-extra.md](../results/silver/2026-11-20-extra.md) (with the
grades of every unjudged top-1 of the five leaders, below); logs in
[results/f1/](../results/f1/). Both students learned from F1@all-base-lr: e5-large finished
after them. Same format as round 2, all with the parent heading, on the extra-graded gold:

| comparison | ΔnDCG@5 | Personal | hit@1 | held-out nDCG@5 |
|---|---:|---:|---:|---:|
| F1@all-base-lr vs F1@all-base | +0.012 [+0.007, +0.016] | +0.022 | 243 / 213, p = 0.17 | 0.543 vs 0.505 |
| F1@all-large vs F1@all-base-lr | **+0.028** [+0.021, +0.035] | +0.019 | 424 / 314, p < 0.001 | 0.565 vs 0.543 |
| F1@all-kd vs F1@all-lr | +0.005 [+0.000, +0.009] | +0.013 | 173 / 195, p = 0.27 | 0.509 vs 0.494 |
| F1@all-kd-ms vs F1@all-lr | **+0.009** [+0.004, +0.014] | +0.016 | 252 / 210, p = 0.06 | 0.516 vs 0.494 |
| F1@all-kd-ms vs F1@all-kd | +0.004 [−0.000, +0.008] | +0.003 | 191 / 127, p < 0.001 | 0.516 vs 0.509 |
| F1@all-base-lr vs F1@all-kd-ms | +0.023 [+0.016, +0.030] | +0.031 | 426 / 308, p < 0.001 | 0.543 vs 0.516 |

Best pooled (extra-graded): **F1@all-large.v2+parent**, nDCG@5 0.543, hit@1 0.697; the best
e5-small, F1@all-kd-ms.v2+parent, 0.493 / 0.626; F1@all-lr.v2+parent 0.484 / 0.613; M3.v2
0.337 / 0.437. On the plain gold the same order: 0.513 / 0.467 / 0.459.

- **e5-large is the teacher.** It beats e5-base-lr on every set (most on Realistic and
  Public-expanded, +0.05; least on Personal and Public-short, +0.02) in 5 epochs and 6.3 h on a T4 with chunked encoding
  (§11; no layer checkpointing needed). Its held-out curve was still rising at the last
  evaluation (+0.003 per evaluation), partly the LR decaying to 0: round 4 runs it for 8
  epochs (`F1@all-large-e8`).
- **e5-base gains from the LR recipe**, less than e5-small did (+0.012 vs +0.023), more on
  Personal (+0.022).
- **Distillation keeps only part of the teacher's lead.** The teacher (e5-base-lr) was
  0.032 ahead of F1@all-lr on silver; F1@all-kd-ms recovers 0.009 of it (28%; 35% on
  Personal), short of the ≥ half the plan aimed at. On held-out pool tasks it recovers
  45% (0.022 of 0.049), so part of what the student learns is the teacher's view of the
  pool's own labels. Round 4 repeats both students with e5-large (`-L`), whose lead over
  F1@all-lr is 0.059.
- **The 5.7k unlabelled MS-LaTTE tasks add a little** (+0.004, interval touching 0; hit@1
  191 / 127), nothing on Personal. Cheap text helps only through the teacher, so its value
  is bounded by how much the student can absorb.
- **Grading the unjudged picks** (`grade_unjudged.py`, g1: 1,421 picks of the five leaders on
  971 dev tasks, each graded by its eval set's own judge model: Argon 860 tasks, Flash 111; $4.7): on 50 blind
  calibration icons the graders gave the same hit (grade ≥ 2) as the original judge on 48
  and the same grade on 46, so the grades are usable. Only **30% of the unjudged top-1s are
  hits** (Argon 30%, Flash 32%), against ~72% of the judged ones: *hit@1 ub* overstates a
  method by far. Per method, the share of its unjudged top-1s that are hits rises with
  model size (e5-small 0.29, kd-ms 0.32, e5-base 0.34, e5-base-lr 0.35, e5-large 0.38),
  so bigger models were underrated a little on the plain gold, but the order holds. Every
  graded method gains ~0.03 nDCG@5; differences between them barely move (≤ 0.004). From
  now on, compare graded methods on the `-extra` table and ungraded ones on the plain
  table; a new method's unjudged picks are best graded before close calls.
- **Other languages** (the translated eval set, DE FR PT IT ZH JA PL, 1,010 dev tasks each;
  [2026-11-20-xling](../results/silver/2026-11-20-xling.md)): F1@all-kd-ms.v2+parent scores
  0.456–0.482 against 0.516 on the original text, and gains more over the untuned
  e5-small in every language (+0.13 to +0.17) than on the original (+0.09). No pool
  translations are needed (next-data-and-distillation.md step 2).

## 12. Round 4: the e5-large teacher, rewrites, generated tasks (ran 2026-11-20)

Queues and questions: [f1-kaggle-run.md](f1-kaggle-run.md) "Round 4". Every student learned
from F1@all-large (pinned); the e5-large teacher scored every training row first (input of
`select_active.py`). One session, both GPUs; the e8 run took 8.1 h.

### Round 4 results

Silver leaderboard: [results/silver/2026-11-20.md](../results/silver/2026-11-20.md) (plain
gold: the round-4 runs' unjudged picks are not graded yet); logs in
[results/f1/](../results/f1/). Paired, all with the parent heading:

| comparison | ΔnDCG@5 [95%] | Personal | Realistic | hit@1 | held-out nDCG@5 |
|---|---:|---:|---:|---:|---:|
| F1@all-large-e8 vs F1@all-large | **+0.006** [+0.002, +0.009] | −0.001 | −0.002 | 172 / 141, p = 0.09 | 0.576 vs 0.565 |
| F1@all-kd-L vs F1@all-kd | +0.003 [−0.000, +0.006] | +0.002 | +0.007 | 139 / 106, p = 0.04 | 0.517 vs 0.509 |
| F1@all-kd-ms-L vs F1@all-kd-ms | +0.002 [−0.001, +0.006] | +0.004 | +0.008 | 122 / 143, p = 0.22 | 0.516 vs 0.516 |
| F1@all-kd-gen vs F1@all-kd-ms-L | +0.004 [+0.000, +0.007] | +0.002 | +0.001 | 176 / 131, p = 0.01 | 0.527 vs 0.516 |
| F1@all-kd-para vs F1@all-kd-L | +0.004 [−0.000, +0.008] | +0.003 | +0.005 | 193 / 169, p = 0.23 | 0.530 vs 0.517 |
| F1@all-lr-para vs F1@all-lr | **+0.019** [+0.014, +0.025] | +0.023 | +0.038 | 284 / 237, p = 0.04 | 0.530 vs 0.494 |
| F1@all-lr-para vs F1@all-kd-L | **+0.012** [+0.006, +0.017] | +0.007 | +0.031 | 259 / 227, p = 0.16 | 0.530 vs 0.517 |
| F1@all-kd-para vs F1@all-lr-para | −0.007 [−0.013, −0.002] | −0.004 | −0.026 | 233 / 241, p = 0.75 | 0.530 vs 0.530 |
| F1@all-large-e8 vs F1@all-lr-para | +0.040 | +0.035 | +0.066 | | 0.576 vs 0.530 |

Best pooled (plain gold): **F1@all-large-e8.v2+parent**, nDCG@5 0.519, hit@1 0.653
(F1@all-large 0.513 / 0.644); the best e5-small, **F1@all-lr-para.v2+parent**, 0.479 / 0.592
(Personal 0.437, Realistic 0.453); F1@all-kd-gen 0.473; F1@all-lr 0.459; M3.v2 0.337 / 0.437.

- **Rewrites with the original's grades are the best cheap text so far.** Four rewrites per
  judged task (terse, reworded, casual ES, casual RU), each kept only where the teacher still
  ranks one of the original's grade-3 icons in its top 10 (5,604 of 34,650 dropped), lift
  e5-small by +0.019, most on Realistic (+0.038) and Personal (+0.023): the register
  variation the eval sets have and the pool lacked. The same rewrites with teacher targets
  only (`-para`, kd) give a third of that (+0.004 over kd-L): the original's grades carry
  more than the teacher's view of them.
- **A better teacher hardly moves the student.** With e5-large instead of e5-base-lr, the
  distilled students gain +0.002–0.003. F1@all-large is 0.054 ahead of F1@all-lr, and
  F1@all-kd-L keeps 0.008 of that (15%; round 3's e5-base-lr teacher: 28%). Distillation as
  built (KL to the teacher's scores over the catalogue, top 64 kept per text) is not where
  the next gains are; graded text is.
- **The 11k generated Personal-style tasks add a little** (+0.004, hit@1 176 / 131,
  p = 0.01), not on Personal (+0.002): unlabelled text through the teacher again.
- **The longer schedule helps e5-large a little.** The 8-epoch run peaked at epoch 5 (its LR
  decays more slowly than the 5-epoch run's) and stopped at epoch 6 by patience; +0.006 on
  silver, from the public sets and Personal-synth, not Personal or Realistic. Round 5's
  teacher keeps the 8-epoch schedule.
- **A bug in the evaluation schedule** (found here, fixed for round 5): with an odd epoch
  (401 steps, 2 evaluations per epoch) the training loop evaluated at in-epoch step 400 and
  again at the epoch's end one step later. The second evaluation could only tie or lose,
  so it spent one of the 3 patience slots: runs stopped after ~1 epoch without gain instead
  of ~1.5. It changes when runs stop, not their best checkpoints, so earlier results stand.
- **Other languages** ([2026-11-20-xling](../results/silver/2026-11-20-xling.md), nDCG@5
  with the parent heading): F1@all-lr-para is the best e5-small in all 7 languages (DE
  0.471, FR 0.478, PT 0.485, IT 0.469, ZH 0.495, JA 0.484, PL 0.464), +0.008 to +0.032
  over F1@all-lr, although its rewrites add only casual ES and RU: varied phrasing
  carries across languages. Still no pool translations needed.

**With every leader's top-1 graded** (g1–g3, 2026-11-21,
[2026-11-21-extra](../results/silver/2026-11-21-extra.md); judged@1 = 1.000 for all five
below, paired with the parent heading):

| comparison | ΔnDCG@5 [95%] | Personal | Realistic | hit@1 |
|---|---:|---:|---:|---:|
| F1@all-large-e8 vs F1@all-large | +0.005 [+0.002, +0.009] | −0.001 | −0.001 | 174 / 129, p = 0.01 |
| F1@all-lr-para vs F1@all-lr | **+0.021** [+0.015, +0.026] | +0.025 | +0.037 | 306 / 233, p = 0.002 |
| F1@all-kd-gen vs F1@all-kd-ms | +0.006 [+0.002, +0.010] | +0.006 | +0.009 | 190 / 166, p = 0.22 |
| F1@all-lr-para vs F1@all-kd-ms | +0.012 [+0.006, +0.017] | +0.009 | +0.041 | 260 / 229, p = 0.17 |
| F1@all-kd-gen vs F1@all-lr-para | −0.005 [−0.010, +0.000] | −0.003 | −0.032 | 246 / 253, p = 0.79 |
| F1@all-large-e8 vs F1@all-lr-para | +0.045 [+0.037, +0.053] | +0.040 | +0.070 | 550 / 308, p < 0.001 |

Pooled: F1@all-large-e8 0.552 / hit@1 0.711, F1@all-large 0.547, F1@all-lr-para 0.507 /
0.636, F1@all-kd-gen 0.502, F1@all-lr 0.487. Grading moves nothing: graded rewrites stay
the best e5-small text (now with p = 0.002 on hit@1), and the rest of round 4's answers stand.

### Round 5 inputs (2026-11-21)

Vertex v2 judged the 3,000 selected tasks (next-data-and-distillation.md §4). No model has
trained on them, so round 4's scoring pass (`--score`, data/private/f1/teacher/) gives
a fresh eval of its models on new Personal-style and MS-LaTTE text (title, parent where
present; nDCG@5 / hit@1):

| model | all (2,999) | random (1,000) | active (1,999) | random synth / ms | active synth / ms |
|---|---:|---:|---:|---:|---:|
| F1@all-large | 0.554 / 0.626 | 0.637 / 0.761 | 0.512 / 0.559 | 0.741 / 0.799 | 0.563 / 0.550 (hit@1) |
| F1@all-base-lr | 0.522 / 0.618 | 0.607 / 0.732 | 0.480 / 0.560 | 0.731 / 0.735 | 0.565 / 0.551 (hit@1) |
| F1@all-lr | 0.465 / 0.571 | 0.568 / 0.702 | 0.414 / 0.506 | 0.676 / 0.752 | 0.515 / 0.486 (hit@1) |

- **Selection found hard tasks:** −0.20 hit@1 for the teacher, −0.20 for e5-small,
  on Personal-style and MS-LaTTE alike. Whether hard tasks teach more is round 5's
  question (rand1k vs act1k; 1k-rand vs 1k-act).
- The judge's candidates included F1@all-large's top 15, so its top-1 is always judged
  (judged@1 0.99, the others 0.93–0.97) and its numbers are a little favoured.
- On random fresh tasks the e5-small student is 0.06 hit@1 behind the teacher, as on
  silver (0.07 for F1@all-lr vs F1@all-large).

## 13. Round 5: active vs random labels, the retrained teacher, the final student

Queues: [f1-kaggle-run.md](f1-kaggle-run.md) "Round 5". The first session (2026-11-21)
ran out of disk after four runs; the other four ran in a retry commit (same guide), scored
2026-11-22 (second half below).

### Round 5 results, first half: active vs random (2026-11-21)

Silver leaderboard: [results/silver/2026-11-21.md](../results/silver/2026-11-21.md); logs in
[results/f1/](../results/f1/). Paired from the stored rankings with
`scripts/silver_paired.py --extra-grades g1,g2,g3` (the new runs' unjudged top-1s are not
graded: judged@1 0.82–0.87; with the judge's gold alone every Δ below moves ≤ 0.001):

| comparison | view | ΔnDCG@5 [95%] | Personal | Realistic | hit@1 |
|---|---|---:|---:|---:|---:|
| F1@all-lr-act1k vs F1@all-lr-rand1k | title | −0.002 [−0.007, +0.002] | +0.003 | −0.020 | 197 / 185, p = 0.57 |
| | parent | +0.000 [−0.004, +0.004] | +0.001 | +0.015 | 184 / 183, p = 1.00 |
| F1@1k-act vs F1@1k-rand | title | **−0.007** [−0.011, −0.004] | −0.007 | +0.003 | 127 / 146, p = 0.28 |
| | parent | **−0.007** [−0.010, −0.003] | −0.005 | −0.001 | 112 / 148, p = 0.03 |
| F1@all-lr-rand1k vs F1@all-lr | parent | +0.003 [−0.002, +0.007] | +0.012 | −0.021 | 203 / 195, p = 0.73 |
| F1@all-lr-act1k vs F1@all-lr | parent | +0.003 [−0.002, +0.008] | +0.013 | −0.006 | 216 / 207, p = 0.70 |
| F1@1k-rand vs F1@1k | title | +0.001 [−0.003, +0.004] | +0.000 | −0.000 | 120 / 111, p = 0.60 |

Pooled nDCG@5 / hit@1 (plain gold): F1@all-lr-act1k.v2+parent 0.463 / 0.579,
F1@all-lr-rand1k 0.462 / 0.578, F1@all-lr 0.459 / 0.578; F1@1k-rand.v2 0.364 / 0.474,
F1@1k 0.364 / 0.471, F1@1k-act 0.358 / 0.466.

- **Active selection did not beat random.** On top of the 8.9k pool the two tie (Δ 0.000
  with the parent heading). Alone, the active 1k are worse than a random 1k (−0.007, the
  interval excludes 0; hit@1 112 / 148 with the parent heading, p = 0.03). The selection
  found hard tasks (round 4's teacher: hit@1 0.56 on them vs 0.76 on random ones, "Round 5
  inputs"), and hard, often ambiguous tasks teach a small training set less than typical
  ones: the cold-start weakness of uncertainty sampling.
- **The held-out numbers pointed the other way** (act1k 0.515 vs rand1k 0.507; 1k-act 0.340
  vs 1k-rand 0.346): held-out icons are a different question from silver, and the
  differences are as small there. Silver decides.
- **+1k tasks on 8.9k gave +0.003** with either selection, as the learning curve predicts
  (+0.03 per tripling: log₃(9.9 / 8.9) × 0.03 ≈ +0.003), and too small to resolve with
  1k. The gain is on Personal (+0.012) and is lost on the other sets; both selections show
  it, so it comes from the new tasks' Personal style, not from how they were chosen.
  F1@all-lr-all3k (+3k, about +0.008 by the curve) is the measurable point.
- **The experiment reproduces:** a new random 1k of the larger pool matches F1@1k (round 1's
  random 1k) to 0.001.
- **For the price:** a judged 1k costs ~$19 and gives +0.003; graded rewrites of the
  existing pool gave +0.021 for a few dollars of Flash (round 4; v1 was $31 with its
  11k candidates at $28.8).

### Round 5 results, second half: all3k, the final student, the retrained teacher (2026-11-22)

The retry commit finished all four runs (GPU 0's three in 8.3 h of training, GPU 1's e5-large in 9.8 h,
stopped by patience before `--max-minutes`). Silver: [2026-11-22](../results/silver/2026-11-22.md)
(plain gold), [2026-11-22-extra](../results/silver/2026-11-22-extra.md) (g1–g4). **g4**
graded the four runs' 447 unjudged top-1s (+parent) for $1.85. Calibration agreed on hit for
50/50 and on grade for 44/50; 30% of the picks are hits, as in g1–g3. Every new +parent row
now has judged@1 = 1.000. F1@all-lr-rand1k was not graded (judged@1 0.86), so its row below
slightly favours all3k; plain gold gives the same Δ (+0.009). Grading moved every Δ below by
≤ 0.003 compared with plain gold. Paired with `silver_paired.py --extra-grades g1,g2,g3,g4`:

| comparison | view | ΔnDCG@5 [95%] | Personal | Realistic | hit@1 | held-out nDCG@5 |
|---|---|---:|---:|---:|---:|---:|
| F1@all-lr-all3k vs F1@all-lr | title | +0.008 [+0.003, +0.013] | +0.014 | −0.015 | 229 / 206, p = 0.29 | 0.517 vs 0.494 |
| | parent | **+0.013** [+0.008, +0.018] | +0.022 | −0.007 | 242 / 183, p < 0.01 | |
| F1@all-lr-all3k vs F1@all-lr-rand1k | parent | +0.009 [+0.004, +0.013] | +0.008 | +0.013 | 226 / 182, p = 0.03 | 0.517 vs 0.507 |
| F1@all-lr-para-all3k vs F1@all-lr-para | title | +0.010 [+0.006, +0.015] | +0.013 | +0.007 | 220 / 169, p = 0.01 | 0.544 vs 0.530 |
| | parent | +0.009 [+0.005, +0.013] | +0.008 | +0.017 | 217 / 167, p = 0.01 | |
| F1@all-lr-para-all3k vs F1@all-lr-all3k | parent | **+0.019** [+0.013, +0.025] | +0.013 | +0.062 | 297 / 233, p = 0.01 | 0.544 vs 0.517 |
| F1@all-kd-final vs F1@all-lr-para-all3k | title | +0.017 [+0.012, +0.022] | +0.018 | +0.023 | 257 / 215, p = 0.06 | 0.561 vs 0.544 |
| | parent | **+0.013** [+0.008, +0.018] | +0.013 | −0.001 | 238 / 213, p = 0.26 | |
| F1@all-kd-final vs F1@all-lr-para | parent | **+0.022** [+0.017, +0.027] | +0.022 | +0.016 | 283 / 208, p < 0.001 | 0.561 vs 0.530 |
| F1@all-large-all3k vs F1@all-large-e8 | title | +0.010 [+0.005, +0.015] | +0.012 | +0.013 | 264 / 225, p = 0.09 | 0.589 vs 0.576 |
| | parent | **+0.010** [+0.005, +0.015] | +0.013 | +0.011 | 240 / 231, p = 0.71 | |
| F1@all-large-all3k vs F1@all-kd-final | parent | +0.033 [+0.025, +0.040] | +0.031 | +0.062 | 485 / 309, p < 0.001 | 0.589 vs 0.561 |

Leaders (g1–g4, +parent; nDCG@5 / hit@1):

| method | pooled | Personal | Personal-synth | Realistic | Public-short | Public-expanded |
|---|---:|---:|---:|---:|---:|---:|
| **F1@all-large-all3k** | **0.567 / 0.714** | 0.526 / 0.68 | 0.571 / 0.72 | 0.562 / 0.70 | 0.692 / 0.84 | 0.576 / 0.71 |
| F1@all-large-e8 | 0.557 / 0.711 | 0.513 / 0.66 | 0.561 / 0.72 | 0.551 / 0.70 | 0.691 / 0.86 | 0.571 / 0.71 |
| **F1@all-kd-final** | **0.534 / 0.659** | 0.495 / 0.63 | 0.560 / 0.68 | 0.499 / 0.60 | 0.649 / 0.77 | 0.524 / 0.64 |
| F1@all-lr-para-all3k | 0.521 / 0.651 | 0.481 / 0.62 | 0.548 / 0.68 | 0.500 / 0.61 | 0.635 / 0.76 | 0.501 / 0.61 |
| F1@all-lr-para | 0.512 / 0.636 | 0.473 / 0.60 | 0.532 / 0.65 | 0.484 / 0.58 | 0.636 / 0.78 | 0.499 / 0.63 |
| F1@all-lr-all3k | 0.503 / 0.632 | 0.468 / 0.60 | 0.523 / 0.66 | 0.438 / 0.56 | 0.623 / 0.75 | 0.509 / 0.63 |
| F1@all-lr | 0.490 / 0.613 | 0.447 / 0.56 | 0.508 / 0.64 | 0.445 / 0.56 | 0.626 / 0.77 | 0.498 / 0.61 |
| M3.v2 | 0.336 / 0.437 | 0.260 / 0.34 | 0.343 / 0.43 | 0.373 / 0.50 | 0.500 / 0.66 | 0.418 / 0.55 |

(Plain gold, +parent: F1@all-large-all3k 0.527 / 0.650, F1@all-kd-final 0.497 / 0.608,
F1@all-lr-para-all3k 0.486, F1@all-lr-all3k 0.471.)

Translated eval set ([2026-11-22-xling](../results/silver/2026-11-22-xling.md), nDCG@5,
+parent, 1,010 tasks per language):

| | src | de | fr | pt | it | zh | ja | pl |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M1.v2 | 0.423 | 0.335 | 0.303 | 0.303 | 0.303 | 0.342 | 0.340 | 0.303 |
| F1@all-lr-para | 0.530 | 0.471 | 0.478 | 0.485 | 0.469 | 0.495 | 0.484 | 0.464 |
| F1@all-lr-para-all3k | 0.534 | 0.474 | 0.482 | 0.488 | 0.472 | 0.504 | 0.491 | 0.466 |
| F1@all-kd-final | 0.546 | 0.485 | 0.480 | 0.498 | 0.482 | 0.511 | 0.494 | 0.470 |
| **F1@all-large-all3k** | **0.597** | **0.585** | **0.571** | **0.587** | **0.594** | **0.569** | **0.568** | **0.583** |

- **The +3k judged tasks landed on the learning curve.** Title only, F1@all-lr-all3k gains
  +0.008 over F1@all-lr. The curve predicted +0.008 (+0.03 per tripling:
  log₃(11.9/8.9) × 0.03). With the parent heading it is +0.013, most of it on Personal
  (+0.022), where the new tasks' style is; Realistic loses a little (−0.007 to −0.015).
  Against the +1k random run, +2k more tasks give +0.009. So more labels still pay at the
  curve's rate, and the rate is small: ~+0.005 per $50 for e5-small. The big model gains
  more from the same labels: +0.010 for e5-large.
- **Graded rewrites still add on the larger pool:** +0.019 over all3k alone, as in round 4
  (+0.021), mostly on Realistic (+0.062). The +3k tasks and the rewrites add up
  (para-all3k vs para +0.009/+0.010).
- **Distillation now adds on top of graded rewrites:** kd-final vs its control
  para-all3k is +0.013 (+parent) and +0.017 (title), on Personal +0.013–0.018. In round 4,
  teacher targets *in place of* the rewrites' grades lost (kd-para −0.007). Here the
  rewrites keep their grades and the teacher's soft targets come on top, with 13.7k
  unlabelled texts. The two signals stack. **F1@all-kd-final is the best e5-small**:
  0.534 / 0.659, +0.022 over round 4's best (F1@all-lr-para), and better in every eval
  set. It is the small model's candidate (deployment.md "Two models").
- **The teacher retrained on 11.9k tasks** gains +0.010 (F1@all-large-all3k vs e8;
  Personal +0.013, Realistic +0.011). It peaked at epoch 5 of 8 again and stopped at 6.5 by
  patience (589 min). **F1@all-large-all3k is the best model**, 0.567 / 0.714, and the big
  model's candidate.
- **The student's gap to the teacher shrank** from 0.045 (round 4: e8 vs lr-para) to 0.033
  (large-all3k vs kd-final); Realistic is still +0.062 for the teacher.
- **e5-large barely loses to translation.** In every language it scores 0.568–0.594 against
  0.597 on the original text (−0.003 to −0.029). The e5-small students lose 0.035–0.076,
  most in PL, IT and DE. For the many-languages goal, the big model is the multilingual one.
  The small model would be the one to get pool translations, if any (backlog).
- **Held-out curves:** e5-large and all3k stopped by patience, near their best. The two
  rewrite students had their best evaluation at the last step (epoch 10), but they flattened
  over the last 2–3 epochs (+0.001–0.002 per evaluation, the LR decayed to zero). A longer
  schedule would be worth at most a few thousandths. Held-out and silver agree on every
  comparison's sign this time.

## 14. Round 6a: rewrites for e5-large, students of the retrained teacher (ran 2026-11-22/23)

Plan `round6` in train_f1.py (f1-kaggle-run.md "Round 6a"). GPU 1's two students finished
(174 and 130 min); GPU 0's `F1@all-large-para-all3k` paused at step 2894 of 3116 and
resumes in a short second session (f1-kaggle-run.md "Round 6a outcome and the resume"). At
the pause its val nDCG@5 was 0.5909, against 0.5886 for F1@all-large-all3k, the run it
would replace: graded rewrites may give e5-large little (held-out only; silver after the
resume).

Silver: [2026-11-23](../results/silver/2026-11-23.md) (plain gold). g5 grades the top 10 of
F1@all-large-all3k and F1@all-kd-final, not of the new runs, so the g1–g5 rows slightly
favour kd-final; they agree with plain gold. Paired (`silver_paired.py`):

| comparison | gold | view | ΔnDCG@5 [95%] | Personal | Realistic | hit@1 | held-out nDCG@5 |
|---|---|---|---:|---:|---:|---:|---:|
| kd-final-L2 vs kd-final | plain | title | −0.004 [−0.008, +0.000] | −0.005 | −0.011 | 159 / 187, p = 0.15 | 0.557 vs 0.561 |
| | plain | parent | −0.001 [−0.005, +0.003] | +0.001 | −0.007 | 177 / 183, p = 0.79 | |
| | g1–g5 | parent | −0.001 [−0.005, +0.003] | +0.002 | −0.007 | 185 / 174, p = 0.60 | |
| kd-final-L2-t2 vs kd-final-L2 | plain | title | −0.030 [−0.036, −0.024] | −0.032 | −0.007 | 240 / 330, p < 0.001 | 0.517 vs 0.557 |
| | plain | parent | **−0.036** [−0.042, −0.031] | −0.042 | −0.033 | 237 / 339, p < 0.001 | |
| | g1–g5 | parent | −0.039 [−0.044, −0.034] | −0.045 | −0.036 | 229 / 336, p < 0.001 | |
| kd-final-L2 vs large-all3k | plain | parent | −0.031 [−0.039, −0.023] | −0.027 | −0.076 | 330 / 473, p < 0.001 | 0.557 vs 0.589 |

(Plain gold, +parent: F1@all-kd-final 0.497 / 0.608, -L2 0.496 / 0.606, -L2-t2 0.460 /
0.575, F1@all-large-all3k 0.527 / 0.650.)

- **A better teacher did not make a better student.** The retrained teacher is +0.010 over
  e8, and its student ties with e8's (−0.001, interval ±0.004). Round 4 measured that
  distillation passes on ~15% of a teacher's lead, which predicts +0.0015 here, too small
  to see. The student's gap to the teacher stays 0.031. The small model is held back by its
  own capacity or by its data, not by its teacher: a stronger e5-large teacher is not the
  way to improve e5-small. kd-final stays the small model's candidate (a tie, and it was
  first).
- **Softer targets hurt clearly.** KD at temperature 2 loses 0.030–0.039 on silver and 0.040
  held out, on every eval set, and was behind from the first epoch (val 0.452 vs 0.475 at
  epoch 1, then 0.03–0.04 below all the way; stopped by patience at epoch 7.5). It also
  lowers recall@10 on held-out icons (0.58 vs 0.67), so the flattened tail did not carry
  "dark knowledge" that generalises to unseen icons. Over a catalogue of ~4,000 icons, T = 2
  spreads the teacher's mass over hundreds of weak icons, and the student learns that flat
  tail instead of the sharp top that hit@1 needs. T = 1 stays; whether T < 1 (sharper
  than the teacher) helps is an open, cheap question for a later round.

**The resumed e5-large run (2026-11-23).** `F1@all-large-para-all3k` finished in a 48-min
second session (step 3116, val nDCG@5 0.5918 against 0.5886 for F1@all-large-all3k).
Silver, gold + g1–g6, +parent (`silver_paired.py`):

| comparison | ΔnDCG@5 [95%] | Personal | Realistic | hit@1 |
|---|---:|---:|---:|---:|
| large-para-all3k vs large-all3k | **+0.008** [+0.003, +0.012] | +0.006 | +0.019 | 253 / 174, p < 0.001 |
| large-para-all3k vs kd-final | +0.050 [+0.043, +0.058] | +0.050 | +0.083 | 507 / 252, p < 0.001 |
| VLM reranker vs large-para-all3k | +0.188 [+0.180, +0.196] | +0.214 | +0.191 | 723 / 73, p < 0.001 |

(Plain gold, +parent: 0.536 / 0.673 against 0.527 / 0.650.)

- **Graded rewrites help e5-large too, at about half the gain**: +0.008 against e5-small's
  +0.019 (round 4). The bigger encoder already reads the terse and reworded registers
  better, so rewrites teach it less. g5 graded F1@all-large-all3k's top 10, not this run's,
  so the comparison slightly favours the older run; the gain holds on plain gold too
  (+0.009).
- **It is the big model's new candidate** (deployment.md; export only when asked).
- The VLM reranker over the same model's top 20 is still far ahead
  (argon-experiments.md "Batch 2 results"): the first stage's top 20 holds better icons
  than its top 1, which is what round 6b's VLM arms and the planned reranker
  ([reranker-plan.md](reranker-plan.md)) try to use.

## 15. Round 6b: batch 2's data, and do VLM labels train? (built 2026-11-23)

The data (`f1_data.py build --teachers F1-all-large-e8`) keeps round 5's 173,381 rows
byte for byte and in order, and appends the new rows, so round 5's teacher scores stay valid
for them. F1@all-large-e8's scores were extended on the Mac to the new rewrite rows (the
only new rows a run without distillation asks a teacher about) and ship in the tarball
(`teacher/F1-all-large-e8.npz`), so a session needs no teacher checkpoint. New rows: the
minimal pairs (`mp-*`), the adversarial tasks (`adv-*`, + ES/RU, rewrites `para-adv-*`),
and `vlm.jsonl` beside queries.jsonl (the VLM's order and grades of its 20 icons, for the
1,000 training tasks and the 3,000 candidates; candidates are `distill-*` rows already).

New in train_f1.py:
- `--adv`: the adversarial rows; their rewrites follow `--para` (teacher-filtered).
- `--vlm-rows train|cand`: the VLM's grades as the rows' labels, calibrated on the tasks
  with both labels (3 and 2 kept, 1 masked, 0 a hard negative; argon-experiments.md
  "Batch 2 results"); for `train` they replace the judge's on the task's own rows
  (rewrites keep the judge's).
- `--vlm-only`, `--vlm-n`, `--train-langs`: one VLM set alone, for the label A/B.
- `--vlm-kd train,cand --vlm-weight w --vlm-k 5`: a listwise term, **top-k ListMLE**
  (Plackett–Luce likelihood of the VLM's order; Xia et al. 2008): for each row with a VLM
  list, −Σ_{j<k} [s_{π(j)} − log Σ_{m≥j} exp s_{π(m)}] / k over the list's ≤ 20 icons, k =
  the VLM's count of grade ≥ 2 clipped to [1, 5]. Student scores use fresh vectors for the
  batch's icons and the stale bank for the rest, as in distillation, so the gradient
  reaches the query tower. Unlabelled candidates join as rows that train on this term
  alone. This is the cross-modal distillation of #5: an image-reading reranker's order,
  learnt by a text-only encoder at no query cost.

Plans: `round6b` (the arms of the control F1@all-lr-para-all3k, e5-small, ~3.3 h each:
-mp, -mpp, -adv, -vc, -vkd, -s1) and `round6b-ab` (F1@1k's recipe, ~20 min each, EN rows
only: -vj, -vv, -vc, -vc3k, and seeds -s1 of the first three). Questions:
1. **Do VLM labels train as well as the judge's?** F1@1k-vv vs F1@1k-vj (the same 1,000
   texts). The first stage trained on these tasks, so its top 20 already holds the judge's
   picks: the VLM's grades have an easier list here than on new text.
2. **On honest lists?** F1@1k-vc (1,000 candidates the first stage never trained on) vs
   F1@1k-vv, and -vc3k for the size. Against round 1's curve: F1@1k 0.364 → F1@3k 0.393
   (EN/ES/RU rows there, so compare the arms with each other first).
3. **What would more VLM labels buy on top?** -vc (the 3,000 as rows) vs the control.
4. **Does the VLM's order teach more than its grades?** -vkd vs -vc, and vs the control.
5. **Do minimal pairs / adversarial tasks help?** -mp, -mpp, -adv vs the control; -mpp also
   on the contrast set (scripts/contrast_eval.py).
6. **How large is seed noise?** -s1 vs the control (never measured; every Δ so far is a
   bootstrap over tasks with one seed) and the three -s1 pairs at the 1k size.

The arms with adversarial rows train on tasks seeded from validation tasks, so their
held-out numbers read a little high; silver is the measure.

### Round 6b results (ran 2026-11-24/25; silver 2026-11-25)

Three sessions: the label A/B (account 1), then two of the e5-small arms' sessions (account
2). **-vc, -adv and -mpp did not run:** both GPUs' queues copied the shipped teacher scores
into `runs/teacher/` at the same moment, and GPU 0 read the half-copied file (`EOFError` in
its first minute), which ended its whole queue in sessions 2 and 3. The copy is now written to
a temporary name and renamed (train_f1.py `score_texts`). Paired ΔnDCG@5 below is on gold =
judge + g1–g6 (`silver_paired.py`), title view, then parent view.

**Seed noise (question 6).** A second seed moves nDCG@5 by **+0.001 to +0.008** at the 1k
size (three pairs, two views) and by **+0.006 / +0.004** for the control (0.464 → 0.470;
0.486 → 0.491 with the parent). Bootstrap intervals over tasks are narrower than that (the
-s1 pairs' intervals often exclude 0), so from now on **a Δ under ~0.01 between single runs
is noise**, whatever its interval says.

**Label A/B (questions 1–2; F1@1k's recipe, EN rows only).**

| A vs B | title | parent |
|---|---:|---:|
| F1@1k-vv vs -vj (VLM vs judge grades, same 1,000 texts) | −0.002 | +0.001 |
| F1@1k-vc vs -vv (1,000 candidates the first stage never trained on) | +0.004 | −0.005 |
| F1@1k-vc3k vs -vc (3,000 vs 1,000 VLM-graded candidates) | **+0.033** | **+0.031** |

VLM grades train as well as the judge's, on easy lists and on honest ones alike (every Δ is
within seed noise). Size matters far more than whose label it is: 3,000 VLM-graded
candidates gain +0.033, about what the judge's labels gave from 1k to 3k in round 1
(F1@1k 0.364 → F1@3k 0.393, with ES/RU rows there).

**The e5-small arms (questions 4–5; Δ vs the control F1@all-lr-para-all3k).**

| arm | title | parent | vs -s1 (title / parent) | nDCG@5 (parent) |
|---|---:|---:|---:|---:|
| -s1 (seed) | +0.006 | +0.004 | — | 0.491 |
| -mp (790 minimal-pair edits as rows) | +0.007 | +0.005 | +0.001 / +0.001 | 0.491 |
| **-vkd (the VLM's order, ListMLE)** | **+0.019** | **+0.021** | **+0.014 / +0.017** | **0.504** |

- **-vkd is the round's winner**, at three times the seed gap. It is not an artefact of g6
  (which grades the VLM's own picks): on judge-only gold it keeps +0.017 / +0.018 (+0.011 /
  +0.013 vs -s1), and +0.019 / +0.020 with g1–g5. Its parent view (0.504) closes about a
  third of the gap from the control (0.486) to e5-large (F1@all-large-para-all3k, 0.536),
  so an image-reading reranker's order does carry into a text-only student, at no query cost.
- **-mp: no gain.** Within seed noise on silver, and on the contrast set as well (flips
  answered right on both sides: control 0.53 / 0.57 with the parent, -mp 0.56 / 0.58, -s1
  0.58 / 0.57, -vkd 0.59 / 0.63; results/contrast/2026-11-25.md). With ~120 flips the set
  cannot separate a few points.
- Questions 3 (-vc) and the rest of 5 (-mpp, -adv) wait for the rerun.

### Session A: the reruns and the listwise weight (ran 2026-11-26/27; silver 2026-11-27)

[results/silver/2026-11-27.md](../results/silver/2026-11-27.md); paired ΔnDCG@5 on judge +
g1–g6, title / parent view (`silver_paired.py`); held-out nDCG@5 at the end of training.

| arm | vs control | vs -s1 | nDCG@5 (plain, parent) | held-out |
|---|---:|---:|---:|---:|
| control F1@all-lr-para-all3k | — | — | 0.486 | 0.544 |
| -vc (3,000 VLM-graded candidates as rows) | +0.005 / +0.011 | −0.000 / +0.006 | 0.496 | 0.545 |
| -adv (971 adversarial tasks + ES/RU + rewrites) | +0.000 / +0.001 | — | 0.487 | — |
| -mpp (minimal pairs + the pairwise term) | +0.008 / +0.006 | — | 0.492 | — |
| -vkd (listwise, weight 0.5; round 6b) | +0.019 / +0.021 | +0.014 / +0.017 | 0.504 | 0.558 |
| -vkd-w1 (weight 1.0) | +0.016 / +0.013 | — | 0.500 | 0.545 |

- **Weight 0.5 stays.** Doubling the listwise weight loses −0.003 / −0.008 against -vkd
  (−0.014 on Personal with the parent, +0.018 on Realistic) and 0.013 held out. The big
  model's -vkd run uses 0.5; a 0.25 arm checks the other side of the curve.
- **The VLM's order teaches more than its grades** (question 4): -vkd beats -vc by
  +0.014 / +0.010 (p < 0.01) on the same lists. As rows, the 3,000 VLM-graded candidates
  are within seed noise on top of the full data (question 3), although at the 1k size they
  gained +0.033: on top of ~12k judged tasks, 3,000 more graded rows teach little, while the
  order inside each top 20 is information no row carries.
- **Adversarial tasks and minimal pairs: no gain** (question 5), on silver and on the
  contrast set (-mpp both-right 0.51 with the parent, control 0.51;
  results/contrast/2026-11-27.md). Batch 1's and 2's generated text stops here.
- Next (session B, f1-kaggle-run.md): -vkd on the big model, on the small model's
  candidate recipe (kd-final), and at weight 0.25.

### Session B: kd-final with the listwise term, weight 0.25 (ran 2026-11-27/28; silver 2026-11-30)

[results/silver/2026-11-30.md](../results/silver/2026-11-30.md); paired ΔnDCG@5 on judge +
g1–g6, title / parent view. The big run paused at step 2,711 of 3,208.

| comparison | title | parent | nDCG@5 (plain, parent) | held-out |
|---|---:|---:|---:|---:|
| F1@all-kd-final-vkd vs F1@all-kd-final | +0.016 | **+0.020** | 0.515 (0.497) | 0.573 (0.561) |
| F1@all-kd-final-vkd vs F1@all-lr-para-all3k-vkd | +0.017 | +0.014 | | |
| F1@all-lr-para-all3k-vkd-w25 vs -vkd (weight 0.5) | +0.003 | +0.001 | 0.504 (0.504) | 0.563 (0.559) |
| F1@all-large-para-all3k vs F1@all-kd-final-vkd | +0.034 | +0.030 | 0.536 (0.515) | 0.592 (0.573) |

- **The listwise term adds to distillation:** +0.020 over kd-final (+0.017 on judge-only
  gold), as much as it added to the plain recipe (+0.021). F1@all-kd-final-vkd is the small
  model's candidate (export only when asked).
- **The listwise weight does not matter between 0.25 and 0.5** (a tie, and 1.0 lost), so 0.5 stays.
- **A flaw of F1@all-kd-final-vkd:** the 3,000 candidate rows were in the run twice per
  epoch, as distillation rows and as listwise rows. Fixed on 2026-11-30 (train_f1.py); a run
  after it differs from this one in that too, so F1@all-kd-final-vkd2 alone cannot say what
  more lists add. F1@all-lr-para-all3k-vkd2 is the clean test (4k → 13.3k lists).
- **The big run is ahead of its control before the end:** val nDCG@5 0.6042 at step 2,711,
  against 0.5918 at the end of F1@all-large-para-all3k. Silver follows the resume.
- Next: round 6c (f1-kaggle-run.md "Round 6c"): the cand2 lists.

### Round 6c session C: the VLM lists on the big model, 4k vs 13.3k lists (ran 2026-12-02/03; silver 2026-12-03)

[results/silver/2026-12-03.md](../results/silver/2026-12-03.md); paired ΔnDCG@5 on judge +
g1–g6, title / parent view (`silver_paired.py`); nDCG@5 on plain silver with the parent;
held-out = validation nDCG@5 at the best step. The first interactive session (commits
queued for days): the resumed big run and both small arms finished, but the big run with
all lists, F1@all-large-para-all3k-vkd2, paused at step 3,144 of 3,500 and its resume state
was lost with the VM (it reruns in sessions D1/D2, [kaggle-next-session.md](kaggle-next-session.md)).

| comparison | title | parent | nDCG@5 (A, B) | held-out (A, B) |
|---|---:|---:|---:|---:|
| F1@all-large-para-all3k-vkd vs F1@all-large-para-all3k | **+0.026** | **+0.024** | 0.556, 0.536 | 0.607, 0.592 |
| F1@all-lr-para-all3k-vkd2 vs -vkd (13.3k vs 4k lists) | +0.019 | +0.010 | 0.515, 0.504 | 0.571, 0.559 |
| F1@all-lr-para-all3k-vkd2 vs F1@all-lr-para-all3k | +0.038 | +0.031 | 0.515, 0.486 | 0.571, 0.544 |
| F1@all-kd-final-vkd2 vs F1@all-kd-final-vkd | +0.017 | +0.009 | 0.522, 0.515 | 0.582, 0.573 |
| F1@all-kd-final-vkd2 vs F1@all-kd-final | +0.034 | +0.029 | 0.522, 0.497 | 0.582, 0.561 |

All intervals exclude zero; hit@1 wins / losses are 293 / 204 for the big model and
195 / 172 (p = 0.25) for kd-final-vkd2 over -vkd with the parent, p ≤ 0.003 elsewhere.

- **The VLM's order lifts the big model as much as the small one:** +0.024 with the parent
  (Personal +0.019; hit@1 0.693 against 0.673). F1@all-large-para-all3k-vkd is the big
  model's candidate. The term was learned from a VLM that sees the glyphs and reranks the
  big model's own top 20, so it is a teacher the dual encoder cannot copy by itself; it
  keeps paying at 335M parameters, unlike the e5-large text teacher (round 6a: nothing for
  the student).
- **More lists still pay** (the clean test, -lr-para, has no distillation rows): 4k → 13.3k
  lists give +0.019 with the title, +0.010 with the parent. The listwise term over the whole
  set of VLM lists now gives e5-small +0.031–0.038, more than graded rewrites (+0.019) or
  distillation (+0.013) did.
- **Realistic with the parent loses** in both vkd2 small arms (−0.023 and −0.025 against
  -vkd; Personal +0.006/+0.007), while their title view gains there (+0.013 to +0.033).
  Looked at below.
- **The small model's candidate is F1@all-kd-final-vkd2** (0.522 / 0.646 with the parent);
  the big model leads it by 0.034.
- **The lost run was ahead:** F1@all-large-para-all3k-vkd2 reached held-out 0.6245 at step
  3,144, still rising (-vkd: 0.607 at its end). Next: its rerun and the Flash A/B
  (sessions D1/D2).

#### The parent heading on Realistic (2026-12-03)

`scripts/parent_effect.py` (judge + g1–g6; tasks with a parent; Personal 1,452, Realistic 315):

| method | Δ parent − title, Personal | Realistic | Realistic hit@1 | collapse, Realistic (title → parent) | top-1s differ: title / parent better (Realistic) |
|---|---:|---:|---:|---:|---:|
| F1@all-lr-para-all3k | +0.045 | +0.031 | −0.019 | 0.30 → 0.40 | 60 / 64 |
| F1@all-lr-para-all3k-vkd2 | +0.042 | −0.029 | −0.038 | 0.31 → 0.45 | 73 / 55 |
| F1@all-kd-final-vkd2 | +0.035 | −0.022 | −0.054 | 0.31 → 0.41 | 71 / 44 |
| F1@all-large-para-all3k | +0.031 | +0.039 | +0.003 | 0.31 → 0.38 | 55 / 55 |
| F1@all-large-para-all3k-vkd | +0.033 | +0.004 | −0.016 | 0.33 → 0.36 | 44 / 35 |

*Collapse* = the share of tasks, in parent groups of ≥ 3 dev tasks, whose top-1 is their
group's most common top-1. On Personal it moves 0.28–0.30 → 0.33 in every run.

- **The parent does not always hurt Realistic** (the old claim): with the recipes before the
  VLM lists it adds +0.031 (e5-small) and +0.039 (e5-large) nDCG@5. The VLM lists remove
  that gain on Realistic only: they lift the title view there (e5-small 0.499 → 0.550,
  e5-large 0.575 → 0.624), the parent view stays flat. The lists' rows have no parent
  (candidates and MS-LaTTE text), so what they teach reaches the title view first.
- **The mechanism: the heading pulls its tasks onto an icon of the heading itself.** Even
  where nDCG@5 gains, hit@1 with the parent is lower on Realistic, and up to 45% of a
  group's tasks share one top-1 (title view 31%). The failures are container headings,
  which carry no topic: "Random Ideas" → shuffle_on and casino for a keyboard sampler or an
  OCR pipeline, "Long-Term Goals" → mountain_flag / flag_circle for a travel fund,
  "Mental Health" → cognition for "Spend more time outdoors", "Time Management" →
  clock_arrow_down for "Batch shallow tasks". Topic headings mostly help ("Admin" → the
  insurance shield, "Foundation Models" → memory_alt for KV-cache work). Personal's
  headings are mostly topics, the judge sees the full heading path, and the training pool's
  parents were invented by an LLM as topics (or are MS-LaTTE list names): the model has
  never seen a heading it should ignore.
- **What follows:** a heading has to be read as a hint whose weight depends on what it
  says. Round 6c's sessions D1 test a label-free fix: `--bucket-p 0.2` puts a content-free
  container heading (train_f1.py `BUCKETS`: inbox, someday, misc, this week, … in EN, ES and
  RU; any equal to an eval parent removed) before 20% of the title-form rows, labels and
  teacher targets unchanged (F1@all-lr-para-all3k-vkd2-bk, F1@all-kd-final-vkd2-bk against
  -vkd2). Success: Realistic's parent view back above its title view, collapse down, Personal
  unchanged. Other options if it fails: a misleading-parent augmentation (another task's
  heading), or fusing the two views' scores at query time (two encodes per task: the big
  model's ~100 ms would double).


### Round 6c sessions D1/D2: the big model with all lists, Flash vs Argon lists, container headings (ran 2026-12-03/04; silver 2026-12-04)

[results/silver/2026-12-04.md](../results/silver/2026-12-04.md); paired ΔnDCG@5 on judge +
g1–g6 with the bootstrap 95% interval (`silver_paired.py`), title / parent view; nDCG@5 and
hit@1 on plain silver with the parent; held-out = validation nDCG@5 at the best step. D1 ran
the Flash A/B and the `-bk` arms and paused the big run at 660 min; D2 restored it from the
bucket and finished it (107 min, step 3,500).

**The big model with all 13.3k lists:**

| comparison | title | parent | Personal (t / p) | Realistic (t / p) | hit@1 wins / losses (parent) |
|---|---:|---:|---:|---:|---:|
| F1@all-large-para-all3k-vkd2 vs -vkd (13.3k vs 4k lists) | +0.017 [+0.012, +0.022] | +0.017 [+0.012, +0.022] | +0.014 / +0.010 | +0.003 / +0.019 | 196 / 144, p = 0.01 |
| F1@all-large-para-all3k-vkd2 vs F1@all-large-para-all3k | +0.043 [+0.038, +0.050] | +0.040 [+0.035, +0.046] | +0.032 / +0.030 | +0.052 / +0.031 | 314 / 173, p < 0.001 |
| F1@all-large-para-all3k-vkd2 vs F1@all-kd-final-vkd2 (big vs small) | +0.060 [+0.052, +0.068] | +0.061 [+0.054, +0.068] | +0.066 / +0.059 | +0.079 / +0.120 | 460 / 218, p < 0.001 |

nDCG@5 / hit@1 with the parent: 0.569 / 0.705 (-vkd 0.556 / 0.693); held-out 0.6243 (-vkd
0.607), the same as the lost run reached at step 3,144.

- **More lists pay on e5-large as on e5-small:** +0.017 in both views (e5-small's clean test:
  +0.019 / +0.010), with Personal +0.010 with the parent. The VLM's listwise term over all
  lists now gives e5-large +0.040 over its recipe without it. **F1@all-large-para-all3k-vkd2
  is the big model's candidate** (export only when asked).
- **On e5-large, more lists did not hurt Realistic with the parent** (+0.019 against -vkd; the small
  arms lost −0.023 and −0.025): `parent_effect.py` gives Realistic parent − title +0.019 nDCG@5,
  +0.010 hit@1 (-vkd +0.004 / −0.016), collapse 0.33 → 0.37.

**Flash against Argon lists at the 1k size** (1,000 judged EN tasks + the listwise term on
1,424 MS-LaTTE lists from one or the other model; control F1@1k-vj without lists):

| comparison | title | parent | Personal (t / p) | hit@1 wins / losses (parent) |
|---|---:|---:|---:|---:|
| F1@1k-kd-flash vs -kd-argon (seed 0) | +0.004 [+0.000, +0.007] | +0.004 [+0.001, +0.008] | +0.003 / +0.007 | 149 / 110, p = 0.02 |
| F1@1k-kd-flash-s1 vs -kd-argon-s1 (seed 1) | +0.001 [−0.002, +0.005] | −0.000 [−0.004, +0.003] | +0.001 / +0.004 | 137 / 138, p = 1.00 |
| seed 1 vs seed 0, Argon (the noise) | +0.004 [+0.001, +0.007] | +0.007 [+0.005, +0.010] | +0.002 / +0.008 | 138 / 91 |
| seed 1 vs seed 0, Flash (the noise) | +0.001 [−0.002, +0.004] | +0.003 [+0.000, +0.005] | +0.001 / +0.005 | 103 / 96 |
| F1@1k-kd-argon vs F1@1k-vj | +0.007 [+0.003, +0.011] | +0.010 [+0.005, +0.014] | −0.002 / −0.004 | 177 / 173 |
| F1@1k-kd-flash vs F1@1k-vj | +0.011 [+0.007, +0.015] | +0.014 [+0.010, +0.018] | +0.000 / +0.002 | 202 / 159, p = 0.03 |

nDCG@5 with the parent: Argon 0.341 / 0.347 (seeds 0 / 1), Flash 0.344 / 0.347, F1@1k-vj
0.331; held-out 0.322 / 0.322 against 0.324 / 0.323 (vj 0.310).

- **Flash's lists train as well as Argon's:** the difference (+0.004 at seed 0, 0.000 at
  seed 1) is no larger than the change of seed within one source (up to +0.007). Flash on
  Flex costs $0.0022 per task, against $0.0063 for Argon before its price doubled, and its
  reranking reached 80% of Argon's gain over the first stage (argon-experiments.md
  "Batch 3"). So any further VLM lists can come from Flash; its grades are more generous,
  but only the order is used.
- At this size the 1,424 lists add +0.007 to +0.014 over no lists, almost all outside
  Personal (Personal −0.004 to +0.002): MS-LaTTE lists teach MS-LaTTE-like text first.

**Container headings (`-bk`, `--bucket-p 0.2`):**

| comparison | title | parent | Personal (t / p) | Realistic (t / p) | hit@1 wins / losses (parent) |
|---|---:|---:|---:|---:|---:|
| F1@all-lr-para-all3k-vkd2-bk vs -vkd2 | +0.004 [−0.000, +0.009] | +0.004 [−0.000, +0.008] | +0.007 / +0.004 | +0.002 / +0.017 | 165 / 185, p = 0.31 |
| F1@all-kd-final-vkd2-bk vs -vkd2 | −0.003 [−0.006, +0.000] | −0.000 [−0.003, +0.003] | −0.004 / −0.001 | −0.001 / +0.006 | 123 / 124, p = 1.00 |

`parent_effect.py` (rows to add to the table above):

| method | Δ parent − title, Personal | Realistic | Realistic hit@1 | collapse, Realistic (title → parent) | top-1s differ: title / parent better (Realistic) |
|---|---:|---:|---:|---:|---:|
| F1@all-lr-para-all3k-vkd2-bk | +0.040 | −0.015 | −0.073 | 0.32 → 0.42 | 73 / 50 |
| F1@all-kd-final-vkd2-bk | +0.039 | −0.015 | −0.044 | 0.33 → 0.38 | 66 / 46 |

- **The content-free headings do not fix Realistic.** Its parent view is still below its
  title view (−0.015 in both arms, from −0.029 and −0.022), the collapse falls by only
  0.03, and hit@1 with the parent gets worse in the -lr arm. Overall nothing changes (both
  intervals hold zero), and nothing is lost elsewhere. The small candidate stays
  F1@all-kd-final-vkd2 (identical with the parent, 0.522 / 0.646).
- **Why:** the failing headings are not the empty ones the buckets imitate (inbox, someday),
  but topics in their wording that say nothing of the task: "Long-Term Goals" still sends
  "Save for extended travel period" to mountain_flag, and "Expense Tracking" sends "Create
  simple monthly review template" to addchart. A bucket teaches the model to ignore a word
  that never names an icon; these headings do name one.
- **Next for the heading** (label-free, small model first): a misleading-parent augmentation,
  in which another task's heading, a real topic, goes before a share of the title-form rows
  with the labels unchanged. That teaches "a heading may be off-topic", not "this word is
  empty". The e5-large model needs it least (+0.019 on Realistic already).

#### Query-time fusion of the two views (2026-12-05)

`silver_eval.py --parent-fuse mean,p0.3,p0.7,max` scores each task with the title view and
with the parent view of the same checkpoint and combines the two score vectors over all
icons before ranking: mean, a weighted mean (p*w* = weight *w* on the parent view) or the
elementwise max; tasks without a parent keep the title view. Stored as
`<method>.v2+pfuse-<spec>` ([results/silver/2026-12-05.md](../results/silver/2026-12-05.md));
`silver_paired.py --b-view parent` compares a fused view with the parent view of the same
checkpoint. Judge + g1–g6, all dev tasks; Personal and Realistic with their own bootstrap
95% intervals. The four settings were chosen on dev and are reported on dev, so the best
of them is slightly optimistic; p0.7 and max agree.

**Fused − parent view** (the view that ships now):

| method | view | all | Personal | Realistic | hit@1 wins / losses |
|---|---|---:|---:|---:|---:|
| F1@all-kd-final-vkd2 | mean | +0.001 [−0.003, +0.004] | −0.009 [−0.015, −0.004] | +0.059 [+0.038, +0.080] | 99 / 91 |
| | p0.3 | −0.004 [−0.009, +0.000] | −0.018 [−0.025, −0.011] | +0.052 [+0.028, +0.077] | 126 / 129 |
| | **p0.7** | **+0.004 [+0.001, +0.006]** | −0.002 [−0.006, +0.002] | **+0.052 [+0.036, +0.069]** | 64 / 52 |
| | max | +0.003 [+0.001, +0.006] | −0.001 [−0.004, +0.003] | +0.042 [+0.026, +0.059] | 42 / 26 |
| F1@all-large-para-all3k-vkd2 | mean | −0.001 [−0.004, +0.002] | −0.006 [−0.011, −0.001] | +0.020 [+0.004, +0.037] | 65 / 68 |
| | p0.3 | −0.005 [−0.009, −0.002] | −0.012 [−0.018, −0.006] | +0.013 [−0.007, +0.033] | 80 / 96 |
| | **p0.7** | +0.001 [−0.002, +0.003] | −0.002 [−0.005, +0.002] | **+0.017 [+0.005, +0.029]** | 46 / 39 |
| | max | +0.001 [−0.001, +0.003] | −0.001 [−0.004, +0.002] | +0.018 [+0.006, +0.029] | 24 / 23 |

nDCG@5 / hit@1 on plain silver: kd-final-vkd2 0.522 / 0.646 (parent) → 0.526 / 0.649 (p0.7),
0.527 / 0.649 (max); the big model 0.569 / 0.705 → 0.570 / 0.707 (p0.7), 0.571 / 0.705 (max).

`parent_effect.py --view` (tasks with a parent; fused − title):

| method | view | Personal | Realistic | Realistic hit@1 | collapse, Realistic (title → view) |
|---|---|---:|---:|---:|---:|
| F1@all-kd-final-vkd2 | parent | +0.035 | −0.022 | −0.054 | 0.31 → 0.41 |
| | p0.7 | +0.033 | +0.031 | +0.019 | 0.31 → 0.37 |
| | max | +0.035 | +0.020 | +0.003 | 0.31 → 0.35 |
| | mean | +0.026 | +0.037 | +0.032 | 0.31 → 0.34 |
| F1@all-large-para-all3k-vkd2 | parent | +0.029 | +0.019 | +0.010 | 0.33 → 0.37 |
| | p0.7 | +0.027 | +0.036 | +0.019 | 0.33 → 0.37 |
| | max | +0.028 | +0.036 | +0.041 | 0.33 → 0.36 |

**Latency** (torch CPU, 4 threads, 100 Realistic tasks with a parent, the Mac at load ~3):

| model | title only | two encodes in turn | one batch of two |
|---|---:|---:|---:|
| e5-small (kd-final-vkd2) | p50 9.8 / p95 11.8 ms | 18.5 / 23.5 (×1.9) | 10.3 / 12.8 (×1.05) |
| e5-large (large-para-all3k-vkd2) | p50 104.5 / p95 160.0 ms | 207.4 / 289.4 (×2.0) | 107.7 / 161.6 (×1.03) |

- **Fusion fixes Realistic without retraining.** For the small model, weight 0.7 on the
  parent view turns Realistic's −0.022 (parent − title) into +0.031, +0.052 over the parent
  view, while Personal stays where the parent view had it (−0.002, interval holds 0). The
  big model gains +0.017 on Realistic the same way. The plain mean helps Realistic most but
  costs Personal −0.006 to −0.009, whose headings are mostly topics; max and p0.7 keep
  Personal and still take most of Realistic's gain.
- **Why it works:** the title view stays in the score, so a heading can reorder the title's
  candidates but rarely brings in an icon of its own: the collapse falls from 0.41 to
  0.35–0.37.
- **The cost is a second text in the same batch, not a second pass:** +3–5% wall time
  (two encodes in turn would double it). On the big model that is ~110 ms per task with a
  parent, inside the 200 ms budget; tasks without a parent need one encode. Using it in the
  agenda needs the exported bundle to take the title and the parent separately (an export
  change, only when asked).
- **`--swap-p` (session E)** was built for the comparison (train_f1.py, presets
  F1@all-lr-para-all3k-vkd2-sw and F1@all-kd-final-vkd2-sw, p = 0.2; `swap_parents.json`
  in the data, 12,042 / 2,935 / 2,945 EN / ES / RU headings after dropping 253 equal to an
  eval heading). 98% of random heading draws are already misleading (the heading's top icon
  is no good icon of the row), so the `--swap-mode misleading` variant got no arm. Results
  in the next section.

#### Round 6c session E: swapped headings (`-sw`, 2026-12-06)

Session E (account 2, 2026-12-05/06, ~4 h) trained both small recipes with `--swap-p 0.2`:
another training row's real heading before 20% of the title-form rows, labels and teacher
targets unchanged. Silver [2026-12-06](../results/silver/2026-12-06.md); judge + g1–g6, all
dev tasks, Personal and Realistic with their own bootstrap 95% intervals.

**`-sw` against `-vkd2`, per view:**

| comparison | title | parent | pfuse-p0.7 | pfuse-max |
|---|---:|---:|---:|---:|
| kd-final-vkd2-sw vs -vkd2, all | −0.004 [−0.007, −0.001] | −0.003 [−0.007, +0.001] | −0.008 [−0.011, −0.004] | −0.006 [−0.010, −0.003] |
| Personal | −0.008 | −0.013 [−0.019, −0.008] | −0.015 | −0.013 |
| Realistic | +0.009 | **+0.047 [+0.024, +0.068]** | −0.002 | +0.009 |
| lr-para-all3k-vkd2-sw vs -vkd2, all | −0.003 [−0.007, +0.002] | +0.006 [+0.001, +0.011] | −0.001 [−0.006, +0.004] | +0.001 [−0.003, +0.006] |
| Personal | −0.005 | −0.004 [−0.011, +0.004] | −0.007 | −0.006 |
| Realistic | −0.007 | **+0.070 [+0.043, +0.096]** | +0.023 | +0.038 |

Fused − parent view of the `-sw` arms (silver_paired.py `--b-view parent`): kd-final p0.7
−0.002 [−0.004, +0.000], max −0.000; lr p0.7 −0.003, max −0.002; Realistic +0.001 to +0.004,
all within noise.

`parent_effect.py` (tasks with a parent; view − title):

| method | view | Personal | Realistic | Realistic hit@1 | collapse, Realistic (title → view) |
|---|---|---:|---:|---:|---:|
| F1@all-kd-final-vkd2 | parent | +0.035 | −0.022 | −0.054 | 0.31 → 0.41 |
| F1@all-kd-final-vkd2-sw | parent | +0.030 | **+0.017** | +0.016 | 0.31 → 0.35 |
| F1@all-kd-final-vkd2 | p0.7 | +0.033 | +0.031 | +0.019 | 0.31 → 0.37 |
| F1@all-kd-final-vkd2-sw | p0.7 | +0.027 | +0.020 | +0.025 | 0.31 → 0.32 |
| F1@all-lr-para-all3k-vkd2 | parent | +0.042 | −0.029 | −0.038 | 0.31 → 0.45 |
| F1@all-lr-para-all3k-vkd2-sw | parent | +0.044 | **+0.048** | +0.038 | 0.31 → 0.34 |
| F1@all-lr-para-all3k-vkd2 | p0.7 | +0.040 | +0.018 | +0.019 | 0.31 → 0.38 |
| F1@all-lr-para-all3k-vkd2-sw | p0.7 | +0.038 | +0.048 | +0.032 | 0.31 → 0.32 |

nDCG@5 / hit@1 on plain silver: kd-final-vkd2-sw 0.520 / 0.649 (parent), 0.521 / 0.648 (max);
lr-para-all3k-vkd2-sw 0.519 / 0.647 (parent), 0.518 / 0.647 (max).

- **Swapped headings fix Realistic by training, as fusion does at query time.** The parent
  view of both arms now beats their title view on Realistic (+0.017 and +0.048, from −0.022
  and −0.029), and the collapse falls to 0.34–0.35, as low as fusion takes it. Unlike the
  content-free buckets (`-bk`), a real but foreign topic teaches what was wrong: a heading
  that names an icon may still be off-topic.
- **It costs Personal, whose headings mostly do describe their tasks.** The model learns to
  trust every heading less: kd-final loses −0.013 on Personal in the parent view, and the
  title view drifts down too (−0.008). Overall the kd-final arm is −0.003 with the parent,
  the lr arm +0.006.
- **Training and fusion do not stack.** Fusion adds nothing to a `-sw` model (within noise
  in both arms), and the fused `-sw` kd-final is −0.006 to −0.008 below the fused `-vkd2`,
  all of it on Personal. The two fixes are the same fix: both stop a heading from bringing
  in an icon of its own. Fusion does it without paying on Personal, since the unchanged
  model still reads informative headings fully.
- **Candidates unchanged:** small F1@all-kd-final-vkd2 with p0.7 fusion (0.526 / 0.649),
  big F1@all-large-para-all3k-vkd2 with fusion (0.570–0.571). `-sw` would matter only where
  fusion is not available (one text per query). This closes the parent-heading thread.
