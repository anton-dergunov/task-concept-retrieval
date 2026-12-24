# A small vision-language model as the reranker

**Status:** idea, planned 2026-12-24, not started.
**Question:** can a small open model that *looks at* the 20 candidate glyphs, together with the task, order them better than our two separate encoders?

## Why it is worth asking

- **There is room.** A perfect order of our 20 candidates would score 0.917 nDCG@5. We are at 0.694–0.700, and four sessions of glyph towers have levelled off there ([reranker-plan.md](../docs/reranker-plan.md) §15–16).
- **A large model did it.** Gemini 4 Argon, given the task and the 20 glyphs on one numbered sheet, raised the first stage it reranked from 0.612 to 0.808 ([argon-experiments.md](../docs/argon-experiments.md)).
- **It is a different kind of model.** Everything so far scores one icon at a time. This one compares all 20 with each other.
- **The training data is paid for:** 13,307 lists ordered by Argon, plus 1,424 by Flash, in `data/private/vlm/labels/`.

## Why it may fail

- **Argon's 0.808 is flattered.** The judge that wrote our gold is Argon too. Part of its lead is agreement with itself, so a student may learn Argon's taste rather than better icons. Only human labels can tell ([human-labels-and-gate.md](human-labels-and-gate.md)).
- **Bigger text models did not help much.** Qwen3-Reranker 0.6B added only +0.006 over the small cross-encoder in the blend, at 10 s and 4.7 GB per task.
- **The Mac is the limit.** Up to about a minute per task is acceptable. Memory is not elastic: the watchdog pauses a process at 6 GB.
- **Qwen3 overflowed in fp16 on Kaggle's T4s**, and the fp32 fallback was 2.6× slower (§11). The same may happen here.

## Design

- **Input:** the task, then one sheet with the 20 glyphs numbered in shuffled order, then a one-line description per number. Icon names are never shown (hard rule 1). Reuse the sheet and shuffle from `tcr/vlm.py`.
- **Output:** no generated text. One forward pass, then read the scores of the 20 number tokens at the last position. That gives 20 scores at once, much faster than writing out a ranking.
- **Loss:** ListNet against Argon's calibrated grades, as for the other rerankers.
- **Training:** LoRA on a 2–3B model with a permissive licence. Candidates to check first: Qwen3-VL 2B and SmolVLM2 2.2B, or whatever is newer by then.
- **Position bias:** shuffle the order for every training step. When scoring, average two shuffles if one is not stable.
- **Use:** blended with the first stage and the glyph tower, never alone at first.

## Steps, each with a way out

| Step | What | Go on only if |
|---|---|---|
| 0. Feasibility (Mac) | Run the untrained model on 20 public tasks; measure time and memory, in fp16 and 4-bit | under 60 s and under 5 GB per task |
| 1. Zero-shot (Mac) | Score 200 dev tasks, untrained | nothing to pass: this is the baseline |
| 2. Overfit (Kaggle, short) | Train on 200 lists until it repeats them; watch for fp16 overflow | it can memorize them, with finite losses |
| 3. Train (Kaggle, one session) | GPU 0: images and descriptions. GPU 1: the same with shuffled glyphs, the control | the real glyphs beat the control |
| 4. Score (Mac) | The fixed 1,000-task subset, blended on held-out halves | at least +0.010 nDCG@5 over format 3, interval above 0 |
| 5. Human check | Side by side with format 3, on tasks where their top icons differ | people prefer it |

Private text stays off Kaggle: it gets the training lists only, and dev is scored on the Mac.

**If it is good but too slow for the Mac,** it can still teach: let it order the lists for unlabelled tasks, then train the glyph tower on them. Argon's lists alone taught less than the full pool did (GLY@sb-vlm, 0.588 against 0.608), so expect little from this.

## Who builds it

This suits the author's own practice in training networks: a real open question, small enough for one Kaggle session. It should not be the first exercise. Better to start with three whose answers we already know, so a bug shows at once:

1. **The head on frozen vectors** (GLY@head-tkd): two minutes of training, target 0.641 on validation.
2. **The learned blend** (`scripts/learned_blend.py`): a small listwise model, runs on the Mac in seconds.
3. **The distilled text tower** (GLY@sb-tkd): 18 minutes of training, target 0.640 on validation.

Until the author asks to switch, Claude builds as before.
