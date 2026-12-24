# The small model for Rumbo

**Status:** planned 2026-12-24, not started.
**Goal:** better icons on the phone and iPad, with a smaller download.

## What Rumbo runs today

Rumbo already has an on-device model. It is a fallback: it guesses an icon only for tasks that Emacs has not matched yet.

- **Model:** F1@all-kd-final (e5-small), int8, tag `F1-8ca7eafc078b`, with the parent heading in one text.
- **Runtime:** onnxruntime-web (WebAssembly) in a worker that ends after a minute idle.
- **Cost:** about 145 MB to download, 22–23 ms per guess on the iPads and 67 ms on the Android phone.

Three things have improved here since, and Rumbo has none of them:

| Gap | Evidence |
|---|---|
| **int8 costs quality.** | nDCG@5 0.498 in int8 against 0.526 for the same model in fp16 or fp32; top-1 agrees on only 70% ([deployment.md](../docs/deployment.md)). |
| **A newer checkpoint exists.** F1@all-kd-final-vkd2 also learned from the VLM's lists. | 0.522 against 0.497 (plain gold, with the parent). |
| **Two views beat one.** The title and "parent: title" are scored separately and fused by max. | 0.527 against 0.522 pooled; on Realistic the heading's effect goes from −0.022 to +0.020 ([f1-dual-encoder.md](../docs/f1-dual-encoder.md)). |

On the full gold (g1–g6), the newer checkpoint with two views has 0.602 / 0.712 (nDCG@5 / hit@1). The big model's first stage has 0.661 / 0.782.

## The main idea: cut the vocabulary, not the precision

The int8 file is 118 MB, and **96 MB of it is the token embedding table**: 250,002 tokens × 384. The transformer itself is only 21.5M parameters.

Rumbo's tasks are in English, Spanish and Russian. All 75,887 task texts in our training pools and datasets use 20,927 distinct tokens (counted 2026-12-24). If the table shrinks, the transformer can afford full quality.

Estimated sizes, for a table of about 40,000 tokens:

| Variant | Table | Transformer | Total |
|---|---:|---:|---:|
| today: full table, all int8 | 96 MB | 22 MB | 118 MB |
| A: trimmed, all int8 | 15 MB | 22 MB | ~37 MB |
| **B: trimmed, all fp16** | 31 MB | 43 MB | **~74 MB** |
| C: trimmed int8 table with a scale per token, fp16 transformer | 15 MB | 43 MB | ~58 MB |

The download also holds the WebAssembly runtime (about 17 MB) and the tokenizer (9.6 MB today, about 2 MB trimmed). So the whole goes from 145 MB to roughly 95 MB with B, 80 MB with C and 55 MB with A.

B is the default choice, because fp16 is known to lose nothing. C is worth trying because today's table uses one int8 scale for all tokens, which may be where much of the loss comes from. That is a guess until step 1 measures it.

## Steps

### 1. Find where int8 loses quality (Mac, no training)
Export F1@all-kd-final-vkd2 in four forms: fp32, all int8, only the table int8, only the transformer int8. Score each on silver dev. This tells us whether C can work.

### 2. Trim the vocabulary (Mac, no training)
- **Keep:** every token our own texts use, the most frequent tokens of a public EN/ES/RU corpus, all special tokens, and every single-character piece of the Latin and Cyrillic scripts. The last group matters: without it, a rare word becomes "unknown" instead of splitting into smaller pieces.
- **Rewrite** the Unigram model in `tokenizer.json` and take the same rows of the embedding table.
- **Compare** table sizes of 20k, 40k and 60k tokens.
- **Unknown text:** if a title contains unknown tokens (Chinese, for example), show no icon. A wrong icon is worse than none.

### 3. Use the new parts in Rumbo
- `app/icon-matcher.js` learns the two views and the max. That doubles the encoding time, to roughly 45 ms on the iPads and 135 ms on the phone, which is fine for a rare fallback.
- Refit the gate for the new model with two views.
- Update the bundle in `app/icon-model/`, run `node tools/icon-golden.mjs` and `npm test`, and check that fp16 works in onnxruntime-web. If it has no fp16 kernels, cast to fp32 when the model loads; the download stays small but memory grows.

### 4. Optional: a small second stage for free (one short Kaggle run)
For the big model, a small head on its own query vector (GLY@head-tkd) added +0.023 nDCG@5 and trained in 2 minutes. The same head on e5-small's 384-d vector would need no second encoder on the phone, only the head (a few MB) and the glyph vectors (6.6 MB).

It is untested on e5-small. The preset is GLY@head-tkd with the small model as its first stage.

## Checks

| Check | Passes if |
|---|---|
| Trimmed vs full table, fp32, silver dev | nDCG@5 within 0.002 |
| Same tokens before and after trimming, dev texts | ≥ 99% of texts |
| Final model vs today's int8, on the same gold | nDCG@5 at least +0.03 |
| Rumbo's JS vs Python on the golden tasks | agreement no lower than today's 600 of 619 |
| On the author's devices | the download is smaller, and the iPad mini does not run out of memory |

**Stop** if trimming costs more than 0.005 at 60k tokens. Then ship the newer checkpoint and two views at today's size.

## What it costs

The many-languages goal, on the phone only: a trimmed model knows English, Spanish and Russian. The full table stays the default for everything else, and Emacs keeps the big multilingual model.

Uploading to Hugging Face, committing both repos and checking the devices are the author's steps.
