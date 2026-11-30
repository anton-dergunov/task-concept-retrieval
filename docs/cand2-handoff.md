# Hand-off: finish cand2 (the last VLM batch)

**Closed 2026-11-30:** all 10,731 tasks are answered (9,307 Argon, 1,424 Flash, 0 failed;
the Flash run logged about $3.20 of its $10 stop), exported to `data/private/vlm/labels/cand2.jsonl`
and repacked into the F1 data, with Flash's lists in their own set `cand2f`. Continue with
f1-kaggle-run.md "Round 6c". `.env` is pinned to digest (its credit is shared with other
projects; ask before any spend). The rest of this file is the record.

Written 2026-11-29 02:25; the 02:23 check still showed 760 of 2,180. Continue in a new session by reading this file. Background: argon-experiments.md "Batch 3" (and its last paragraphs), f1-kaggle-run.md "Session B".

## State

- **cand2** (tcr/vlm.py): 10,731 unjudged tasks, listwise labels of the big model's top 20. **8,551 have an Argon answer** (4,000 earlier lists exist besides; cand2 is separate). Answers: `data/private/vlm/batch/cand2/answers.jsonl`; `model` is recorded per answer.
- **Left: 2,180 tasks, all MS-LaTTE** (Personal-style is complete). MS-LaTTE tasks are basic, and the author accepts Flash 3.8 for them if Argon does not finish them.
- **Round 6 (digest account, project acervo-514323), submitted 2026-11-29 01:36:** 5 jobs, r6-c0…c4. At 02:16 they had 760 of 2,180 done (c0 476/500, c3 201/500, c4 83/180; c1 and c2 at 0) and had not moved for 20 min. Online Argon on digest: 429 on 12 of 12. It may stall like the blog project's rounds did. Vertex ends each job at its 24 h limit (about 01:36 on 30 Nov); finished rows are kept and billed, unfinished ones are not.
- **Check of 2026-11-29 14:35: still 760** (12 h without a change), no output file in the bucket yet, and a six-request online Argon ping on digest returned 429 on all six. The other 1,420 tasks have no answer anywhere. Online Argon for them would cost about $17.44 ($0.0123 per task, measured on the 8,551 answers), which together with the 760 ($4.67) is over the $20 digest lock.
- **Not monitored overnight.** Nothing needs to run on the Mac.
- **Update 2026-11-30:** round 6 was collected (9,307 Argon answers; 1,424 MS-LaTTE tasks left). The blog project then had a problem, so the author pinned `.env` to the **public** profile (`acervo-public`, project `valid-octagon-514423-n9`) with a **$10 hard stop** (lock `data/private/augment/cap-valid-octagon-514423-n9.json`, counting only that project's spend) for the Flash Flex run of step 5. `.env` stays on public until that run is done; after it, ask the author which account to pin (blog is not to be assumed). The first Flex smoke test on blog produced nothing in 6 min and was killed.
- `.env` was pinned to digest from 2026-11-29 until this update.
- Locks: `data/private/augment/cap-*.json` (per project): digest $20, contact $49.40 (spent $49.06), blog's old lock leaves about $44.80 on the whole spend log.

## Why digest is used

Contact finished 7,500 tasks in under 1.5 h and 500 more in under 20 min; blog stalled through three 24 h rounds (575 answers in all); digest is stalling. Blog and digest return 429 for online Argon; contact did not. The reason is not known. Contact's $50 stop is used up: do not submit more there. The author's goal was to get as much as possible from batch Argon; the rest may be done with Flash.

## Morning, in order

1. **Check** (the pin must be digest; `grep ^VERTEX_PROJECT .env` shows acervo-514323):

   ```bash
   .venv/bin/python scripts/vlm_rerank.py status --set cand2 | grep r6-
   ```

2. **Decide.**
   - All or nearly all 5 jobs ended: go to 3.
   - Still moving (compare with 760): give it until the afternoon.
   - Stuck: either wait for the 24 h limit (30 Nov 01:36; nothing is lost and the Argon price no longer matters for what is already submitted), or cancel **only c1 and c2 if they are still at 0 done** (a cancelled job's partial output may be lost; `cancel` is written but not tried):

     ```bash
     .venv/bin/python scripts/vlm_rerank.py cancel --set cand2 --expect-project acervo-514323 --runs r6-c1,r6-c2
     ```

3. **Collect** (waits for open jobs; safe to stop and rerun):

   ```bash
   caffeinate -i .venv/bin/python scripts/vlm_rerank.py run --set cand2 --expect-project acervo-514323 --max-rounds 6 --poll 60
   ```

   `--max-rounds 6` with round 6 already built submits nothing new. If jobs fail or finish with nothing, their answers are collected as far as they exist.

4. **(Done 2026-11-30, but to `public`, not blog: see the update above.) Put `.env` back to blog** (only these four lines; the author's pin, see the memory note): `VERTEX_ACCOUNT` (the blog address), `VERTEX_PROJECT=acervo-514717`, `GOOGLE_APPLICATION_CREDENTIALS=/Users/anton/.gcloud-adc/blog.json`, `CLOUDSDK_ACTIVE_CONFIG_NAME=acervo-blog`. Check with `scripts/gcp_check.py`.

5. **The rest with Gemini 3.8 Flash on Flex** (run 2026-11-30 on the public project with `--expect-project valid-octagon-514423-n9 --workers 8`; `cmd_flex` now builds each context on the main thread first, because the lazy build embeds the eval titles on MPS and crashed with several workers; half price, synchronous; ~$0.0023 per task, so ~$3–5 for 1,400–2,180, about an hour with 8 workers). It refuses while a round is uncollected, records the model per answer, is resumable (rerun the same command), and refuses past the lock:

   ```bash
   caffeinate -i .venv/bin/python scripts/vlm_rerank.py flex --set cand2 --expect-project acervo-514717 2>&1 | tee -a data/private/vlm/cand2-run.log
   ```

   Run in the author's terminal (it may take more than an hour). Measured on 150 dev tasks: Flash low thinking nDCG@5 0.790 vs Argon 0.834 and the first stage 0.619. Flash's lists are untested as training data, so the `model` field keeps the two apart.

6. **Export** (`data/private/vlm/labels/cand2.jsonl`), then the plan of argon-experiments.md "Batch 3" "Use": the F1 data build with cand2, Kaggle session B's scoring (`F1-all-kd-final-vkd` and `F1-all-lr-para-all3k-vkd-w25` have been imported to `results/f1`, not scored) and its resume for the big model.

   ```bash
   .venv/bin/python scripts/vlm_rerank.py export --set cand2
   ```

   First check how the listwise training reads the model's own labels (train_f1.py `vlm_grade_row`: 3 and 2 stay, 1 is masked) and whether Flash's answers should be mixed in by default or behind a switch: the question for an experiment, e.g. Argon-only against Argon+Flash on the same tasks.

## Things not to repeat

- Blog's lock counts the whole spend log. Contact and digest have their own locks that count only their project's spend and submitted jobs.
- Do not read "RUNNING" as progress. Only a growing done count counts: blog's round 1 and 3 were RUNNING for 24 h at 0–570 done.
- Do not resubmit open jobs' tasks: `run` with `--max-rounds` above the round builds a new one over the same tasks. Round 6 is round 6: use 6.
