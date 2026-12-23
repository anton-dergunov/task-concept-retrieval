#!/usr/bin/env bash
# Round 7 on the Mac, after a session is fetched (docs/kaggle-next-session.md): score every
# imported reranker on silver dev, choose its blend weight with the first stage on held-out
# halves (sweep), measure CPU latency, write results/rerank/<date>.md.
# A model that is not imported is skipped with a note. Resumable: rerun it after a stop, and
# finished tasks come from the pair cache (.cache/tcr/rerank/), so models scored before cost
# only their loading. Log: data/private/rerank/score.log
#
#   bash scripts/rerank_round7_score.sh            # everything (session J's new arms: a few minutes)
#   bash scripts/rerank_round7_score.sh cheap      # skip the slow models (bge, Qwen)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"
LOG=data/private/rerank/score.log
mkdir -p data/private/rerank
run() { echo "== $(date +%H:%M) $*" | tee -a "$LOG"; nice -n 15 $PY scripts/rerank_eval.py "$@" 2>&1 | grep -v -i "warn\|Loading weights" | tee -a "$LOG"; }
have() { [[ "$1" == RR0@* || "$1" == GLY0@* ]] || [ -f ".cache/models/${1/@/-}/rr_meta.json" ]; }
score() { if have "$1"; then run score --model "$@"; else echo "== skip $1: not imported" | tee -a "$LOG"; fi; }

memory_pressure | tail -1 | tee -a "$LOG"
for f in F1@all-large-para-all3k-vkd2 F1@all-kd-final-vkd2; do
  [ -f "data/private/rerank/first/$f.jsonl" ] || run first --first "$f"
done
# fast: the set-wise arms (milliseconds), the mMiniLM arms (~11 min each on MPS), full dev
for m in SET@large SET@large-nofs PW@large SET@small SET@small-oof RR@mini RR@mini-vlm RR@mini-soft RR@mini-res RR0@mini; do
  score "$m"
done
# session I: second stages that see the glyph (SigLIP: ~1 min each; picture-token CEs ~11 min), full dev
for m in GLY0@sb GLY@sb GLY@sb-img GLY@sb-vlm GLY@so RR@mini-soft-gly RR@mini-soft-glyshuf; do
  score "$m"
done
# session J: the GLY shuffle controls, a second seed, so400m with its vision tail trained (~1 min each)
for m in GLY@sb-shuf GLY@sb-s1 GLY@so-shuf GLY@so-img; do
  score "$m"
done
# session K: the -img arms' schedules without their tail (8 lists per step), a deeper tail on base
for m in GLY@so-b8 GLY@sb-b8 GLY@sb-img8; do
  score "$m"
done
# session L: cheaper text sides in GLY@so-img's glyph space; late interaction over glyph patches
for m in GLY@sb-tv GLY@sb-tkd GLY@e5s-tkd GLY@head-tkd GLY@sb-li GLY@sb-li1 GLY@sb-li4 GLY@sb-lo GLY@sb-img-li GLY@so-li; do
  score "$m"
done
score RR@mini --cands vlm            # the VLM's own 20 icons: direct comparison
for m in RR@mini SET@large; do score "$m" --subset 1000; done   # the slow models' tasks
if [ "${1:-all}" != "cheap" ]; then
  # slow: a fixed 1,000-task subset (bge ~45 min, Qwen ~1.7 h on MPS); full dev only for a winner
  for m in RR@bge RR@bge-soft RR@qwen RR@qwen-soft; do score "$m" --subset 1000; done
  # deployment cost: CPU, 4 threads, a task's 20 pairs in one batch (once per model)
  for m in SET@large RR@mini RR@bge RR@qwen GLY@sb GLY@so RR@mini-soft-gly GLY@sb-tkd GLY@e5s-tkd GLY@head-tkd GLY@sb-li; do
    if have "$m" && ! grep -qs "\"model\": \"$m\"" results/rerank/latency.jsonl; then run latency --model "$m" --n 10; fi
  done
fi
run sweep          # every cached cross-encoder: blend weight chosen on one half of dev, scored on the other
run sweep3         # each one added to the deployed blend (first stage + RR@mini-soft), both weights held out
run report
