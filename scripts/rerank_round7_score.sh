#!/usr/bin/env bash
# Round 7 on the Mac, after session F is fetched (docs/kaggle-next-session.md): score every
# reranker on silver dev, measure CPU latency, write results/rerank/<date>.md.
# ~3.5 h, mostly the MPS GPU; one model at a time. Resumable: rerun it after a stop, and
# finished tasks come from the pair cache (.cache/tcr/rerank/). Log: data/private/rerank/score.log
#
#   bash scripts/rerank_round7_score.sh            # everything
#   bash scripts/rerank_round7_score.sh cheap      # only the fast models (~1 h)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"
LOG=data/private/rerank/score.log
mkdir -p data/private/rerank
run() { echo "== $(date +%H:%M) $*" | tee -a "$LOG"; nice -n 15 $PY scripts/rerank_eval.py "$@" 2>&1 | grep -v -i "warn\|Loading weights" | tee -a "$LOG"; }

memory_pressure | tail -1 | tee -a "$LOG"
for f in F1@all-large-para-all3k-vkd2 F1@all-kd-final-vkd2; do
  [ -f "data/private/rerank/first/$f.jsonl" ] || run first --first "$f"
done
# fast: the set-wise arms (milliseconds), the mMiniLM arms (~11 min each on MPS), full dev
for m in SET@large SET@large-nofs PW@large SET@small RR@mini RR@mini-vlm RR@mini-soft RR0@mini; do
  run score --model "$m"
done
run score --model RR@mini --cands vlm            # the VLM's own 20 icons: direct comparison
if [ "${1:-all}" != "cheap" ]; then
  # slow: a fixed 1,000-task subset (bge ~40 min, Qwen ~1.7 h on MPS); full dev only for a winner
  run score --model RR@bge --subset 1000
  run score --model RR@qwen --subset 1000
  for m in RR@mini SET@large; do run score --model "$m" --subset 1000; done   # same tasks, for a direct comparison
  # deployment cost: CPU, 4 threads, a task's 20 pairs in one batch
  for m in SET@large RR@mini RR@bge RR@qwen; do run latency --model "$m" --n 10; done
fi
run report
