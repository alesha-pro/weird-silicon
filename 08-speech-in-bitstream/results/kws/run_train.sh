#!/usr/bin/env bash
# Stage 3 full training (PREREG-kws dated notes 2-5): the recipe of settings.json, --deterministic, on the card.
# Usage: PY=<python> bash results/kws/run_train.sh GRAPH SEED [GRAPH SEED ...]
#   step 1 of Mike team chat 223: v0 0 v1 0; then two more seeds of the graph chosen on validation.
# The trainer refuses a held card and, if the card is taken during a run, saves a checkpoint and exits with 3:
# this script then stops and says how to resume (the same command with --resume, which continues bit for bit).
# Logs and results pass through conf.py scrub. Places from local.json. The test part is never read here.
set -euo pipefail
: "${PY:?set PY}"
K="$("$PY" scripts/conf.py get build_dir)/kws"
mkdir -p results/kws/logs results/kws/train
while [ "$#" -ge 2 ]; do
  graph="$1"; seed="$2"; shift 2
  set +e
  "$PY" scripts/kws_train.py --feats "$K/feats" --out "$K/train" --graph "$graph" --seed "$seed" --deterministic \
    2>&1 | "$PY" scripts/conf.py scrub | tee "results/kws/logs/train_${graph}_seed${seed}.log"
  code=${PIPESTATUS[0]}
  set -e
  run="$K/train/${graph}_seed${seed}"
  if [ "$code" -eq 3 ]; then
    echo "STOPPED: the card was taken during ${graph} seed ${seed}; resume with --resume ${graph}_seed${seed}/checkpoint.pt"
    exit 3
  elif [ "$code" -ne 0 ]; then
    echo "FAILED: ${graph} seed ${seed} exited ${code}"
    exit "$code"
  fi
  cp "$run/log.jsonl" "results/kws/train/${graph}_seed${seed}_log.jsonl"
  cp "$run/result.json" "results/kws/train/${graph}_seed${seed}_result.json"
  "$PY" scripts/conf.py scrub-file "results/kws/train/${graph}_seed${seed}_log.jsonl" "results/kws/train/${graph}_seed${seed}_result.json"
  sha256sum "$run/best.pt" | sed "s#$K/##" > "results/kws/train/${graph}_seed${seed}_best.sha256"
done
echo TRAIN_DONE
