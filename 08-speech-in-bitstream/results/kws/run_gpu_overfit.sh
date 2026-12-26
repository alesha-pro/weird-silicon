#!/usr/bin/env bash
# Stage 3 short GPU probe, part 2 (Mike team chat 215): can graph v0 / v1 learn 120 training clips (10 per class)?
# 400 float steps then 200 QAT steps each, evaluated every 100 steps on the subset (exact integers) and on validation.
# If a graph cannot fit 120 clips, full training is pointless (outside review, team chat 177; Anti 181).
# Logs pass through conf.py scrub (this machine's places become placeholders) before they are written.
# Run from the experiment folder with PY = the project's Python. Places from local.json.
set -euo pipefail
: "${PY:?set PY}"
K="$("$PY" scripts/conf.py get build_dir)/kws"
mkdir -p results/kws/logs
for graph in v0 v1; do
  "$PY" scripts/kws_train.py --feats "$K/feats" --out "$K/probe_overfit" --graph "$graph" --seed 0 --subset 120 \
    --steps-float 400 --steps-qat 200 --eval-every 100 2>&1 | "$PY" scripts/conf.py scrub | tee "results/kws/logs/probe_overfit_$graph.log"
  cp "$K/probe_overfit/${graph}_seed0/log.jsonl" "results/kws/probe_overfit_${graph}_log.jsonl"
  cp "$K/probe_overfit/${graph}_seed0/result.json" "results/kws/probe_overfit_${graph}_result.json"
  "$PY" scripts/conf.py scrub-file "results/kws/probe_overfit_${graph}_log.jsonl" "results/kws/probe_overfit_${graph}_result.json"
done
echo PROBE_OVERFIT_DONE
