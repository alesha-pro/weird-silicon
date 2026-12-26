#!/usr/bin/env bash
# Stage 3 short GPU probe (Mike team chat 215: «да» на короткий замер на карте; Anti 212, Zcode 213 for it).
# Part 1: 50 float steps of graph v0 and of v1 at the settings' batch, for the time per step and the peak VRAM.
# The trainer refuses a held card and caps its memory (settings.json train.gpu_frac). Places from local.json.
# Logs pass through conf.py scrub (this machine's places become placeholders) before they are written.
# Run from the experiment folder with PY = the project's Python.
set -euo pipefail
: "${PY:?set PY}"
K="$("$PY" scripts/conf.py get build_dir)/kws"
mkdir -p results/kws/logs
for graph in v0 v1; do
  "$PY" scripts/kws_train.py --feats "$K/feats" --out "$K/probe_steps_attempt2" --graph "$graph" --seed 0 \
    --steps-float 50 --steps-qat 0 --eval-every 50 2>&1 | "$PY" scripts/conf.py scrub | tee "results/kws/logs/probe_steps_$graph.log"
  cp "$K/probe_steps_attempt2/${graph}_seed0/log.jsonl" "results/kws/probe_steps_${graph}_log.jsonl"
  "$PY" scripts/conf.py scrub-file "results/kws/probe_steps_${graph}_log.jsonl"
done
echo PROBE_STEPS_DONE
