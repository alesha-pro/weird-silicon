#!/usr/bin/env bash
# Stage 3 speed check (Mike team chat 223, option A; rule in PREREG-kws dated note 4, fixed before this ran).
# Both graphs are measured; the batch changes only if the rule of note 4 holds for v0 AND v1, otherwise batch 64
# stays (written here before the run: note 4 did not name the graph). Logs pass through conf.py scrub.
# Run from the experiment folder with PY = the project's Python. Places from local.json.
set -euo pipefail
: "${PY:?set PY}"
K="$("$PY" scripts/conf.py get build_dir)/kws"
mkdir -p results/kws/logs
for graph in v0 v1; do
  "$PY" scripts/kws_speed.py --feats "$K/feats" --graph "$graph" --out "results/kws/speed_$graph.json" 2>&1 \
    | "$PY" scripts/conf.py scrub | tee "results/kws/logs/speed_$graph.log"
  "$PY" scripts/conf.py scrub-file "results/kws/speed_$graph.json"
done
echo SPEED_DONE
