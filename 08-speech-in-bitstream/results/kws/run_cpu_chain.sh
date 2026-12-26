#!/usr/bin/env bash
# Stage 3 CPU chain (Mike team chat 191: «Да» на CPU-цепочку): manifest with hashes, features train and val,
# judge (B) on the CPU. Nothing here reads the test part except hashing its files (section 4); no GPU.
# Logs pass through conf.py scrub (this machine's places become placeholders) before they are written.
# Run from the experiment folder with PY = the project's Python. Places come from local.json (no defaults):
# data_root (the extracted dataset) and build_dir (outside the repository). The run of 2026-12-24 used the
# previous form of this script, recorded in commit dac5ce7.
set -euo pipefail
: "${PY:?set PY}"
export CUDA_VISIBLE_DEVICES=-1
ROOT="$("$PY" scripts/conf.py get data_root)"
K="$("$PY" scripts/conf.py get build_dir)/kws"
mkdir -p "$K/feats" "$K/judge" results/kws/logs
"$PY" scripts/kws_manifest.py --root "$ROOT" --out results/kws/manifest.json --hashes-out "$K/file_hashes.txt" \
  2>&1 | "$PY" scripts/conf.py scrub | tee results/kws/logs/manifest.log
for part in train val; do
  "$PY" scripts/kws_features.py --root "$ROOT" --manifest results/kws/manifest.json --part "$part" \
    --out "$K/feats" --hashes "$K/file_hashes.txt" 2>&1 | "$PY" scripts/conf.py scrub | tee "results/kws/logs/features_$part.log"
done
cp "$K/feats/train_meta.json" "$K/feats/val_meta.json" results/kws/
"$PY" scripts/kws_judge_b.py --feats "$K/feats" --out "$K/judge" --device cpu 2>&1 | "$PY" scripts/conf.py scrub | tee results/kws/logs/judge_b.log
cp "$K/judge/judge_b.json" results/kws/
sha256sum "$K/judge/judge_b_W.npy" "$K/judge/judge_b_b.npy" | sed "s#$K/##" > results/kws/judge_b_weights.sha256
echo CPU_CHAIN_DONE
