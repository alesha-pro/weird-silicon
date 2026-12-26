#!/usr/bin/env bash
# Stage 3, the last step as one command (Zcode team chat 286): the validation rehearsal, or the one reading of the test.
# Usage, from the experiment folder, PY = the project's Python:
#   PY=<python> bash results/kws/run_eval.sh val GRAPH SEED SEED SEED              the rehearsal, not a result
#   PY=<python> bash results/kws/run_eval.sh test --open-test GRAPH SEED SEED SEED  the test, read once
# val:  kws_eval.py --part val on the CPU; result in results/kws/rehearsal/val_GRAPH_seedsSSS_COMMIT.{json,out}, the
#       commit in the name, so a rehearsal of new code is a new record; refused when either file exists.
# test: the features of the test part and of the full testing list (kws_features.py), every one of their clips
#       through FFmpeg's software decoder bit-exact against the simulator for each seed (section 6; the seeds run
#       side by side, each with its share of the CPU threads), then kws_eval.py on the CPU (sections 7 and 8).
#       Results in results/kws/test/, claimed with one mkdir (atomic: of two runs started together only one goes
#       on), so the test cannot be read twice by this script. A failed step says which of three states it left:
#       result.json (the reading; never again), result.json.started without it (the statistics may have been
#       computed: the team decides, no retry), or neither (nothing computed: move the folder aside, say so).
#       The NVDEC and Chrome samples of section 6 are separate steps.
# Both: the three seeds must differ, checked before anything is made (Zcode team chat 293); then kws_eval.py
# --preflight checks every input that needs no data (checkpoints, their committed sha256, (B) and its convergence,
# the manifest; for the test a folder identical to its commit) before anything is read or claimed.
# Everything runs on the CPU (cpu_threads from local.json), so a model held on the card by DPC does not matter.
# pipefail: a failing step fails its pipeline, and the `|| ...` after it says which step.
# Console output passes through conf.py scrub; result files are scrubbed in place before they are committed.
set -euo pipefail
: "${PY:?set PY}"
export CUDA_VISIBLE_DEVICES=-1
usage() { sed -n '3,5p' "$0" >&2; exit 2; }
[ "$#" -ge 1 ] || usage
mode="$1"; shift
if [ "$mode" = test ]; then
  [ "${1:-}" = --open-test ] || { echo "refused: the test is read once; pass --open-test after 'test'" >&2; exit 2; }
  shift
elif [ "$mode" != val ]; then
  usage
fi
[ "$#" -eq 4 ] || usage
graph="$1"; shift
[ "$(printf '%s\n' "$@" | sort -u | wc -l)" -eq 3 ] \
  || { echo "refused: the three seeds must differ (got $*); nothing was made" >&2; exit 2; }
K="$("$PY" scripts/conf.py get build_dir)/kws"
THREADS="$("$PY" scripts/conf.py get cpu_threads)"
runs=()
for s in "$@"; do runs+=("$K/train/${graph}_seed${s}/best.pt"); done
for r in "${runs[@]}"; do [ -f "$r" ] || { echo "missing: $r" >&2; exit 2; }; done
tag="${graph}_seeds$(printf '%s' "$@")"
mkdir -p results/kws/logs
t0=$(date +%s)
# kws_eval.py --preflight with the caller's --part, --out (and --open-test): reads no data, writes nothing
preflight() {
  "$PY" scripts/kws_eval.py --preflight "$@" --feats "$K/feats" --runs "${runs[@]}" --judge "$K/judge" \
    --graph "$graph" --seeds "${seeds[@]}" 2>&1 | "$PY" scripts/conf.py scrub
}
seeds=("$@")

if [ "$mode" = val ]; then
  rev="$(git rev-parse --short=7 HEAD)" \
    || { echo "refused: not a git checkout; the rehearsal record names its commit" >&2; exit 2; }
  base="results/kws/rehearsal/val_${tag}_${rev}"
  out="$base.json"
  for f in "$base.json" "$base.out" "$base.json.started"; do   # before the pipe: tee would empty an existing log
    [ ! -e "$f" ] || { echo "refused: $f exists; a rehearsal of this commit is recorded, nothing was changed" >&2; exit 2; }
  done
  preflight --part val --out "$out" || { echo "refused: the preflight failed; nothing was read" >&2; exit 2; }
  mkdir -p results/kws/rehearsal
  "$PY" scripts/kws_eval.py --part val --device cpu --threads "$THREADS" --feats "$K/feats" --runs "${runs[@]}" \
    --judge "$K/judge" --out "$out" 2>&1 | "$PY" scripts/conf.py scrub | tee "$base.out" \
    || { echo "FAILED: kws_eval.py"; exit 1; }
  "$PY" scripts/conf.py scrub-file "$out"
  echo "REHEARSAL_DONE in $(( $(date +%s) - t0 )) s" | tee -a "$base.out"
  exit 0
fi

T=results/kws/test
taken() { echo "refused: $T exists (a reading, or a failed attempt: see its files and the team chat);" \
  "this script does not run the test twice" >&2; exit 2; }
[ ! -e "$T" ] || taken
# a failed step: say which state it left and what may follow (Zcode team chat 293, the outside review of f06a7a9)
failed() {
  if [ -e "$T/result.json" ]; then
    echo "FAILED: $1. The statistics WERE computed ($T/result.json exists): this is the reading; do not run again."
  elif [ -e "$T/result.json.started" ]; then
    echo "FAILED: $1. The statistics were STARTED ($T/result.json.started exists) and no result was written: they" \
      "may have been computed. Do not run again; the team decides what this attempt is (say so in the team chat)."
  else
    echo "FAILED: $1. No statistics were computed (no $T/result.json.started). To try again: move $T aside by" \
      "hand and say so in the team chat."
  fi
  exit 1
}
ROOT="$("$PY" scripts/conf.py get data_root)"   # before the folder is made: a missing entry leaves nothing behind
pre="$(preflight --part test --open-test --out "$T/result.json")" \
  || { printf '%s\n' "$pre" >&2; echo "refused: the preflight failed; nothing of the test was read or made" >&2; exit 2; }
printf '%s\n' "$pre"
mkdir "$T" 2>/dev/null || taken     # the claim: one mkdir, no -p; of two runs started together only one gets here
printf '%s\n' "$pre" > "$T/preflight.out"
for part in test test_full; do
  "$PY" scripts/kws_features.py --root "$ROOT" --manifest results/kws/manifest.json --part "$part" --out "$K/feats" \
    --open-test 2>&1 | "$PY" scripts/conf.py scrub | tee "$T/features_$part.out" \
    || failed "features $part"
  cp "$K/feats/${part}_meta.json" "$T/" || failed "copying the features' meta file of $part"
done

# section 6: the seeds side by side, each with an equal share of the threads; one decoder thread each (sw)
per=$(( THREADS / $# )); [ "$per" -ge 1 ] || per=1
pids=()
for i in "${!runs[@]}"; do
  s="${@:i+1:1}"
  ( for part in test test_full; do
      OMP_NUM_THREADS="$per" "$PY" scripts/kws_exact.py --ckpt "${runs[$i]}" --feats "$K/feats" --part "$part" \
        --decoder sw --out "$T/exact_seed${s}_${part}.json" --open-test 2>&1 | "$PY" scripts/conf.py scrub \
        > "$T/exact_seed${s}_${part}.out" || exit 1
    done ) &
  pids+=("$!")
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
tail -n 1 "$T"/exact_seed*.out || true
[ "$fail" -eq 0 ] || failed "a clip is not bit-exact or a decoder run broke (see $T/exact_*.out)"
echo "section 6 done in $(( $(date +%s) - t0 )) s"

"$PY" scripts/kws_eval.py --part test --open-test --device cpu --threads "$THREADS" --feats "$K/feats" \
  --runs "${runs[@]}" --judge "$K/judge" --out "$T/result.json" 2>&1 | "$PY" scripts/conf.py scrub | tee "$T/result.out" \
  || failed "kws_eval.py"
"$PY" scripts/conf.py scrub-file "$T/result.json" "$T"/exact_*.json "$T"/*_meta.json || failed "scrubbing the records"
echo "TEST_READ in $(( $(date +%s) - t0 )) s" | tee -a "$T/result.out"
