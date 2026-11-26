#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
EXPERIMENT_DIR=$(cd -- "$SCRIPT_DIR/.." && pwd)
ROOT=${EXPERIMENT_ROOT:-$EXPERIMENT_DIR/runtime}
RESULT_ROOT=${RESULT_ROOT:-$ROOT/results}
SWEEP_ROOT=${SWEEP_ROOT:-$ROOT/sweeps}
MEANS=(90 100 110 120 130 140 150 160 170 180 190 200)
RATES=(0.4 0.6 0.8 1.0 1.2 1.4 1.6)
SWEEP_ID="fixed_ar1_and_fixed_mean160_$(date +%Y%m%d-%H%M%S)"
SWEEP_DIR="$SWEEP_ROOT/$SWEEP_ID"

mkdir -p "$RESULT_ROOT" "$SWEEP_DIR"
date --iso-8601=seconds > "$SWEEP_DIR/STARTED"
printf 'phase\tmean_seconds\tarrival_rate\tstatus\trun_dir\n' > "$SWEEP_DIR/run_directories.tsv"

run_one() {
  local phase=$1
  local mean_s=$2
  local rate=$3
  local label="${phase}_mean${mean_s}_rate${rate//./p}_dtp4"
  local run_dir status

  echo "[$(date --iso-8601=seconds)] START phase=$phase mean=${mean_s}s rate=$rate decode_tp=4" \
    | tee -a "$SWEEP_DIR/progress.log"
  if RESULT_ROOT="$RESULT_ROOT" \
    bash "$SCRIPT_DIR/run_exponential_mean_one.sh" "$mean_s" "$rate" \
      > "$SWEEP_DIR/${label}.launcher.log" 2>&1; then
    run_dir=$(cat "$ROOT/LATEST_RUN")
    printf '%s\t%s\t%s\tCOMPLETED\t%s\n' \
      "$phase" "$mean_s" "$rate" "$run_dir" >> "$SWEEP_DIR/run_directories.tsv"
    return 0
  fi

  status=$?
  run_dir=$(cat "$ROOT/LATEST_RUN" 2>/dev/null || true)
  printf '%s\t%s\t%s\tFAILED(%s)\t%s\n' \
    "$phase" "$mean_s" "$rate" "$status" "$run_dir" >> "$SWEEP_DIR/run_directories.tsv"
  return "$status"
}

matrix_failures=0
for mean_s in "${MEANS[@]}"; do
  if ! run_one fixed_ar1 "$mean_s" 1.0; then
    matrix_failures=$((matrix_failures + 1))
  fi
done

for rate in "${RATES[@]}"; do
  if ! run_one fixed_mean160 160 "$rate"; then
    matrix_failures=$((matrix_failures + 1))
  fi
done

date --iso-8601=seconds > "$SWEEP_DIR/FINISHED"
if (( matrix_failures == 0 )); then
  touch "$SWEEP_DIR/COMPLETED"
else
  printf '%s\n' "$matrix_failures" > "$SWEEP_DIR/MATRIX_FAILURE_COUNT"
  touch "$SWEEP_DIR/PARTIAL_FAILED"
fi
