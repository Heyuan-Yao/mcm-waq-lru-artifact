#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
EXPERIMENT_DIR=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
RATE=${1:?usage: $0 SESSION_RATE}
TAG=${RATE//./p}
export SESSION_RATE="$RATE"
export SESSION_TRACE=${SESSION_TRACE:-$EXPERIMENT_DIR/runtime/arrival-traces/session_trace_rate${TAG}_1000w_5000m.jsonl}
[[ -s "$SESSION_TRACE" ]] || { echo "Generate $SESSION_TRACE with prepare_arrival_rate_sweep.py first." >&2; exit 2; }
bash "$SCRIPT_DIR/run_experiment_1_mean150.sh" 135
