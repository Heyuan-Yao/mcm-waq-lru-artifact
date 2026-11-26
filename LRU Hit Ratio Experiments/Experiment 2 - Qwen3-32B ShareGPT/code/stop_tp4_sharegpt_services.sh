#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
EXPERIMENT_DIR=$(cd -- "$SCRIPT_DIR/.." && pwd)
ROOT=${EXPERIMENT_ROOT:-$EXPERIMENT_DIR/runtime}
PID_FILE="$ROOT/run/server.pids"

[[ -f "$PID_FILE" ]] || exit 0

while read -r pid; do
  [[ "$pid" =~ ^[0-9]+$ && "$pid" -gt 1 ]] || continue
  kill -TERM -- "-$pid" 2>/dev/null || true
done < "$PID_FILE"

sleep "${STOP_GRACE_SECONDS:-8}"

while read -r pid; do
  [[ "$pid" =~ ^[0-9]+$ && "$pid" -gt 1 ]] || continue
  kill -KILL -- "-$pid" 2>/dev/null || true
done < "$PID_FILE"

truncate -s 0 "$PID_FILE"
