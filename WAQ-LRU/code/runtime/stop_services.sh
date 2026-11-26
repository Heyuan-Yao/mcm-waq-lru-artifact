#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${WAQ_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
STATE=$ROOT/state/process-groups
[[ -f "$STATE" ]] || exit 0
while read -r pid; do
  [[ "$pid" =~ ^[0-9]+$ && "$pid" -gt 1 ]] || exit 1
  # Owned sessions only: surviving workers retain the session ID even if leader exited.
  members=$(ps -eo sid=,args= | awk -v sid="$pid" '$1==sid')
  [[ -n "$members" ]] || continue
  if ! [[ "$members" == *Qwen3-32B* || "$members" == *VLLM* || "$members" == *multiprocessing* ]]; then
    echo "Unrecognized process session $pid; refusing to kill"; exit 1
  fi
  kill -TERM -- "-$pid" 2>/dev/null || true
done < "$STATE"
sleep 8
while read -r pid; do
  kill -KILL -- "-$pid" 2>/dev/null || true
done < "$STATE"
# Only our PID ledger; preserve logs, results, and other services.
truncate -s 0 "$STATE"
