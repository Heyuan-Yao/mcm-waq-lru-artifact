#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
EXPERIMENT_DIR=$(cd -- "$SCRIPT_DIR/../../../.." && pwd)
RUNTIME_ROOT=${RUNTIME_ROOT:-$EXPERIMENT_DIR/runtime}
for pid_file in server.pids proxy.pid mooncake-master.pid; do
  [[ -f "$RUNTIME_ROOT/$pid_file" ]] || continue
  while read -r pid; do kill -TERM "$pid" 2>/dev/null || true; done < "$RUNTIME_ROOT/$pid_file"
done
rm -f "$RUNTIME_ROOT/server.pids" "$RUNTIME_ROOT/proxy.pid" "$RUNTIME_ROOT/mooncake-master.pid"
