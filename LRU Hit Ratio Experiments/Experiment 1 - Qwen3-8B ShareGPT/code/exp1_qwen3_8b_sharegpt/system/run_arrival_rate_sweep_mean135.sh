#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
for rate in 0.5 0.75 1.0 1.25 1.5 1.75 2.0; do
  bash "$SCRIPT_DIR/run_experiment_1_rate135.sh" "$rate"
done
