#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
for mean_s in 90 105 120 135 150 165 180 195 210 225 240; do
  bash "$SCRIPT_DIR/run_experiment_1_mean150.sh" "$mean_s"
done
