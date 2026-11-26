#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
for mean_s in 10 12.5 15 17.5 20; do
  bash "$SCRIPT_DIR/run_formal_arrival_one.sh" 2.0 "$mean_s"
done
for rate in 1.0 1.5 2.0 2.5 3.0; do
  bash "$SCRIPT_DIR/run_formal_arrival_one.sh" "$rate" 12.5
done
