#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
TARGET_MEAN_S=${1:?usage: $0 TARGET_MEAN_SECONDS}
bash "$SCRIPT_DIR/run_formal_arrival_one.sh" 2.0 "$TARGET_MEAN_S"
