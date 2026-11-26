#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
EXPERIMENT_DIR=$(cd -- "$SCRIPT_DIR/../.." && pwd)
BENCHMARK="$EXPERIMENT_DIR/code/shared/benchmark/run_multiturn_causal_benchmark.py"
GENERATOR="$EXPERIMENT_DIR/code/shared/benchmark/generate_multiturn_arrival_traces.py"
SUMMARY="$SCRIPT_DIR/summarize_turn_block_hits_by_arrival.py"
WORKLOAD=${WORKLOAD:-$EXPERIMENT_DIR/dataset/reconstructed_workload.jsonl}
MODEL_PATH=${MODEL_PATH:?set MODEL_PATH to the local Qwen3-4B directory}
RUN_ROOT=${RUN_ROOT:-$EXPERIMENT_DIR/runtime/results}
SESSION_RATE=${1:?usage: $0 SESSION_RATE TARGET_MEAN_SECONDS}
TARGET_MEAN_S=${2:?usage: $0 SESSION_RATE TARGET_MEAN_SECONDS}
RATE_TAG=${SESSION_RATE//./p}; MEAN_TAG=${TARGET_MEAN_S//./p}
RUN="$RUN_ROOT/rate${RATE_TAG}_mean${MEAN_TAG}_$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN/traces" "$RUN/backend_logs" "$RUN/prefill-block-traces"
python -B "$GENERATOR" --workload "$WORKLOAD" --output-dir "$RUN/traces" \
  --session-rates "$SESSION_RATE" --think-times "$TARGET_MEAN_S" \
  --think-time-process exponential --seed 20260821 --warmup-sessions 1000
export RUNTIME_ROOT="$RUN/runtime" SERVICE_LOG_DIR="$RUN/backend_logs" \
  REQUEST_BLOCK_TRACE_DIR="$RUN/prefill-block-traces" MODEL_PATH
trap 'bash "$SCRIPT_DIR/stop_services.sh"' EXIT
bash "$SCRIPT_DIR/start_services.sh"
python -B "$BENCHMARK" --workload "$WORKLOAD" \
  --session-trace "$RUN/traces/session_arrivals_rate${RATE_TAG}.jsonl" \
  --turn-plan "$RUN/traces/turn_plan_think${MEAN_TAG}.jsonl" \
  --output "$RUN/requests.jsonl" --base-url http://127.0.0.1:8000 \
  --endpoint /v1/chat/completions --model qwen3-4b --max-tokens 1 \
  --reply-length-mode fixed --history-mode source --tokenizer "$MODEL_PATH" \
  --ignore-eos --temperature 0 --generation-seed 20260821 \
  --limit-warmup-sessions 1000 --limit-measurement-sessions 5000 \
  --continuous-arrival-window --disable-thinking --progress-every 100
python -B "$SUMMARY" --requests "$RUN/requests.jsonl" \
  --trace "$RUN"/prefill-block-traces/*.jsonl --output "$RUN/turn_block_hit_summary.json"
