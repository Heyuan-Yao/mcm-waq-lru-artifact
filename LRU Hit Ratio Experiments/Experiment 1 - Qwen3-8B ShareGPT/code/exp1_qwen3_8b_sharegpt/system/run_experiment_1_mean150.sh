#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
EXPERIMENT_DIR=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
RUNTIME_ROOT=${RUNTIME_ROOT:-$EXPERIMENT_DIR/runtime}
RESULT_ROOT=${RESULT_ROOT:-$RUNTIME_ROOT/results}
BENCHMARK="$EXPERIMENT_DIR/code/shared/benchmark/run_multiturn_causal_benchmark.py"
SUMMARY="$SCRIPT_DIR/summarize_turn_block_hits.py"
WORKLOAD=${WORKLOAD:-$EXPERIMENT_DIR/dataset/reconstructed_workload.jsonl}
SESSION_TRACE=${SESSION_TRACE:-$EXPERIMENT_DIR/dataset/session_trace_rate1p5_1000w_5000m.jsonl}
TURN_PLAN=${TURN_PLAN:-$EXPERIMENT_DIR/dataset/turn_structure_1000w_5000m.jsonl}
MODEL_PATH=${MODEL_PATH:?set MODEL_PATH to the local Qwen3-8B directory}
TARGET_MEAN_S=${1:?usage: $0 TARGET_MEAN_SECONDS}
SESSION_RATE=${SESSION_RATE:-1.5}
TAG=${TARGET_MEAN_S//./p}
RUN="$RESULT_ROOT/fixed_arrival_mean${TAG}_$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN/backend_logs" "$RUN/prefill-block-traces"
export RUNTIME_ROOT SERVICE_LOG_DIR="$RUN/backend_logs" REQUEST_BLOCK_TRACE_DIR="$RUN/prefill-block-traces" MODEL_PATH
trap 'bash "$SCRIPT_DIR/scripts/stop_services.sh"' EXIT
bash "$SCRIPT_DIR/scripts/start_services.sh"
python -B "$BENCHMARK" --workload "$WORKLOAD" --session-trace "$SESSION_TRACE" \
  --turn-plan "$TURN_PLAN" --output "$RUN/requests.jsonl" \
  --base-url http://127.0.0.1:8000 --endpoint /v1/chat/completions \
  --model qwen3-8b --max-tokens 1024 --reply-length-mode source --history-mode source \
  --tokenizer "$MODEL_PATH" --ignore-eos --temperature 0 --generation-seed 20260804 \
  --limit-warmup-sessions 1000 --limit-measurement-sessions 5000 \
  --disable-thinking --continuous-arrival-window --inter-turn-arrival-mode target-exponential \
  --target-interarrival-mean-s "$TARGET_MEAN_S" --interarrival-seed 20260812 --progress-every 100
python -B "$SUMMARY" --requests "$RUN/requests.jsonl" \
  --trace "$RUN"/prefill-block-traces/*.jsonl --output-dir "$RUN"
