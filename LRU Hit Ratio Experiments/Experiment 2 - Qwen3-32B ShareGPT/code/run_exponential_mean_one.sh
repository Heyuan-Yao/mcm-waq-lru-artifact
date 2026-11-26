#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
EXPERIMENT_DIR=$(cd -- "$SCRIPT_DIR/.." && pwd)
ARTIFACT_ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
ROOT=${EXPERIMENT_ROOT:-$EXPERIMENT_DIR/runtime}
EXP1_CODE="$ARTIFACT_ROOT/LRU Hit Ratio Experiments/Experiment 1 - Qwen3-8B ShareGPT/code"
BENCH="$EXP1_CODE/shared/benchmark"
EXACT="$EXP1_CODE/exp1_qwen3_8b_sharegpt/system"
MRU_SUMMARY="$EXP1_CODE/instrumentation/mru-episode-v0221/summarize_mru_episodes.py"
WORKLOAD=${WORKLOAD:-$EXPERIMENT_DIR/dataset/reconstructed_workload.jsonl}
SOURCE_SESSION_TRACE=${SOURCE_SESSION_TRACE:-$EXPERIMENT_DIR/dataset/session_trace_rate1p5_1000w_5000m.jsonl}
TURN_PLAN=${TURN_PLAN:-$EXPERIMENT_DIR/dataset/turn_structure_1000w_5000m.jsonl}
MODEL_PATH=${MODEL_PATH:?set MODEL_PATH to the local Qwen3-32B model directory}
TARGET_MEAN_S="${1:?usage: $0 TARGET_MEAN_SECONDS [SESSION_ARRIVAL_RATE]}"
SESSION_ARRIVAL_RATE="${2:-1}"
DECODE_DEVICES=${DECODE_DEVICES:-4,5,6,7}
MEAN_TAG=${TARGET_MEAN_S//./p}
RATE_TAG=$(printf '%g' "$SESSION_ARRIVAL_RATE")
RATE_TAG=${RATE_TAG//./p}
RESULT_ROOT="${RESULT_ROOT:-$ROOT/results}"
RUN="$RESULT_ROOT/exponential_mean${MEAN_TAG}s_rate${RATE_TAG}_dtp4_$(date +%Y%m%d-%H%M%S)"

mkdir -p "$RUN/traces" "$RUN/backend_logs" "$RUN/prefill-block-traces" "$RUN/mru-episode-traces"
echo "$RUN" > "$ROOT/LATEST_RUN"
date --iso-8601=seconds > "$RUN/STARTED"

cat > "$RUN/experiment_config.json" <<EOF
{
  "model": "Qwen3-32B",
  "topology": "one TP=4 Prefiller on NPU 0-3 plus one TP=4 Decoder on NPU $DECODE_DEVICES",
  "workload": "$WORKLOAD",
  "warmup_sessions": 1000,
  "measurement_sessions": 5000,
  "measurement_window": "submission of session orders 1000 through 5999",
  "continuous_arrival_window": true,
  "session_arrival_rate_per_s": $SESSION_ARRIVAL_RATE,
  "interturn_distribution": "Exponential(mean=$TARGET_MEAN_S seconds)",
  "max_tokens": 1,
  "reply_length_mode": "fixed",
  "history_mode": "source",
  "thinking": false,
  "ignore_eos": true,
  "prefiller_kv_cache_bytes_per_rank": 38654705664,
  "prefiller_logical_kv_capacity_blocks": 4608,
  "decoder_kv_cache_bytes_per_rank": 8589934592,
  "block_size_tokens": 128,
  "max_model_len": 40960,
  "max_num_batched_tokens": 8192,
  "prefix_caching": true,
  "chunked_prefill": true,
  "interarrival_seed": 20260904,
  "session_arrival_trace": "frozen Experiment 1 unit-rate variates rescaled to rate $SESSION_ARRIVAL_RATE"
}
EOF

cleanup() {
  set +e
  [[ -n "${collector_pid:-}" ]] && kill "$collector_pid" >/dev/null 2>&1 || true
  bash "$SCRIPT_DIR/stop_tp4_sharegpt_services.sh" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

python "$EXACT/prepare_arrival_rate_sweep.py" \
  --input "$SOURCE_SESSION_TRACE" --output-dir "$RUN/traces" --rates "$SESSION_ARRIVAL_RATE" \
  > "$RUN/prepare.log"

export SERVICE_LOG_DIR="$RUN/backend_logs"
export REQUEST_BLOCK_TRACE_DIR="$RUN/prefill-block-traces"
export MRU_EPISODE_TRACE_DIR="$RUN/mru-episode-traces"
export VLLM_SLRU_PROTECTED_RATIO=0
export DECODE_DEVICES
bash "$SCRIPT_DIR/start_tp4_sharegpt_services.sh" > "$RUN/service-start.log" 2>&1

for port in 7100 7200; do
  curl -fsS --max-time 3 "http://127.0.0.1:${port}/health" >/dev/null
done
curl -fsS --max-time 3 http://127.0.0.1:8000/healthcheck >/dev/null

collector_pid=""
if [[ "${COLLECT_METRICS:-0}" == 1 ]]; then
  : "${METRICS_COLLECTOR:?set METRICS_COLLECTOR to collect_kv_metrics.py, or leave COLLECT_METRICS=0}"
  python "$METRICS_COLLECTOR" \
    --output "$RUN/metrics.jsonl" --interval 0.5 --host 127.0.0.1 \
    --prefill-ports 7100 --decode-ports 7200 \
    --proxy-port 8000 --master-metrics-port 9003 \
    > "$RUN/metrics-collector.log" 2>&1 &
  collector_pid=$!
fi

echo "[$(date --iso-8601=seconds)] benchmark start mean=$TARGET_MEAN_S rate=$SESSION_ARRIVAL_RATE" | tee "$RUN/progress.log"
set +e
python "$BENCH/run_multiturn_causal_benchmark.py" \
  --workload "$WORKLOAD" \
  --session-trace "$RUN/traces/session_trace_rate${RATE_TAG}_1000w_5000m.jsonl" \
  --turn-plan "$TURN_PLAN" \
  --output "$RUN/requests.jsonl" \
  --base-url http://127.0.0.1:8000 --endpoint /v1/chat/completions \
  --model qwen3-32b --max-tokens 1 --reply-length-mode fixed \
  --history-mode source --tokenizer "$MODEL_PATH" \
  --ignore-eos --temperature 0 --generation-seed 20260904 \
  --limit-warmup-sessions 1000 --limit-measurement-sessions 5000 \
  --continuous-arrival-window --disable-thinking \
  --inter-turn-arrival-mode target-exponential \
  --target-interarrival-mean-s "$TARGET_MEAN_S" \
  --interarrival-seed 20260904 --progress-every 100 \
  > "$RUN/benchmark.log" 2>&1
benchmark_status=$?
set -e

if grep -R -q -E "Failed to transfer KV cache|aicore exception|No space left on device" \
  "$RUN/backend_logs" "$RUN/benchmark.log" 2>/dev/null; then
  echo "Fatal backend or storage error detected" >&2
  benchmark_status=3
fi

if [[ -n "$collector_pid" ]]; then
  kill "$collector_pid" >/dev/null 2>&1 || true
  wait "$collector_pid" >/dev/null 2>&1 || true
  collector_pid=""
fi

if [[ "$benchmark_status" == 0 ]]; then
  shopt -s nullglob
  block_traces=("$RUN"/prefill-block-traces/*.jsonl)
  mru_traces=("$RUN"/mru-episode-traces/*.jsonl)
  shopt -u nullglob

  if (( ${#block_traces[@]} == 0 )); then
    echo "No Prefiller block trace was generated" >&2
    benchmark_status=2
  else
    python "$EXACT/summarize_turn_block_hits.py" \
      --requests "$RUN/requests.jsonl" --trace "${block_traces[@]}" \
      --output-dir "$RUN" --measurement-start-order 1000 \
      --measurement-end-order 5999 > "$RUN/turn_block_hit_summary.log"
  fi

  if (( ${#mru_traces[@]} > 0 )); then
    python "$MRU_SUMMARY" "${mru_traces[@]}" \
      --output "$RUN/mru_episode_summary.all.json" \
      --histogram-csv "$RUN/mru_episode_histogram.all.csv" \
      --bin-width-seconds 1 > "$RUN/mru_episode_summary.all.log"
  fi
fi

if [[ "$benchmark_status" == 0 ]]; then
  touch "$RUN/COMPLETED"
else
  touch "$RUN/FAILED"
fi
printf 'status=%s\nfinished=%s\n' "$benchmark_status" "$(date --iso-8601=seconds)" > "$RUN/FINISHED"
echo "[$(date --iso-8601=seconds)] benchmark finished status=$benchmark_status" | tee -a "$RUN/progress.log"
exit "$benchmark_status"
