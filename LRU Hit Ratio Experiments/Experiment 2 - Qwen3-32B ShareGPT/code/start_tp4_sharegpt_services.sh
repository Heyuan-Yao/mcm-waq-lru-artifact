#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
EXPERIMENT_DIR=$(cd -- "$SCRIPT_DIR/.." && pwd)
ARTIFACT_ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
ROOT=${EXPERIMENT_ROOT:-$EXPERIMENT_DIR/runtime}
MODEL=${MODEL_PATH:?set MODEL_PATH to the local Qwen3-32B model directory}
PROXY=${PROXY_PATH:-$ARTIFACT_ROOT/WAQ-LRU/code/runtime/proxy.py}
LOGDIR=${SERVICE_LOG_DIR:-$ROOT/run/backend_logs}
TRACE_DIR=${REQUEST_BLOCK_TRACE_DIR:-$ROOT/run/prefill-block-traces}
PREFILL_KV_CACHE_MEMORY_BYTES=38654705664
DECODE_KV_CACHE_MEMORY_BYTES=8589934592
DECODE_DEVICES=${DECODE_DEVICES:-4,5,6,7}
mkdir -p "$LOGDIR" "$TRACE_DIR" "$ROOT/run"
export LD_LIBRARY_PATH="/usr/local/lib:/usr/local/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONHASHSEED=0
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_CONNECT_TIMEOUT=10000
export ASCEND_TRANSFER_TIMEOUT=10000
export ASCEND_WORK_PATH="${ASCEND_WORK_PATH:-$ROOT/ascend-work}"
mkdir -p "$ASCEND_WORK_PATH"

bash "$SCRIPT_DIR/stop_tp4_sharegpt_services.sh" || true
: > "$ROOT/run/server.pids"

launch_server() {
  local devices=$1
  local api_port=$2
  local kv_port=$3
  local role=$4
  local tensor_parallel_size=$5
  local kv_cache_memory=$6
  local log_name=$7
  local kv_config block_trace_path="" mru_trace_path=""

  if [[ "$role" == "kv_producer" ]]; then
    block_trace_path="$TRACE_DIR/prefill-block-stats-{pid}.jsonl"
    if [[ -n "${MRU_EPISODE_TRACE_DIR:-}" ]]; then
      mkdir -p "$MRU_EPISODE_TRACE_DIR"
      mru_trace_path="$MRU_EPISODE_TRACE_DIR/prefill-mru-episodes-{pid}.jsonl"
    fi
  fi

  kv_config='{"kv_connector":"MooncakeConnectorV1","kv_role":"'"$role"'","kv_ip":"127.0.0.1","kv_port":'"$kv_port"',"kv_connector_extra_config":{"use_mooncake_loopback":true,"prefill":{"tp_size":4,"dp_size":1},"decode":{"tp_size":4,"dp_size":1}}}'

  setsid env ASCEND_RT_VISIBLE_DEVICES="$devices" \
  VLLM_REQUEST_BLOCK_TRACE_PATH="$block_trace_path" \
  VLLM_MRU_EPISODE_TRACE_PATH="$mru_trace_path" \
  nohup vllm serve "$MODEL" \
    --served-model-name qwen3-32b \
    --host 0.0.0.0 \
    --port "$api_port" \
    --tensor-parallel-size "$tensor_parallel_size" \
    --max-model-len 40960 \
    --kv-cache-memory "$kv_cache_memory" \
    --max-num-batched-tokens 8192 \
    --block-size 128 \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --generation-config vllm \
    --enforce-eager \
    --kv-transfer-config "$kv_config" \
    > "$LOGDIR/$log_name" 2>&1 &
  echo "$!" >> "$ROOT/run/server.pids"
}

launch_server 0,1,2,3 7100 37000 kv_producer 4 "$PREFILL_KV_CACHE_MEMORY_BYTES" prefill.log
launch_server "$DECODE_DEVICES" 7200 37200 kv_consumer "4" "$DECODE_KV_CACHE_MEMORY_BYTES" decode.log

deadline=$((SECONDS + 1200))
while (( SECONDS < deadline )); do
  healthy=0
  for port in 7100 7200; do
    if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      healthy=$((healthy + 1))
    fi
  done
  [[ "$healthy" == 2 ]] && break
  sleep 5
done
[[ "${healthy:-0}" == 2 ]]

setsid python "$PROXY" \
  --host 0.0.0.0 \
  --port 8000 \
  --prefiller-hosts 127.0.0.1 \
  --prefiller-ports 7100 \
  --decoder-hosts 127.0.0.1 \
  --decoder-ports 7200 \
  > "$LOGDIR/proxy.log" 2>&1 &
echo "$!" > "$ROOT/run/proxy.pid"
echo "$!" >> "$ROOT/run/server.pids"

for _ in $(seq 1 120); do
  if curl -fsS --max-time 2 http://127.0.0.1:8000/healthcheck >/dev/null 2>&1; then
    exit 0
  fi
  sleep 2
done
exit 1
