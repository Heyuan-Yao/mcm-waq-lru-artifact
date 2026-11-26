#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SYSTEM_DIR=$(cd -- "$SCRIPT_DIR/.." && pwd)
EXPERIMENT_DIR=$(cd -- "$SYSTEM_DIR/../../.." && pwd)
RUNTIME_ROOT=${RUNTIME_ROOT:-$EXPERIMENT_DIR/runtime}
LOGDIR=${SERVICE_LOG_DIR:-$RUNTIME_ROOT/logs}
TRACE_DIR=${REQUEST_BLOCK_TRACE_DIR:-$RUNTIME_ROOT/prefill-block-traces}
MODEL_PATH=${MODEL_PATH:?set MODEL_PATH to the local Qwen3-8B directory}
PROXY_PATH=${PROXY_PATH:-$SYSTEM_DIR/source/proxy.py}
export MOONCAKE_CONFIG_PATH=${MOONCAKE_CONFIG_PATH:-$SYSTEM_DIR/mooncake.json}
mkdir -p "$RUNTIME_ROOT" "$LOGDIR" "$TRACE_DIR"
bash "$SCRIPT_DIR/stop_services.sh" || true

nohup mooncake_master --port 50088 --eviction_high_watermark_ratio 0.90 \
  --eviction_ratio 0.10 --default_kv_lease_ttl 11000 --logtostderr=true \
  > "$LOGDIR/mooncake-master.log" 2>&1 &
echo "$!" > "$RUNTIME_ROOT/mooncake-master.pid"

launch_server() {
  local device=$1 api_port=$2 kv_port=$3 lookup_port=$4 role=$5 log_name=$6
  local cache_args=() trace_path=""
  [[ "$role" == kv_producer ]] && cache_args=(--kv-cache-memory 42949672960)
  [[ "$role" == kv_producer ]] && trace_path="$TRACE_DIR/prefill-block-stats-{pid}.jsonl"
  local kv_config
  kv_config='{"kv_connector":"MultiConnector","kv_role":"'"$role"'","kv_load_failure_policy":"recompute","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV1","kv_role":"'"$role"'","kv_port":"'"$kv_port"'","kv_connector_extra_config":{"use_mooncake_loopback":true,"prefill":{"dp_size":1,"tp_size":1},"decode":{"dp_size":1,"tp_size":1}}},{"kv_connector":"AscendStoreConnector","kv_role":"'"$role"'","kv_connector_extra_config":{"lookup_rpc_port":"'"$lookup_port"'","backend":"mooncake"}}]}}'
  ASCEND_RT_VISIBLE_DEVICES="$device" VLLM_MOONCAKE_BOOTSTRAP_PORT="$kv_port" \
  VLLM_REQUEST_BLOCK_TRACE_PATH="$trace_path" nohup vllm serve "$MODEL_PATH" \
    --served-model-name qwen3-8b --host 0.0.0.0 --port "$api_port" \
    --tensor-parallel-size 1 --max-model-len 4096 --max-num-batched-tokens 4096 \
    "${cache_args[@]}" --block-size 128 --enable-prefix-caching \
    --no-enable-chunked-prefill --enforce-eager --kv-transfer-config "$kv_config" \
    > "$LOGDIR/$log_name" 2>&1 &
  echo "$!" >> "$RUNTIME_ROOT/server.pids"
}

: > "$RUNTIME_ROOT/server.pids"
launch_server 0 7100 36000 41000 kv_producer prefill.log
for rank in 0 1 2 3; do
  launch_server "$((4 + rank))" "$((7200 + rank))" "$((36200 + rank))" "$((42000 + rank))" kv_consumer "decode-${rank}.log"
done

nohup python -B "$PROXY_PATH" --host 0.0.0.0 --port 8000 \
  --prefiller-hosts 127.0.0.1 --prefiller-ports 7100 \
  --decoder-hosts 127.0.0.1 127.0.0.1 127.0.0.1 127.0.0.1 \
  --decoder-ports 7200 7201 7202 7203 > "$LOGDIR/proxy.log" 2>&1 &
echo "$!" > "$RUNTIME_ROOT/proxy.pid"
