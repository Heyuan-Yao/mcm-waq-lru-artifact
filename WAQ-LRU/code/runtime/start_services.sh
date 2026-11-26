#!/usr/bin/env bash
set -Eeuo pipefail
ulimit -c 0
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${WAQ_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
RUNTIME=${WAQ_RUNTIME:-$SCRIPT_DIR}
MODEL=${MODEL_PATH:-<MODEL_DIR>/Qwen3-32B}
: "${RUN_OUT:?}" "${WAQ_POLICY:?}"
mkdir -p "$RUN_OUT/service-logs" "$RUN_OUT/block-traces" "$ROOT/state"
[[ ! -s "$ROOT/state/process-groups" ]] || { echo 'Stop previous owned services first'; exit 1; }
python - <<'PY'
import socket
from pathlib import Path
low, high = map(int, Path('/proc/sys/net/ipv4/ip_local_port_range').read_text().split())
ports = (7100,7200,18000,*range(27000,27004),*range(27200,27204))
for port in ports:
    assert not low <= port <= high, f'Fixed port {port} overlaps ephemeral range'
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        s.bind(('0.0.0.0',port))
PY
export LD_LIBRARY_PATH="/usr/local/lib:/usr/local/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONHASHSEED=0 HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_CONNECT_TIMEOUT=10000 ASCEND_TRANSFER_TIMEOUT=10000
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export ASCEND_WORK_PATH="$ROOT/ascend-work"
launch() {
  local devices=$1 port=$2 kvport=$3 role=$4 bytes=$5 name=$6 quota=""
  local -a extra=()
  if [[ "$role" == kv_producer ]]; then
    [[ "$WAQ_POLICY" != waq ]] || quota="${VLLM_WAQ_QUOTAS:?}"
    extra=(WAQ32_PROBE=1 "PYTHONPATH=$RUNTIME:${PYTHONPATH:-}"
      "WAQ32_POOL_TRACE=$RUN_OUT/block-traces/pool-{pid}.jsonl"
      "VLLM_REQUEST_BLOCK_TRACE_PATH=$RUN_OUT/block-traces/prefill-block-stats-{pid}.jsonl")
  fi
  local kv='{"kv_connector":"MooncakeConnectorV1","kv_role":"'"$role"'","kv_ip":"127.0.0.1","kv_port":'"$kvport"',"kv_connector_extra_config":{"use_mooncake_loopback":true,"prefill":{"tp_size":4,"dp_size":1},"decode":{"tp_size":4,"dp_size":1}}}'
  setsid env "${extra[@]}" "VLLM_WAQ_QUOTAS=$quota" ASCEND_RT_VISIBLE_DEVICES="$devices" \
    vllm serve "$MODEL" --served-model-name qwen3-32b --host 0.0.0.0 --port "$port" \
    --tensor-parallel-size 4 --max-model-len 12288 --kv-cache-memory "$bytes" \
    --max-num-batched-tokens 8192 --block-size 128 --enable-prefix-caching \
    --enable-chunked-prefill --generation-config vllm --enforce-eager \
    --kv-transfer-config "$kv" > "$RUN_OUT/service-logs/$name.log" 2>&1 &
  echo "$!" >> "$ROOT/state/process-groups"
}
launch 0,1,2,3 7100 27000 kv_producer 38654705664 prefill
launch 4,5,6,7 7200 27200 kv_consumer 8589934592 decode
deadline=$((SECONDS+1200))
while ((SECONDS<deadline)); do
  if curl -fsS --max-time 2 http://127.0.0.1:7100/health >/dev/null 2>&1 &&
     curl -fsS --max-time 2 http://127.0.0.1:7200/health >/dev/null 2>&1; then break; fi
  if grep -aEq 'Engine core initialization failed|EngineCore encountered a fatal error|Unexpected physical blocks' "$RUN_OUT"/service-logs/*.log; then exit 1; fi
  sleep 3
done
curl -fsS --max-time 3 http://127.0.0.1:7100/health >/dev/null
curl -fsS --max-time 3 http://127.0.0.1:7200/health >/dev/null
setsid env VLLM_WAQ_QUOTAS= WAQ32_PROBE=0 python "$RUNTIME/proxy.py" \
  --host 0.0.0.0 --port 18000 --prefiller-hosts 127.0.0.1 --prefiller-ports 7100 \
  --decoder-hosts 127.0.0.1 --decoder-ports 7200 --max-retries 1 \
  > "$RUN_OUT/service-logs/proxy.log" 2>&1 &
echo "$!" >> "$ROOT/state/process-groups"
for _ in $(seq 1 60); do
  if curl -fsS --max-time 2 http://127.0.0.1:18000/healthcheck >/dev/null 2>&1; then exit 0; fi
  sleep 2
done
exit 1
