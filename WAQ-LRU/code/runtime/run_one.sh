#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${WORKLOAD:?path to reconstructed workload JSONL}"
: "${SESSION_TRACE:?path to session_trace.jsonl}"
: "${TURN_PLAN:?path to turn_plan.jsonl}"
: "${RUN_OUT:?output directory}"
: "${WAQ_POLICY:?use lru or waq}"

if [[ "$WAQ_POLICY" == "waq" ]]; then
  : "${VLLM_WAQ_QUOTAS:?for example w1:3575,w2:1032}"
elif [[ "$WAQ_POLICY" != "lru" ]]; then
  echo "WAQ_POLICY must be lru or waq" >&2
  exit 2
else
  export VLLM_WAQ_QUOTAS=
fi

export WAQ_RUNTIME=${WAQ_RUNTIME:-$SCRIPT_DIR}
mkdir -p "$RUN_OUT"
trap 'bash "$SCRIPT_DIR/stop_services.sh"' EXIT

bash "$SCRIPT_DIR/start_services.sh"
python "$SCRIPT_DIR/run_multiturn_causal_benchmark.py" \
  --workload "$WORKLOAD" \
  --session-trace "$SESSION_TRACE" \
  --turn-plan "$TURN_PLAN" \
  --output "$RUN_OUT/requests.jsonl" \
  --base-url http://127.0.0.1:18000 \
  --model qwen3-32b \
  --max-tokens 1 \
  --history-mode source \
  --ignore-eos \
  --disable-thinking \
  --waq-cache-salt-from-session-id \
  --inter-turn-arrival-mode workflow-exponential \
  --interarrival-seed 20260812 \
  --generation-seed 20260721 \
  --continuous-arrival-window \
  --max-concurrency 512 \
  --max-connections 512 \
  --timeout 180 \
  --progress-every 500

touch "$RUN_OUT/benchmark.finished"
python -B "$SCRIPT_DIR/audit.py" summary "$RUN_OUT" --output "$RUN_OUT/exact_hit_summary.reproduced.json" > "$RUN_OUT/audit.log"
