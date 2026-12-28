#!/usr/bin/env bash
# Start a plain-FCFS engine with the A/B base args (for pilots). Env OFFLOAD=<GiB> adds the native CPU KV tier.
set -uo pipefail
B=/home/lhy/branching; PY=/home/lhy/triage/.venv/bin/python; VLLM=/home/lhy/triage/.venv/bin/vllm
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  TOKENIZERS_PARALLELISM=false CPATH=/home/lhy/triage/pyinc/python3.10:/home/lhy/triage/pyinc
EXTRA=(); [ -n "${OFFLOAD:-}" ] && EXTRA=(--kv-offloading-size "$OFFLOAD" --kv-offloading-backend native)
if [ -n "${CPU_POLICY:-}" ]; then     # e.g. CPU_POLICY=ProgLifecyclePolicy CPU_POLICY_MODULE=prog_cpu_policy
  KVX="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"eviction_policy\":\"$CPU_POLICY\""
  [ -n "${CPU_POLICY_MODULE:-}" ] && KVX="$KVX,\"cache_policy_module_path\":\"$CPU_POLICY_MODULE\""
  EXTRA+=(--kv-transfer-config "$KVX}}")
fi
PYTHONPATH=$B/code/engine_hook nohup $PY $VLLM serve /home/lhy/models/qwen3-30b-a3b --served-model-name qwen3-30b-a3b --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --tensor-parallel-size 2 --gpu-memory-utilization 0.88 --max-model-len 40960 --max-num-seqs 64 \
  --max-num-batched-tokens 8192 --enable-prefix-caching --enable-prompt-tokens-details --seed 17 "${EXTRA[@]}" \
  > "$B/ab/engine-pilot.log" 2>&1 &
echo $! > "$B/ab/engine.pid"
for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:8000/health >/dev/null && { echo up; exit 0; }; sleep 5; done
echo "engine failed"; tail -20 "$B/ab/engine-pilot.log"; exit 1
