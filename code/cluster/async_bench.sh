#!/usr/bin/env bash
# Run async_bench.py against three engines with the A/B base args: stock, gate on Scheduler, gate on AsyncScheduler.
set -uo pipefail
B=/home/lhy/branching; PY=/home/lhy/triage/.venv/bin/python; VLLM=/home/lhy/triage/.venv/bin/vllm; OUT=$B/ab/async_bench; mkdir -p $OUT
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  TOKENIZERS_PARALLELISM=false CPATH=/home/lhy/triage/pyinc/python3.10:/home/lhy/triage/pyinc
BASE=(serve /home/lhy/models/qwen3-30b-a3b --served-model-name qwen3-30b-a3b --host 127.0.0.1 --port 8000
  --dtype bfloat16 --tensor-parallel-size 2 --gpu-memory-utilization 0.88 --max-model-len 40960 --max-num-seqs 64
  --max-num-batched-tokens 8192 --enable-prefix-caching --enable-prompt-tokens-details --seed 17
  --kv-offloading-size 100 --kv-offloading-backend native)
for V in ${VARIANTS:-stock gate_sync gate_async}; do
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do [ "$(ps -o user= -p $pid | tr -d " ")" != lhy ] && { echo "foreign GPU process $pid; stopping"; exit 0; }; done
  case $V in stock) X=();; gate_sync) X=(--scheduler-cls prio_gate.PrioGateSchedulerSync);; gate_async) X=(--scheduler-cls prio_gate.PrioGateScheduler);;
    cadence) X=(--scheduler-cls baselines.CadenceScheduler);;
    autellix) X=(--scheduler-cls baselines.AutellixScheduler --scheduling-policy priority);;
    mars) X=(--scheduler-cls mars.MarsScheduler);;
  esac
  PYTHONPATH=$B/code/engine_hook nohup $PY $VLLM "${BASE[@]}" "${X[@]}" > $OUT/engine-$V.log 2>&1 &
  EP=$!
  for i in $(seq 1 120); do curl -s -m 2 localhost:8000/health >/dev/null && break; sleep 5; done
  $PY $B/code/cluster/async_bench.py http://127.0.0.1:8000 $V $OUT/$V.json
  kill $EP; for i in $(seq 1 60); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 5; done
done
echo BENCH DONE
