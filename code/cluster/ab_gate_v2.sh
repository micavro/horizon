#!/usr/bin/env bash
# Real-GPU A/B of the in-engine prefill gate on Qwen3-30B-A3B TP2 (asus04, GPUs 0+1, NVLink pair).
# Each arm: fresh engine (empty prefix cache), identical seed / arrival stream / tool latencies, open-loop Poisson.
#   fcfs       plain vLLM 0.30 FCFS
#   prio       --scheduling-policy priority, client sends vLLM priority = program rank (proxy-priority analogue)
#   gate       FCFS + --scheduler-cls prio_gate.PrioGateScheduler (sprint2), client sends aiolos_* xargs
#   prio_gate  both
#   gate_online  gate engine + zero-prior OnlinePredictor ranks (workloads/online_predictor.py)
#   req_gate   gate engine, program-BLIND RequestPredictor ranks (no program id / history)
#   req_gate_h   req_gate ranks + horizon rule, raw request counts (ablation)
#   prog_gate  gate engine, program-aware OnlinePredictor ranks + aiolos_prog_id, horizon rule (distinct programs)
#   req_gate_lh / prog_gate_lh  same with the legacy new-token hint (ablation: gate blind to post-compaction prefills)
#   prog_gate_s2 program ranks + prog id, sprint2 rule (count vacuous; only own-program exclusion differs)
# Env OFFLOAD=<GiB> enables native CPU KV offload on all arms.
# Env CLIENT_EXTRA is appended to every arm's client args (e.g. '--uniform-max-tokens 4096').
# Usage: ab_gate.sh <tag> <workload> <n_programs> <rate> <seed> <ingest_share> <arms...>
set -uo pipefail
TAG=$1; WL=$2; N=$3; RATE=$4; SEED=$5; SHARE=$6; shift 6; ARMS=("$@")
B=/home/lhy/branching; PY=/home/lhy/triage/.venv/bin/python; VLLM=/home/lhy/triage/.venv/bin/vllm
OUT=$B/ab/$TAG; mkdir -p "$OUT"
source "$B/ab/calibration.env"           # AIOLOS_PREFILL_S_PER_TOK, AIOLOS_DECODE_STEP_S
# same engine environment as scheduling_matrix_20261117/lab_control.py (FlashInfer sampler JIT needs Python headers)
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  TOKENIZERS_PARALLELISM=false CPATH=/home/lhy/triage/pyinc/python3.10:/home/lhy/triage/pyinc
BASE_ARGS=(serve /home/lhy/models/qwen3-30b-a3b --served-model-name qwen3-30b-a3b --host 127.0.0.1 --port 8000
  --dtype bfloat16 --tensor-parallel-size 2 --gpu-memory-utilization 0.88 --max-model-len 40960 --max-num-seqs 64
  --max-num-batched-tokens 8192 --enable-prefix-caching --enable-prompt-tokens-details --seed 17)

stop_engine() {
  if [ -f "$B/ab/engine.pid" ]; then kill "$(cat "$B/ab/engine.pid")" 2>/dev/null; fi
  for i in $(seq 1 60); do
    if ! curl -s -m 2 http://127.0.0.1:8000/health >/dev/null && \
       [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 0,1)" ]; then return 0; fi
    sleep 5
  done
  echo "engine did not stop" >&2; return 1
}

for ARM in "${ARMS[@]}"; do
  echo "[$(date -u +%FT%TZ)] ARM $ARM start"
  stop_engine || exit 1
  EXTRA=(); CLIENT=(); RULE=sprint2
  case $ARM in
    fcfs) ;;
    prio) EXTRA=(--scheduling-policy priority); CLIENT=(--send-rank --native-priority) ;;
    gate) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank) ;;
    gate_online) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode online) ;;
    prio_gate) EXTRA=(--scheduling-policy priority --scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --native-priority) ;;
    req_gate) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode request); RULE=sprint2 ;;
    req_gate_h) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode request); RULE=horizon ;;
    prog_gate) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode online); RULE=horizon ;;
    req_gate_lh) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode request --hint-mode legacy); RULE=sprint2 ;;
    prog_gate_lh) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode online --hint-mode legacy); RULE=horizon ;;
    prog_gate_s2) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode online); RULE=sprint2 ;;
    *) echo "unknown arm $ARM"; exit 1 ;;
  esac
  # OFFLOAD=<GiB> adds vLLM's native CPU KV tier (OffloadingConnector, LRU) to EVERY arm
  [ -n "${OFFLOAD:-}" ] && EXTRA+=(--kv-offloading-size "$OFFLOAD" --kv-offloading-backend native)
  PYTHONPATH=$B/code/engine_hook AIOLOS_STATS_EVERY_S=30 AIOLOS_GATE_RULE=$RULE nohup $PY $VLLM "${BASE_ARGS[@]}" "${EXTRA[@]}" \
    > "$OUT/engine-$ARM.log" 2>&1 &
  echo $! > "$B/ab/engine.pid"
  for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:8000/health >/dev/null && break; sleep 5; done
  curl -s -m 2 http://127.0.0.1:8000/health >/dev/null || { echo "engine $ARM failed to start"; tail -30 "$OUT/engine-$ARM.log"; exit 1; }
  curl -s http://127.0.0.1:8000/metrics > "$OUT/metrics-$ARM-before.prom"
  $PY $B/code/workloads/run_workload.py --workload "$WL" --base-url http://127.0.0.1:8000 --model qwen3-30b-a3b \
    --search-url http://127.0.0.1:8300 --questions $B/data/questions.jsonl --latency $B/code/search/latency_cdfs.json \
    --n-programs "$N" --rate "$RATE" --ingest-share "$SHARE" --seed "$SEED" "${CLIENT[@]}" ${CLIENT_EXTRA:-} \
    --out "$OUT/$ARM.jsonl" > "$OUT/client-$ARM.log" 2>&1
  curl -s http://127.0.0.1:8000/metrics > "$OUT/metrics-$ARM-after.prom"
  echo "[$(date -u +%FT%TZ)] ARM $ARM done: $(tail -1 "$OUT/client-$ARM.log")"
done
stop_engine
echo "[$(date -u +%FT%TZ)] AB $TAG COMPLETE"
