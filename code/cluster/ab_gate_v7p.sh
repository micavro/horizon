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
#   pr_m1 / pr_m2  program ranks WITHOUT program id, sprint2, rank margin 1.0 / 2.0 (ablation ladder)
#   prog_budget  prog_gate + program-level wall-clock pause budget (AIOLOS_PAUSE_BUDGET=1)
#   req_budget   req_gate + the same budget, which without a program id is per request (control)
#   req_gate_ord   req_gate + waiting queue ordered by each REQUEST's own rank (request-level SJF admission control)
#   cadence_n<N>   vllm_cadence (upstream PR #54627 lineage, 0.30 fixed-grid semantics), interval N
#   chunkcap_<C>   fcfs with --long-prefill-token-threshold C
#   autellix       Autellix Alg. 1 (PLAS on sequential, ATLAS on DAG programs); client sends the session id only
#   mars_w<W>      MARS with admission window init W (MARS's active-pool size is a deployment constant; default 30)
#   mars           MARS (in-engine MLFQ / chunk shrink / preemption + client root admission)
#   prog_ord_only  program-grouped waiting order, gate never holds
#   prog_ord_tele  program-grouped waiting order + telescoping one-step hold (N_escape * delta > t_d)
#   prog_gate_ord_cap<C>  prog_gate_ord with --long-prefill-token-threshold C
#   prog_full      prog_gate + midpoint protection + program-grouped waiting order
#   prog_gate_ord  prog_gate + program-grouped waiting queue (AIOLOS_ORDER_WAITING=1); fcfs_rep = fcfs repeat
#   prog_progress  prog_gate + never pause a program past its midpoint (attained >= predicted remaining work)
#   fcfs_arc / fcfs_pcpu / fcfs_pcpu_dead / prog_gate_pcpu   CPU-tier policy arms (use with OFFLOAD, CPU_HINTS=1)
#   prog_gate_s2 program ranks + prog id, sprint2 rule (count vacuous; only own-program exclusion differs)
# Env OFFLOAD=<GiB> enables native CPU KV offload on all arms.
# Env CLIENT_EXTRA is appended to every arm's client args (e.g. '--uniform-max-tokens 4096').
# Usage: ab_gate.sh <tag> <workload> <n_programs> <rate> <seed> <ingest_share> <arms...>
set -uo pipefail
TAG=$1; WL=$2; N=$3; RATE=$4; SEED=$5; SHARE=$6; shift 6; ARMS=("$@")
B=/home/lhy/branching; PY=/home/lhy/triage/.venv/bin/python; VLLM=/home/lhy/triage/.venv/bin/vllm
OUT=$B/ab/$TAG; mkdir -p "$OUT"
# MODEL=qwen (default): Qwen3-30B-A3B MoE, TP2 on GPUs 0+1, 40,960 context (calibration.env)
# MODEL=llama8b: Llama-3.1-8B-Instruct dense, TP1 on GPU ${GPU:-0}, ${MAXLEN:-131072} context (calibration_llama8b.env)
MODEL=${MODEL:-qwen}
case $MODEL in
  qwen) MPATH=/home/lhy/models/qwen3-30b-a3b; MNAME=qwen3-30b-a3b; TP=2; MLEN=${MAXLEN:-40960}; GPUS=0,1
        CAL=$B/ab/calibration.env ;;
  llama8b) MPATH=/home/lhy/models/llama-3.1-8b-instruct; MNAME=llama-3.1-8b-instruct; TP=1; MLEN=${MAXLEN:-131072}
        GPUS=${GPU:-0}; CAL=$B/ab/calibration_llama8b.env; export CUDA_VISIBLE_DEVICES=$GPUS ;;
  *) echo "unknown MODEL $MODEL"; exit 1 ;;
esac
[ -f "$CAL" ] || { echo "missing calibration $CAL (run cluster/qwen_probe.py for this model)"; exit 1; }
source "$CAL"                            # AIOLOS_PREFILL_S_PER_TOK, AIOLOS_STEP_BASE_S, AIOLOS_STEP_PER_SEQ_S
# same engine environment as scheduling_matrix_20261117/lab_control.py (FlashInfer sampler JIT needs Python headers)
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  TOKENIZERS_PARALLELISM=false CPATH=/home/lhy/triage/pyinc/python3.10:/home/lhy/triage/pyinc
PORT=${PORT:-8000}
PIDFILE=$B/ab/engine-${PORT}.pid
BASE_ARGS=(serve $MPATH --served-model-name $MNAME --host 127.0.0.1 --port $PORT
  --dtype bfloat16 --tensor-parallel-size $TP --gpu-memory-utilization 0.88 --max-model-len $MLEN --max-num-seqs 64
  --max-num-batched-tokens 8192 --enable-prefix-caching --enable-prompt-tokens-details --seed 17)

stop_engine() {
  if [ -f "$PIDFILE" ]; then kill "$(cat "$PIDFILE")" 2>/dev/null; fi
  for i in $(seq 1 60); do
    if ! curl -s -m 2 http://127.0.0.1:$PORT/health >/dev/null && \
       [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $GPUS)" ]; then return 0; fi
    sleep 5
  done
  echo "engine did not stop" >&2; return 1
}

for ARM in "${ARMS[@]}"; do
  echo "[$(date -u +%FT%TZ)] ARM $ARM start"
  stop_engine || exit 1
  unset MARS_WINDOW_INIT
  EXTRA=(); CLIENT=(); RULE=sprint2; MARGIN=2.0; BUDGET=0; PROTECT=0; ORDER=0; GOFF=0; CADN=8; CPOL=${CPU_POLICY:-}
  case $ARM in
    cadence_n*) CADN=${ARM#cadence_n}; EXTRA=(--scheduler-cls baselines.CadenceScheduler) ;;
    chunkcap_*) EXTRA=(--long-prefill-token-threshold ${ARM#chunkcap_}) ;;
    autellix) EXTRA=(--scheduler-cls baselines.AutellixScheduler --scheduling-policy priority); CLIENT=(--send-rank --rank-mode id) ;;
    mars_w*) EXTRA=(--scheduler-cls mars.MarsScheduler --scheduling-policy priority); CLIENT=(--mars-admission); export MARS_WINDOW_INIT=${ARM#mars_w} ;;
    mars) EXTRA=(--scheduler-cls mars.MarsScheduler --scheduling-policy priority); CLIENT=(--mars-admission) ;;
    prog_ord_tele) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode online); RULE=telescope; ORDER=1 ;;
    prog_ord_only) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode online); RULE=horizon; ORDER=1; GOFF=1 ;;
    prog_gate_ord_cap*) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler --long-prefill-token-threshold ${ARM#prog_gate_ord_cap}); CLIENT=(--send-rank --rank-mode online); RULE=horizon; ORDER=1 ;;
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
    pr_m1) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode online --no-prog-id); RULE=sprint2; MARGIN=1.0 ;;
    pr_m2) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode online --no-prog-id); RULE=sprint2 ;;
    prog_budget) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode online); RULE=horizon; BUDGET=1 ;;
    req_budget) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode request); RULE=sprint2; BUDGET=1 ;;
    prog_progress) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode online); RULE=horizon; PROTECT=1 ;;
    prog_gate_ord) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode online); RULE=horizon; ORDER=1 ;;
    req_gate_ord) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode request); RULE=sprint2; ORDER=1 ;;
    prog_full) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode online); RULE=horizon; PROTECT=1; ORDER=1 ;;
    fcfs_rep) ;;
    fcfs_arc) CPOL=arc ;;
    fcfs_pcpu) CPOL=pcpu ;;
    fcfs_pcpu_dead) CPOL=pcpu_dead ;;
    prog_gate_pcpu) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode online); RULE=horizon; CPOL=pcpu ;;
    prog_gate_s2) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode online); RULE=sprint2 ;;
    *) echo "unknown arm $ARM"; exit 1 ;;
  esac
  # OFFLOAD=<GiB> adds vLLM's native CPU KV tier (OffloadingConnector, LRU) to EVERY arm
  [ -n "${OFFLOAD:-}" ] && EXTRA+=(--kv-offloading-size "$OFFLOAD" --kv-offloading-backend native)
  # CPU-tier eviction policy (per arm, or CPU_POLICY env for all): lru (native default) | arc | pcpu | pcpu_dead
  # pcpu = engine_hook/prog_cpu_policy.py (finished + superseded program context first); pcpu_dead = finished only
  POLENV=""
  case $CPOL in
    ""|lru) ;;
    arc) PNAME=arc; PMOD="" ;;
    pcpu) PNAME=ProgLifecyclePolicy; PMOD=prog_cpu_policy; POLENV=superseded ;;
    pcpu_dead) PNAME=ProgLifecyclePolicy; PMOD=prog_cpu_policy; POLENV=dead_lru ;;
    *) echo "unknown CPU policy $CPOL"; exit 1 ;;
  esac
  if [ -n "$CPOL" ] && [ "$CPOL" != lru ]; then
    KVX="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"eviction_policy\":\"$PNAME\""
    [ -n "$PMOD" ] && KVX="$KVX,\"cache_policy_module_path\":\"$PMOD\""
    EXTRA+=(--kv-transfer-config "$KVX}}")
  fi
  [ "${CPU_HINTS:-0}" = 1 ] && CLIENT+=(--cpu-hints)     # identical client hints in every arm (lru / arc ignore them)
  PYTHONPATH=$B/code/engine_hook AIOLOS_STATS_EVERY_S=30 AIOLOS_GATE_RULE=$RULE AIOLOS_RANK_MARGIN=$MARGIN AIOLOS_PAUSE_BUDGET=$BUDGET AIOLOS_PROTECT_PROGRESS=$PROTECT AIOLOS_ORDER_WAITING=$ORDER AIOLOS_GATE_OFF=$GOFF AIOLOS_CADENCE_N=$CADN AIOLOS_CPU_POLICY_ORDER=${POLENV:-superseded} nohup $PY $VLLM "${BASE_ARGS[@]}" "${EXTRA[@]}" \
    > "$OUT/engine-$ARM.log" 2>&1 &
  echo $! > "$PIDFILE"
  for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:$PORT/health >/dev/null && break; sleep 5; done
  curl -s -m 2 http://127.0.0.1:$PORT/health >/dev/null || { echo "engine $ARM failed to start"; tail -30 "$OUT/engine-$ARM.log"; exit 1; }
  curl -s http://127.0.0.1:$PORT/metrics > "$OUT/metrics-$ARM-before.prom"
  $PY $B/code/workloads/run_workload.py --workload "$WL" --base-url http://127.0.0.1:$PORT --model $MNAME \
    --search-url http://127.0.0.1:8300 --questions $B/data/questions.jsonl --latency $B/code/search/latency_cdfs.json \
    --n-programs "$N" --rate "$RATE" --ingest-share "$SHARE" --seed "$SEED" "${CLIENT[@]}" ${CLIENT_EXTRA:-} \
    --out "$OUT/$ARM.jsonl" > "$OUT/client-$ARM.log" 2>&1
  curl -s http://127.0.0.1:$PORT/metrics > "$OUT/metrics-$ARM-after.prom"
  echo "[$(date -u +%FT%TZ)] ARM $ARM done: $(tail -1 "$OUT/client-$ARM.log")"
done
stop_engine
echo "[$(date -u +%FT%TZ)] AB $TAG COMPLETE"
