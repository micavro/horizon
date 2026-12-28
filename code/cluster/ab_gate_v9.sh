#!/usr/bin/env bash
# v9 Real-GPU A/B runner (code_v9) -- supports all 8 main arms + ablation/heuristic controls:
#   Main 8 arms:
#     fcfs (vLLM default), req_sjf (Request-level SJF), v8_ord (Program-level SJF / Horizon-Order),
#     autellix_nopreempt (Autellix PLAS/ATLAS), mars / mars_engine_only (MARS),
#     concur (CONCUR ICML'26 AIMD), thunderagent (ThunderAgent ICML'26 single-node Pause/Restore),
#     v8 (Horizon)
#   Ablation & heuristic arms:
#     pr65283_n16 (vLLM-PrioHold), req_gate_ord_resid (ReqGate), v8_sprint2 (Horizon-Conservative),
#     v8_all (Horizon+UnifiedQueue), v8_budget (Horizon-Budget)
# Usage: ab_gate_v9.sh <tag> <workload> <n_programs> <rate> <seed> <ingest_share> <arms...>
set -uo pipefail
TAG=$1; WL=$2; N=$3; RATE=$4; SEED=$5; SHARE=$6; shift 6; ARMS=("$@")
B=/home/lhy/branching; PY=/home/lhy/triage/.venv/bin/python; VLLM=/home/lhy/triage/.venv/bin/vllm
CODE=${CODE:-$B/code_v9}
PORT=${PORT:-8000}
PIDFILE=$B/ab/engine-v9-${PORT}.pid
OUT=$B/ab/$TAG; mkdir -p "$OUT"
MODEL=${MODEL:-qwen}
case $MODEL in
  qwen) MPATH=/home/lhy/models/qwen3-30b-a3b; MNAME=qwen3-30b-a3b; TP=2; MLEN=${MAXLEN:-40960}; GPUS=${GPUS:-0,1}
        CAL=$B/ab/calibration.env; export AIOLOS_STEP_PER_KVTOK_S=${AIOLOS_STEP_PER_KVTOK_S:-1.07e-7}; export AIOLOS_RESTORE_S_PER_TOK=${AIOLOS_RESTORE_S_PER_TOK:-2.46e-6} ;;
  llama8b) MPATH=/home/lhy/models/llama-3.1-8b-instruct; MNAME=llama-3.1-8b-instruct; TP=1; MLEN=${MAXLEN:-131072}
        GPUS=${GPU:-0}; CAL=$B/ab/calibration_llama8b.env; export CUDA_VISIBLE_DEVICES=$GPUS
        export AIOLOS_STEP_PER_KVTOK_S=${AIOLOS_STEP_PER_KVTOK_S:-1.7e-7}; export AIOLOS_RESTORE_S_PER_TOK=${AIOLOS_RESTORE_S_PER_TOK:-6.55e-6} ;;
  *) echo "unknown MODEL $MODEL"; exit 1 ;;
esac
[ -f "$CAL" ] || { echo "missing calibration $CAL"; exit 1; }
source "$CAL"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  TOKENIZERS_PARALLELISM=false CPATH=/home/lhy/triage/pyinc/python3.10:/home/lhy/triage/pyinc
BASE_ARGS=(serve $MPATH --served-model-name $MNAME --host 127.0.0.1 --port $PORT
  --dtype bfloat16 --tensor-parallel-size $TP --gpu-memory-utilization 0.88 --max-model-len $MLEN --max-num-seqs 64
  --max-num-batched-tokens 8192 --enable-prefix-caching --enable-prompt-tokens-details --seed 17)
if [[ $MODEL == qwen ]]; then
  if [[ -n ${HF_OVERRIDES:-} ]]; then
    BASE_ARGS+=(--hf-overrides "$HF_OVERRIDES")
  elif [[ -n ${ROPE_SCALING:-} ]]; then
    BASE_ARGS+=(--hf-overrides "{\"rope_scaling\":$ROPE_SCALING,\"max_position_embeddings\":$MLEN}")
  elif (( MLEN == 65536 )); then
    BASE_ARGS+=(--hf-overrides '{"rope_scaling":{"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":32768,"rope_theta":1000000.0},"max_position_embeddings":65536}')
  elif (( MLEN > 40960 )); then
    BASE_ARGS+=(--hf-overrides "{\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4.0,\"original_max_position_embeddings\":32768,\"rope_theta\":1000000.0},\"max_position_embeddings\":$MLEN}")
  fi
fi

stop_engine() {
  if [ -f "$PIDFILE" ]; then kill "$(cat "$PIDFILE")" 2>/dev/null; fi
  for i in $(seq 1 60); do
    if ! curl -sf -m 5 http://127.0.0.1:$PORT/health >/dev/null && \
       [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $GPUS)" ]; then
      rm -f "$PIDFILE"
      return 0
    fi
    sleep 5
  done
  echo "engine did not stop" >&2; return 1
}

curl -sf -m 5 "http://127.0.0.1:${SEARCH_PORT:-8300}/health" >/dev/null || {
  echo "retrieval_server not running on :${SEARCH_PORT:-8300}" >&2
  exit 1
}

arm_complete() {
  [ -s "$OUT/$ARM.jsonl" ] && [ -s "$OUT/metrics-$ARM-after.prom" ] || return 1
  "$PY" - "$OUT/$ARM.jsonl" "$N" <<'PY'
import json
import sys

seen = set()
try:
    with open(sys.argv[1], encoding='utf-8') as records:
        for line in records:
            row = json.loads(line)
            pid = row['program_id']
            if not isinstance(pid, str) or not pid or pid in seen or row['status'] != 'ok':
                sys.exit(1)
            if any(event['type'] == 'invalid' for event in row.get('events', [])):
                sys.exit(1)
            seen.add(pid)
    sys.exit(0 if len(seen) == int(sys.argv[2]) else 1)
except (OSError, ValueError, TypeError, KeyError):
    sys.exit(1)
PY
}

# Publish the completion marker only after a successful, nonempty metrics scrape.
capture_metrics() {
  local target=$1 tmp="$1.tmp.$$"
  if curl -sf -m 5 "http://127.0.0.1:$PORT/metrics" > "$tmp" && [ -s "$tmp" ] && mv -f "$tmp" "$target"; then
    return 0
  fi
  rm -f "$tmp"
  echo "[ANOMALY] ARM $ARM metrics unavailable for $target" >&2
  return 1
}

for ARM in "${ARMS[@]}"; do
  if [ -n "${DEADLINE_EPOCH:-}" ]; then
    NOW_EPOCH=$(date +%s)
    MARGIN_S=${DEADLINE_MARGIN_S:-2400}
    if [ "$NOW_EPOCH" -ge $((DEADLINE_EPOCH - MARGIN_S)) ]; then
      echo "[$(date -u +%FT%TZ)] DEADLINE approaching (now=$NOW_EPOCH, deadline=$DEADLINE_EPOCH) -- stopping cleanly before ARM $ARM"
      break
    fi
  fi
  if [ "${FORCE_RERUN:-0}" != 1 ] && arm_complete; then
    echo "[$(date -u +%FT%TZ)] ARM $ARM already complete -- skipping"
    continue
  fi
  rm -f "$OUT/$ARM.jsonl" "$OUT/metrics-$ARM-before.prom" "$OUT/metrics-$ARM-after.prom" "$OUT/metrics-$ARM-failed.prom" || { stop_engine; exit 1; }
  echo "[$(date -u +%FT%TZ)] ARM $ARM start"
  stop_engine || exit 1
  unset MARS_WINDOW_INIT AUTELLIX_DISPLACE AUTELLIX_Q0_S PR65283_CAP_TOKENS CONCUR_W_INIT THUNDER_CHECK_S THUNDER_HIGH_WM
  EXTRA=(); CLIENT=(); RULE=sprint2; MARGIN=2.0; BUDGET=0; PROTECT=0; ORDER=0; GOFF=0; CADN=8; CPOL=${CPU_POLICY:-}; V8=0
  V7RESID=0; V8RULE=${AIOLOS_V8_RULE:-horizon}; V8KV=0; KVDIAG=0; ALLW=0
  V8EST=km; V8NMIN=5; V8ALPHA=2.0; V8WIN=4096; V8REFIT=1.0; V8AGG=sum; V8UNITS=program; V8COLD=0; V8UNIFIED=0; V12CV=${AIOLOS_V12_CV:-0}; V12PHI=${AIOLOS_V12_E2_PHI:-1}; V12REN=${AIOLOS_V12_E2_RENEWAL:-1}; V12E3=${AIOLOS_V12_E3:-1}; V12AGG=${AIOLOS_V12_E1_AGG:-max}
  case $ARM in
    fcfs|vllm) ;;
    req_sjf) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8 --no-prog-id); ORDER=1; V8=1; ALLW=1; GOFF=1 ;;
    v8_ord|prog_sjf) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; GOFF=1 ;;
    v8|horizon) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon ;;
    v8_fix2) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max ;;
    v8_fix23) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8 --send-finished); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8COLD=1 ;;
    v12_unified) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8 --send-finished); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8COLD=0; V8UNIFIED=1 ;;
    v12_unified_cv1) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8 --send-finished); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8COLD=0; V8UNIFIED=1; V12CV=0 ;;
    v12_unified_slack) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8 --send-finished); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8COLD=0; V8UNIFIED=1; V12CV=1 ;;
    v12_unified_phi0) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8 --send-finished); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8COLD=0; V8UNIFIED=1; V12PHI=0 ;;
    v12_unified_noren) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8 --send-finished); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8COLD=0; V8UNIFIED=1; V12REN=0 ;;
    v12_unified_noe3) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8 --send-finished); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8COLD=0; V8UNIFIED=1; V12E3=0 ;;
    v12_unified_e1sum) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8 --send-finished); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8COLD=0; V8UNIFIED=1; V12AGG=sum ;;
    v8_wo1_mean) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8EST=flatmean ;;
    v8_wo1_smean) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8EST=mean ;;
    v8_wo2_req) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8UNITS=request ;;
    v8_wo3_nogate) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; GOFF=1 ;;
    v8_point) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8EST=point ;;
    v8_nocensor) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8EST=nocensor ;;
    v8_flatkm) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8EST=flatkm ;;
    v8_nmin*) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8NMIN=${ARM#v8_nmin} ;;
    v8_alpha*) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8ALPHA=${ARM#v8_alpha} ;;
    v8_win*) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8WIN=${ARM#v8_win} ;;
    v8_refit*) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8REFIT=${ARM#v8_refit} ;;
    v8_all) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; KVDIAG=1 ;;
    v8_budget) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; BUDGET=1 ;;
    v8_sprint2) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=sprint2 ;;
    req_gate_ord_resid) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8 --no-prog-id); ORDER=1; V8=1; ALLW=1; V8RULE=horizon ;;
    pr65283_n*) EXTRA=(--scheduler-cls baselines.Pr65283Scheduler --scheduling-policy priority); CLIENT=(--send-rank --rank-mode request --native-priority --native-priority-scale 1000); export PR65283_CAP_TOKENS=${ARM#pr65283_n} ;;
    cadence_n*) CADN=${ARM#cadence_n}; EXTRA=(--scheduler-cls baselines.CadenceScheduler) ;;
    autellix) EXTRA=(--scheduler-cls baselines.AutellixScheduler --scheduling-policy priority); CLIENT=(--send-rank --rank-mode id) ;;
    autellix_nopreempt) EXTRA=(--scheduler-cls baselines.AutellixScheduler --scheduling-policy priority); CLIENT=(--send-rank --rank-mode id); export AUTELLIX_DISPLACE=0 ;;
    mars_engine_only) EXTRA=(--scheduler-cls mars.MarsScheduler --scheduling-policy priority) ;;
    mars) EXTRA=(--scheduler-cls mars.MarsScheduler --scheduling-policy priority); CLIENT=(--mars-admission) ;;
    concur) CLIENT=(--concur-admission) ;;
    thunderagent) CLIENT=(--thunder-admission) ;;
    *) echo "unknown arm $ARM"; exit 1 ;;
  esac
  [ -n "${OFFLOAD:-}" ] && EXTRA+=(--kv-offloading-size "$OFFLOAD" --kv-offloading-backend native)
  PYTHONPATH=$CODE/engine_hook AIOLOS_STATS_EVERY_S=30 AIOLOS_GATE_RULE=$RULE AIOLOS_RANK_MARGIN=$MARGIN AIOLOS_PAUSE_BUDGET=$BUDGET AIOLOS_PROTECT_PROGRESS=$PROTECT AIOLOS_ORDER_WAITING=$ORDER AIOLOS_GATE_OFF=$GOFF AIOLOS_V8=$V8 AIOLOS_V8_RULE=$V8RULE AIOLOS_V8_KV=$V8KV AIOLOS_KV_DIAG=$KVDIAG AIOLOS_ALL_WAITING=$ALLW AIOLOS_V7_RESID=$V7RESID AIOLOS_CADENCE_N=$CADN AIOLOS_V8_ESTIMATOR=$V8EST AIOLOS_V8_N_MIN=$V8NMIN AIOLOS_V8_ALPHA=$V8ALPHA AIOLOS_V8_WINDOW=$V8WIN AIOLOS_V8_REFIT_S=$V8REFIT AIOLOS_V8_AGG=$V8AGG AIOLOS_V8_UNITS=$V8UNITS AIOLOS_V8_COLD=$V8COLD AIOLOS_V8_UNIFIED=$V8UNIFIED AIOLOS_V12_CV=$V12CV AIOLOS_V12_E2_PHI=$V12PHI AIOLOS_V12_E2_RENEWAL=$V12REN AIOLOS_V12_E3=$V12E3 AIOLOS_V12_E1_AGG=$V12AGG nohup $PY $VLLM "${BASE_ARGS[@]}" "${EXTRA[@]}" \
    > "$OUT/engine-$ARM.log" 2>&1 &
  ENGINE_PID=$!
  echo "$ENGINE_PID" > "$PIDFILE"
  for i in $(seq 1 120); do
    kill -0 "$ENGINE_PID" 2>/dev/null || break
    curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null && break
    sleep 5
  done
  if ! kill -0 "$ENGINE_PID" 2>/dev/null || ! curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null; then
    echo "engine $ARM failed to start" >&2
    tail -30 "$OUT/engine-$ARM.log"
    stop_engine; exit 1
  fi
  capture_metrics "$OUT/metrics-$ARM-before.prom" || { stop_engine; exit 1; }
  CLIENT_RC=0
  $PY $CODE/workloads/run_workload.py --workload "$WL" --model-max-len "$MLEN" --base-url http://127.0.0.1:$PORT --model $MNAME \
    --search-url "http://127.0.0.1:${SEARCH_PORT:-8300}" --questions $B/data/questions.jsonl --latency $CODE/search/latency_cdfs.json \
    --swebench-prompts $CODE/workloads/swebench_verified_prompts.jsonl \
    --n-programs "$N" --rate "$RATE" --ingest-share "$SHARE" --seed "$SEED" "${CLIENT[@]}" ${CLIENT_EXTRA:-} \
    --out "$OUT/$ARM.jsonl" > "$OUT/client-$ARM.log" 2>&1 || CLIENT_RC=$?
  if (( CLIENT_RC != 0 && CLIENT_RC != 2 )) || ! kill -0 "$ENGINE_PID" 2>/dev/null || \
     ! curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null; then
    echo "[$(date -u +%FT%TZ)] ARM $ARM aborted or unhealthy (client_rc=$CLIENT_RC) -- stopping permanently" >&2
    stop_engine; exit 1
  fi
  if (( CLIENT_RC == 2 )); then
    echo "[$(date -u +%FT%TZ)] [ANOMALY] ARM $ARM INCOMPLETE (rc=2)" >&2
    capture_metrics "$OUT/metrics-$ARM-failed.prom" || true
    continue
  fi
  capture_metrics "$OUT/metrics-$ARM-after.prom" || { stop_engine; exit 1; }
  echo "[$(date -u +%FT%TZ)] ARM $ARM done: $(tail -1 "$OUT/client-$ARM.log")"
done
stop_engine || exit 1
echo "[$(date -u +%FT%TZ)] AB $TAG COMPLETE"
