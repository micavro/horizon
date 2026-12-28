#!/usr/bin/env bash
# Kill-safe, auto-backoff v9 Real-GPU A/B runner for asus01..asus04.
# Guarantees (STRICT PERMANENT HOST LOCKOUT UNTIL USER EXPLICITLY UNLOCKS):
#   0. Checks persistent lockout sentinel ($ASUS_LOCKFILE) before doing anything -> exit 94 if locked.
#   1. If ANY non-lhy / foreign GPU process appears on target GPUs -> write lockout sentinel, stop lhy engine & exit 99.
#   2. Engine/worker killed externally or unexpected death -> write lockout sentinel, stop lhy engine & exit 97 (no restart).
#   3. If TERM/INT/HUP signal received -> write lockout sentinel, trap stops lhy engine & exits 96 (NO restart).
#   4. Hard deadline cutoff (DEADLINE_EPOCH) enforced BOTH pre-arm (with margin) AND mid-arm every 5s -> exit 98.
# Usage: ab_gate_v9_backoff.sh <tag> <workload> <n_programs> <rate> <seed> <ingest_share> <arms...>
set -uo pipefail
TAG=$1; WL=$2; N=$3; RATE=$4; SEED=$5; SHARE=$6; shift 6; ARMS=("$@")
B=/home/lhy/branching; PY=/home/lhy/triage/.venv/bin/python; VLLM=/home/lhy/triage/.venv/bin/vllm
CODE=${CODE:-$B/code_v9}
PORT=${PORT:-8000}
PIDFILE=$B/ab/engine-v9-${PORT}.pid
OUT=$B/ab/$TAG; mkdir -p "$OUT"
LOCKFILE=${ASUS_LOCKFILE:-$B/ab/.ASUS_LOCKOUT_UNTIL_USER_UNLOCK}
if [ -f "$LOCKFILE" ]; then
  echo "[$(date -u +%FT%TZ)] HOST LOCKED OUT ($LOCKFILE): $(cat "$LOCKFILE" 2>/dev/null || true) -- refusing to run until user re-enables" >&2
  exit 94
fi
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

ENGINE_PID=""
CLIENT_PID=""

trip_lockout() {
  local reason="${1:-unknown}"
  mkdir -p "$(dirname "$LOCKFILE")"
  printf '%s host=%s tag=%s arm=%s gpus=%s reason=%s\n' \
    "$(date -u +%FT%TZ)" "$(hostname)" "${TAG:-?}" "${ARM:-pre}" "${GPUS:-?}" "$reason" > "$LOCKFILE"
  echo "[$(date -u +%FT%TZ)] PERMANENT LOCKOUT ENGAGED ($LOCKFILE): $reason -- host disabled until user notifies recovery" >&2
}

has_other_user_gpu() {
  local pid owner
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$GPUS" 2>/dev/null | tr -d ' '); do
    [ -z "$pid" ] && continue
    owner=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ' || true)
    if [ "$owner" != "lhy" ]; then
      echo "[$(date -u +%FT%TZ)] BACKOFF: detected foreign GPU process pid=$pid owner=${owner:-container/unknown} on GPUs=$GPUS" >&2
      return 0
    fi
  done
  return 1
}

list_lhy_gpu_pids() {
  local pid owner
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$GPUS" 2>/dev/null | tr -d ' '); do
    [ -z "$pid" ] && continue
    owner=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ' || true)
    if [ "$owner" = "lhy" ]; then
      echo "$pid"
    fi
  done
}

stop_lhy_engine() {
  if [ -n "${CLIENT_PID:-}" ] && kill -0 "$CLIENT_PID" 2>/dev/null; then
    kill -TERM "$CLIENT_PID" 2>/dev/null || true
  fi
  if [ -n "${ENGINE_PID:-}" ] && kill -0 "$ENGINE_PID" 2>/dev/null; then
    kill -TERM "$ENGINE_PID" 2>/dev/null || true
  fi
  if [ -f "$PIDFILE" ]; then
    local pf
    pf=$(cat "$PIDFILE" 2>/dev/null || true)
    if [ -n "$pf" ] && ps -u lhy -p "$pf" >/dev/null 2>&1; then
      kill -TERM "$pf" 2>/dev/null || true
    fi
  fi
  local i lhy_pids
  for i in $(seq 1 12); do
    lhy_pids=$(list_lhy_gpu_pids)
    if [ -z "$lhy_pids" ] && { [ -z "${ENGINE_PID:-}" ] || ! kill -0 "$ENGINE_PID" 2>/dev/null; }; then
      rm -f "$PIDFILE"
      ENGINE_PID=""
      CLIENT_PID=""
      return 0
    fi
    sleep 3
  done
  # Escalate ONLY on lhy-owned processes
  [ -n "${CLIENT_PID:-}" ] && kill -KILL "$CLIENT_PID" 2>/dev/null || true
  [ -n "${ENGINE_PID:-}" ] && kill -KILL "$ENGINE_PID" 2>/dev/null || true
  for pid in $(list_lhy_gpu_pids); do
    kill -KILL "$pid" 2>/dev/null || true
  done
  sleep 2
  rm -f "$PIDFILE"
  ENGINE_PID=""
  CLIENT_PID=""
  return 0
}

on_signal() {
  echo "[$(date -u +%FT%TZ)] SIGNAL received -- engaging permanent lockout, stopping lhy engine, exiting (no restart)"
  trip_lockout "external_signal"
  stop_lhy_engine
  exit 96
}
trap on_signal TERM INT HUP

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
  if [ -f "$LOCKFILE" ]; then
    echo "[$(date -u +%FT%TZ)] HOST LOCKED OUT pre-arm $ARM -- stopping permanently"
    stop_lhy_engine
    exit 94
  fi
  if has_other_user_gpu; then
    echo "[$(date -u +%FT%TZ)] BACKOFF pre-arm: other user on GPU -- stopping permanently"
    trip_lockout "foreign_gpu_pre_arm"
    stop_lhy_engine
    exit 99
  fi
  if [ -n "${DEADLINE_EPOCH:-}" ]; then
    NOW_EPOCH=$(date +%s)
    MARGIN_S=${DEADLINE_MARGIN_S:-1500}
    if [ "$NOW_EPOCH" -ge $((DEADLINE_EPOCH - MARGIN_S)) ]; then
      echo "[$(date -u +%FT%TZ)] DEADLINE approaching (now=$NOW_EPOCH, deadline=$DEADLINE_EPOCH, margin=$MARGIN_S) -- exiting cleanly before ARM $ARM"
      stop_lhy_engine
      exit 98
    fi
  fi
  if [ "${FORCE_RERUN:-0}" != 1 ] && arm_complete; then
    echo "[$(date -u +%FT%TZ)] ARM $ARM already complete -- skipping"
    continue
  fi
  rm -f "$OUT/$ARM.jsonl" "$OUT/metrics-$ARM-before.prom" "$OUT/metrics-$ARM-after.prom" "$OUT/metrics-$ARM-failed.prom" || { stop_lhy_engine; exit 97; }
  echo "[$(date -u +%FT%TZ)] ARM $ARM start"
  stop_lhy_engine
  if has_other_user_gpu; then
    echo "[$(date -u +%FT%TZ)] BACKOFF post-stop: other user on GPU -- stopping permanently"
    trip_lockout "foreign_gpu_post_stop"
    exit 99
  fi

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
  PYTHONPATH=$CODE/engine_hook AIOLOS_STATS_EVERY_S=30 AIOLOS_GATE_RULE=$RULE AIOLOS_RANK_MARGIN=$MARGIN AIOLOS_PAUSE_BUDGET=$BUDGET AIOLOS_PROTECT_PROGRESS=$PROTECT AIOLOS_ORDER_WAITING=$ORDER AIOLOS_GATE_OFF=$GOFF AIOLOS_V8=$V8 AIOLOS_V8_RULE=$V8RULE AIOLOS_V8_KV=$V8KV AIOLOS_KV_DIAG=$KVDIAG AIOLOS_ALL_WAITING=$ALLW AIOLOS_V7_RESID=$V7RESID AIOLOS_CADENCE_N=$CADN \
    AIOLOS_V8_ESTIMATOR=$V8EST AIOLOS_V8_N_MIN=$V8NMIN AIOLOS_V8_ALPHA=$V8ALPHA AIOLOS_V8_WINDOW=$V8WIN AIOLOS_V8_REFIT_S=$V8REFIT AIOLOS_V8_AGG=$V8AGG AIOLOS_V8_UNITS=$V8UNITS AIOLOS_V8_COLD=$V8COLD AIOLOS_V8_UNIFIED=$V8UNIFIED AIOLOS_V12_CV=$V12CV AIOLOS_V12_E2_PHI=$V12PHI AIOLOS_V12_E2_RENEWAL=$V12REN AIOLOS_V12_E3=$V12E3 AIOLOS_V12_E1_AGG=$V12AGG nohup $PY $VLLM "${BASE_ARGS[@]}" "${EXTRA[@]}" \
    > "$OUT/engine-$ARM.log" 2>&1 &
  ENGINE_PID=$!
  echo "$ENGINE_PID" > "$PIDFILE"

  # Wait for engine readiness while continuously watching for kill / other user / deadline
  READY=0
  for i in $(seq 1 120); do
    if [ -n "${DEADLINE_EPOCH:-}" ] && [ "$(date +%s)" -ge "$DEADLINE_EPOCH" ]; then
      echo "[$(date -u +%FT%TZ)] HARD DEADLINE during startup -- stopping permanently"
      stop_lhy_engine; exit 98
    fi
    if [ -f "$LOCKFILE" ]; then
      echo "[$(date -u +%FT%TZ)] HOST LOCKED OUT during startup -- stopping permanently"
      stop_lhy_engine; exit 94
    fi
    if has_other_user_gpu; then
      echo "[$(date -u +%FT%TZ)] BACKOFF during startup: other user on GPU -- stopping permanently"
      trip_lockout "foreign_gpu_startup"
      stop_lhy_engine; exit 99
    fi
    if ! kill -0 "$ENGINE_PID" 2>/dev/null; then
      echo "[$(date -u +%FT%TZ)] KILLED/DIED during startup (engine_pid=$ENGINE_PID) -- stopping permanently (no restart)"
      trip_lockout "engine_killed_during_startup"
      stop_lhy_engine; exit 97
    fi
    if curl -sf -m 5 http://127.0.0.1:$PORT/health >/dev/null; then
      READY=1; break
    fi
    sleep 5
  done
  if [ "$READY" -ne 1 ]; then
    echo "[$(date -u +%FT%TZ)] engine $ARM failed to start -- stopping permanently (no restart)"
    tail -30 "$OUT/engine-$ARM.log"
    stop_lhy_engine; exit 97
  fi

  capture_metrics "$OUT/metrics-$ARM-before.prom" || { stop_lhy_engine; exit 97; }
  $PY $CODE/workloads/run_workload.py --workload "$WL" --model-max-len "$MLEN" --base-url http://127.0.0.1:$PORT --model $MNAME \
    --search-url "http://127.0.0.1:${SEARCH_PORT:-8300}" --questions $B/data/questions.jsonl --code-corpus $B/data/code_corpus --latency $CODE/search/latency_cdfs.json \
    --swebench-prompts $CODE/workloads/swebench_verified_prompts.jsonl \
    --n-programs "$N" --rate "$RATE" --ingest-share "$SHARE" --seed "$SEED" "${CLIENT[@]}" ${CLIENT_EXTRA:-} \
    --out "$OUT/$ARM.jsonl" > "$OUT/client-$ARM.log" 2>&1 &
  CLIENT_PID=$!

  # Poll every 5s while workload runs: enforce hard deadline, non-lhy GPU backoff, and external kill detection
  while kill -0 "$CLIENT_PID" 2>/dev/null; do
    if [ -n "${DEADLINE_EPOCH:-}" ] && [ "$(date +%s)" -ge "$DEADLINE_EPOCH" ]; then
      echo "[$(date -u +%FT%TZ)] HARD DEADLINE reached mid-arm $ARM -- stopping cleanly and exiting permanently"
      stop_lhy_engine; exit 98
    fi
    if [ -f "$LOCKFILE" ]; then
      echo "[$(date -u +%FT%TZ)] HOST LOCKED OUT mid-arm $ARM -- stopping permanently"
      stop_lhy_engine; exit 94
    fi
    if has_other_user_gpu; then
      echo "[$(date -u +%FT%TZ)] BACKOFF mid-arm $ARM: other user on GPU -- stopping permanently"
      trip_lockout "foreign_gpu_mid_arm"
      stop_lhy_engine; exit 99
    fi
    if ! kill -0 "$ENGINE_PID" 2>/dev/null || [ -z "$(list_lhy_gpu_pids)" ]; then
      echo "[$(date -u +%FT%TZ)] ENGINE/WORKERS KILLED EXTERNALLY mid-arm $ARM -- stopping permanently (no restart)"
      trip_lockout "engine_killed_externally_mid_arm"
      stop_lhy_engine; exit 97
    fi
    sleep 5
  done

  CLIENT_RC=0
  wait "$CLIENT_PID" || CLIENT_RC=$?
  CLIENT_PID=""
  if (( CLIENT_RC != 0 && CLIENT_RC != 2 )) || ! kill -0 "$ENGINE_PID" 2>/dev/null || \
     ! curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null; then
    echo "[$(date -u +%FT%TZ)] ARM $ARM aborted or unhealthy (client_rc=$CLIENT_RC) -- stopping permanently" >&2
    if ! kill -0 "$ENGINE_PID" 2>/dev/null || [ -z "$(list_lhy_gpu_pids)" ] || (( CLIENT_RC >= 128 )); then
      trip_lockout "aborted_or_killed_rc_${CLIENT_RC}"
    fi
    stop_lhy_engine; exit 97
  fi
  if (( CLIENT_RC == 2 )); then
    echo "[$(date -u +%FT%TZ)] [ANOMALY] ARM $ARM INCOMPLETE (rc=2)" >&2
    capture_metrics "$OUT/metrics-$ARM-failed.prom" || true
    continue
  fi
  capture_metrics "$OUT/metrics-$ARM-after.prom" || { stop_lhy_engine; exit 97; }
  echo "[$(date -u +%FT%TZ)] ARM $ARM done: $(tail -1 "$OUT/client-$ARM.log")"
done
stop_lhy_engine
echo "[$(date -u +%FT%TZ)] AB $TAG COMPLETE"
