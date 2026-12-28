#!/usr/bin/env bash
# Kill-safe, process-tree auto-backoff v9 Real-GPU A/B runner for shared inspur (8x A800-SXM4-40GB NV8, /data3/lhy)
# Supports Large Dense (Llama-3.3-70B-Instruct TP8) & Large MoE (GLM-4.5-Air 106B-A12B TP8) + Qwen3-30B-A3B TP4.
# Includes ALL 8 main baselines + Option B + Module 4 estimator ablations (v8_point, v8_nocensor, v8_flatkm) + sensitivity.
#
# STRICT SHARED-HOST SAFETY GUARANTEES (even when another user shares the `inspur-02` account!):
#   1. Process-tree ownership tracking: tracks $ENGINE_PID and its descendants ONLY (never touches foreign GPU PIDs!).
#   2. Foreign GPU detection (pre-arm, during startup, and every 5s mid-arm): if ANY GPU compute PID on target GPUs
#      is NOT a descendant of our $ENGINE_PID -> immediately stop ONLY our engine/client and EXIT 99 permanently.
#   3. External kill detection (NO restart / NO renewal): if $ENGINE_PID dies, any TP worker disappears mid-run,
#      client crashes (rc other than 0/2), or /health fails -> clean ONLY our own PIDs and EXIT 97 permanently.
#   4. Signal trap (TERM/INT/HUP) -> stop ONLY our own PIDs and EXIT 96 permanently.
#   5. Optional STOP_WHEN_FILE_HAS="grep_pattern::filepath" -> cleanly stop BETWEEN arms (exit 95) once 70B staging finishes!
#
# Usage: MODEL=llama70b OFFLOAD=200 ab_gate_v9_a800.sh <tag> <workload> <n_programs> <rate> <seed> <ingest_share> <arms...>
set -uo pipefail
TAG=$1; WL=$2; N=$3; RATE=$4; SEED=$5; SHARE=$6; shift 6; ARMS=("$@")

LHY=/data3/lhy
B=$LHY/branching
PY=$LHY/triage/.venv/bin/python
VLLM=$LHY/triage/.venv/bin/vllm
CODE=${CODE:-$B/code_v9}
PORT=${PORT:-8000}
SEARCH_PORT=${SEARCH_PORT:-8300}
PIDFILE=$B/ab/engine-v9-a800-${PORT}.pid
OUT=$B/ab/$TAG
mkdir -p "$OUT"

MODEL=${MODEL:-llama70b}
GPU_UTIL=${GPU_UTIL:-0.88}
case $MODEL in
  llama70b)
    MPATH=$LHY/models/llama-3.3-70b-instruct
    MNAME=llama-3.3-70b-instruct
    TP=8
    MLEN=${MAXLEN:-65536}
    GPUS=${GPUS:-0,1,2,3,4,5,6,7}
    CAL=$B/ab/calibration_llama70b_a800.env
    export AIOLOS_STEP_PER_KVTOK_S=${AIOLOS_STEP_PER_KVTOK_S:-3.28e-8}; export AIOLOS_RESTORE_S_PER_TOK=${AIOLOS_RESTORE_S_PER_TOK:-2.05e-6}
    ;;
  glm45air)
    MPATH=$LHY/models/glm-4.5-air
    MNAME=glm-4.5-air
    TP=8
    MLEN=${MAXLEN:-65536}
    GPUS=${GPUS:-0,1,2,3,4,5,6,7}
    CAL=$B/ab/calibration_glm45air_a800.env
    export AIOLOS_STEP_PER_KVTOK_S=${AIOLOS_STEP_PER_KVTOK_S:-1.88e-8}; export AIOLOS_RESTORE_S_PER_TOK=${AIOLOS_RESTORE_S_PER_TOK:-1.18e-6}
    ;;
  qwen30b_tp4)
    MPATH=$LHY/models/qwen3-30b-a3b
    MNAME=qwen3-30b-a3b
    TP=4
    MLEN=${MAXLEN:-40960}
    GPUS=${GPUS:-0,1,2,3}
    CAL=$B/ab/calibration_qwen30b_tp4_a800.env
    export AIOLOS_STEP_PER_KVTOK_S=${AIOLOS_STEP_PER_KVTOK_S:-1.97e-8}; export AIOLOS_RESTORE_S_PER_TOK=${AIOLOS_RESTORE_S_PER_TOK:-1.23e-6}
    ;;
  *)
    echo "unknown MODEL $MODEL (expected: llama70b | glm45air | qwen30b_tp4)" >&2
    exit 1
    ;;
esac

export CUDA_VISIBLE_DEVICES=$GPUS
[ -d "$MPATH" ] || { echo "missing model dir $MPATH" >&2; exit 1; }
[ -f "$CAL" ] || { echo "missing calibration $CAL -- run MODEL=$MODEL $CODE/cluster/calibrate_a800.sh first" >&2; exit 1; }
source "$CAL"

export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  TOKENIZERS_PARALLELISM=false

BASE_ARGS=(serve "$MPATH" --served-model-name "$MNAME" --host 127.0.0.1 --port "$PORT"
  --dtype bfloat16 --tensor-parallel-size "$TP" --gpu-memory-utilization "$GPU_UTIL"
  --max-model-len "$MLEN" --max-num-seqs 64 --max-num-batched-tokens 8192
  --enable-prefix-caching --enable-prompt-tokens-details --seed 17)

ENGINE_PID=""
CLIENT_PID=""

is_descendant_of() {
  local cur="$1" root="$2" hop=0 pp
  [ -z "$root" ] && return 1
  while [ -n "$cur" ] && [ "$cur" -gt 1 ] 2>/dev/null && [ "$hop" -lt 12 ]; do
    [ "$cur" = "$root" ] && return 0
    pp=$(ps -o ppid= -p "$cur" 2>/dev/null | tr -d ' ' || true)
    [ -z "$pp" ] && return 1
    cur="$pp"
    hop=$((hop + 1))
  done
  return 1
}

list_target_gpu_pids() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$GPUS" 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$' | sort -u || true
}

has_foreign_gpu_process() {
  local pid
  for pid in $(list_target_gpu_pids); do
    if [ -z "${ENGINE_PID:-}" ]; then
      echo "[$(date -u +%FT%TZ)] BACKOFF: foreign GPU process pid=$pid detected while idle on GPUs=$GPUS" >&2
      return 0
    fi
    if ! is_descendant_of "$pid" "$ENGINE_PID"; then
      echo "[$(date -u +%FT%TZ)] BACKOFF: foreign GPU process pid=$pid (not under ENGINE_PID=$ENGINE_PID) on GPUs=$GPUS" >&2
      return 0
    fi
  done
  return 1
}

list_own_gpu_pids() {
  local pid
  [ -z "${ENGINE_PID:-}" ] && return 0
  for pid in $(list_target_gpu_pids); do
    if is_descendant_of "$pid" "$ENGINE_PID"; then
      echo "$pid"
    fi
  done
}

count_own_gpu_pids() {
  local pid cnt=0
  [ -z "${ENGINE_PID:-}" ] && { echo 0; return 0; }
  for pid in $(list_target_gpu_pids); do
    if is_descendant_of "$pid" "$ENGINE_PID"; then
      cnt=$((cnt + 1))
    fi
  done
  echo "$cnt"
}

kill_tree() {
  local root="$1" sig="${2:-TERM}" child
  [ -z "$root" ] && return 0
  for child in $(pgrep -P "$root" 2>/dev/null || true); do
    kill_tree "$child" "$sig"
  done
  kill "-$sig" "$root" 2>/dev/null || true
}

stop_own_engine() {
  local tracked_gpu_pids=""
  if [ -n "${ENGINE_PID:-}" ]; then
    tracked_gpu_pids=$(list_own_gpu_pids)
  fi
  if [ -n "${CLIENT_PID:-}" ] && kill -0 "$CLIENT_PID" 2>/dev/null; then
    kill_tree "$CLIENT_PID" TERM
  fi
  if [ -n "${ENGINE_PID:-}" ]; then
    kill_tree "$ENGINE_PID" TERM
  elif [ -f "$PIDFILE" ]; then
    local pf
    pf=$(cat "$PIDFILE" 2>/dev/null || true)
    if [ -n "$pf" ] && kill -0 "$pf" 2>/dev/null; then
      kill_tree "$pf" TERM
    fi
  fi
  local i still_alive p
  for i in $(seq 1 15); do
    still_alive=0
    if [ -n "${ENGINE_PID:-}" ] && kill -0 "$ENGINE_PID" 2>/dev/null; then
      still_alive=1
    fi
    for p in $tracked_gpu_pids; do
      if kill -0 "$p" 2>/dev/null; then
        still_alive=1
        break
      fi
    done
    if [ "$still_alive" -eq 0 ] && [ "$(count_own_gpu_pids)" -eq 0 ]; then
      rm -f "$PIDFILE"
      ENGINE_PID=""
      CLIENT_PID=""
      return 0
    fi
    sleep 3
  done
  # Force kill ONLY our own process tree and snapshotted own GPU PIDs (NEVER touches foreign PIDs!)
  [ -n "${CLIENT_PID:-}" ] && kill_tree "$CLIENT_PID" KILL
  [ -n "${ENGINE_PID:-}" ] && kill_tree "$ENGINE_PID" KILL
  for p in $tracked_gpu_pids; do
    kill -KILL "$p" 2>/dev/null || true
  done
  sleep 3
  rm -f "$PIDFILE"
  ENGINE_PID=""
  CLIENT_PID=""
  return 0
}

on_signal() {
  echo "[$(date -u +%FT%TZ)] SIGNAL received -- stopping own engine tree and exiting permanently (no restart)"
  stop_own_engine
  exit 96
}
trap on_signal TERM INT HUP

check_handover_ready() {
  if [ -n "${STOP_WHEN_FILE_HAS:-}" ]; then
    local pat="${STOP_WHEN_FILE_HAS%%::*}"
    local fp="${STOP_WHEN_FILE_HAS#*::}"
    if [ -f "$fp" ] && grep -q "$pat" "$fp" 2>/dev/null; then
      echo "[$(date -u +%FT%TZ)] HANDOVER trigger met ($pat in $fp) -- stopping cleanly between arms"
      return 0
    fi
  fi
  return 1
}

# Verify retrieval server is reachable before consuming any GPU time
curl -sf -m 5 "http://127.0.0.1:$SEARCH_PORT/health" >/dev/null || {
  echo "retrieval_server not running on :$SEARCH_PORT -- start $CODE/cluster/start_retrieval_a800.sh first" >&2
  exit 1
}

if has_foreign_gpu_process; then
  echo "[$(date -u +%FT%TZ)] SAFETY ABORT pre-start: target GPUs ($GPUS) in use -- exiting permanently" >&2
  exit 99
fi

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
  if check_handover_ready; then
    stop_own_engine
    exit 95
  fi
  if [ -n "${DEADLINE_EPOCH:-}" ]; then
    NOW_EPOCH=$(date +%s)
    MARGIN_S=${DEADLINE_MARGIN_S:-1800}
    if [ "$NOW_EPOCH" -ge $((DEADLINE_EPOCH - MARGIN_S)) ]; then
      echo "[$(date -u +%FT%TZ)] DEADLINE approaching -- exiting cleanly before ARM $ARM"
      stop_own_engine
      exit 98
    fi
  fi
  if has_foreign_gpu_process; then
    echo "[$(date -u +%FT%TZ)] BACKOFF pre-arm $ARM: foreign GPU process detected -- exiting permanently" >&2
    stop_own_engine
    exit 99
  fi
  if [ "${FORCE_RERUN:-0}" != 1 ] && arm_complete; then
    echo "[$(date -u +%FT%TZ)] ARM $ARM already complete -- skipping"
    continue
  fi
  rm -f "$OUT/$ARM.jsonl" "$OUT/metrics-$ARM-before.prom" "$OUT/metrics-$ARM-after.prom" "$OUT/metrics-$ARM-failed.prom" || { stop_own_engine; exit 97; }
  echo "[$(date -u +%FT%TZ)] ARM $ARM start (MODEL=$MODEL TP=$TP GPUS=$GPUS UTIL=$GPU_UTIL OFFLOAD=${OFFLOAD:-0})"
  stop_own_engine
  if has_foreign_gpu_process; then
    echo "[$(date -u +%FT%TZ)] BACKOFF post-stop: foreign GPU process detected -- exiting permanently" >&2
    exit 99
  fi

  unset MARS_WINDOW_INIT AUTELLIX_DISPLACE AUTELLIX_Q0_S PR65283_CAP_TOKENS CONCUR_W_INIT THUNDER_CHECK_S THUNDER_HIGH_WM
  EXTRA=(); CLIENT=(); RULE=sprint2; MARGIN=2.0; BUDGET=0; PROTECT=0; ORDER=0; GOFF=0; CADN=8; V8=0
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
    v8_all) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; KVDIAG=1 ;;
    v8_budget) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; BUDGET=1 ;;
    v8_sprint2) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=sprint2 ;;
    # Module 4 estimator ablations & sensitivity
    v8_point) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8EST=point ;;
    v8_nocensor) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8EST=nocensor ;;
    v8_flatkm) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8EST=flatkm ;;
    v8_nmin*) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8NMIN=${ARM#v8_nmin} ;;
    v8_alpha*) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8ALPHA=${ARM#v8_alpha} ;;
    v8_win*) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8WIN=${ARM#v8_win} ;;
    v8_refit*) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8REFIT=${ARM#v8_refit} ;;
    # Option B & published baselines
    req_gate_ord_resid) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8 --no-prog-id); ORDER=1; V8=1; ALLW=1; V8RULE=horizon ;;
    pr65283_n*) EXTRA=(--scheduler-cls baselines.Pr65283Scheduler --scheduling-policy priority); CLIENT=(--send-rank --rank-mode request --native-priority --native-priority-scale 1000); export PR65283_CAP_TOKENS=${ARM#pr65283_n} ;;
    cadence_n*) CADN=${ARM#cadence_n}; EXTRA=(--scheduler-cls baselines.CadenceScheduler) ;;
    autellix) EXTRA=(--scheduler-cls baselines.AutellixScheduler --scheduling-policy priority); CLIENT=(--send-rank --rank-mode id) ;;
    autellix_nopreempt) EXTRA=(--scheduler-cls baselines.AutellixScheduler --scheduling-policy priority); CLIENT=(--send-rank --rank-mode id); export AUTELLIX_DISPLACE=0 ;;
    mars_engine_only) EXTRA=(--scheduler-cls mars.MarsScheduler --scheduling-policy priority) ;;
    mars) EXTRA=(--scheduler-cls mars.MarsScheduler --scheduling-policy priority); CLIENT=(--mars-admission) ;;
    concur) CLIENT=(--concur-admission) ;;
    thunderagent) CLIENT=(--thunder-admission) ;;
    *) echo "unknown arm $ARM" >&2; exit 1 ;;
  esac

  [ -n "${OFFLOAD:-}" ] && EXTRA+=(--kv-offloading-size "$OFFLOAD" --kv-offloading-backend native)

  PYTHONPATH=$CODE/engine_hook \
    AIOLOS_STATS_EVERY_S=30 AIOLOS_GATE_RULE=$RULE AIOLOS_RANK_MARGIN=$MARGIN AIOLOS_PAUSE_BUDGET=$BUDGET \
    AIOLOS_PROTECT_PROGRESS=$PROTECT AIOLOS_ORDER_WAITING=$ORDER AIOLOS_GATE_OFF=$GOFF AIOLOS_V8=$V8 \
    AIOLOS_V8_RULE=$V8RULE AIOLOS_V8_KV=$V8KV AIOLOS_KV_DIAG=$KVDIAG AIOLOS_ALL_WAITING=$ALLW \
    AIOLOS_V7_RESID=$V7RESID AIOLOS_CADENCE_N=$CADN \
    AIOLOS_V8_ESTIMATOR=$V8EST AIOLOS_V8_N_MIN=$V8NMIN AIOLOS_V8_ALPHA=$V8ALPHA \
    AIOLOS_V8_WINDOW=$V8WIN AIOLOS_V8_REFIT_S=$V8REFIT AIOLOS_V8_AGG=$V8AGG AIOLOS_V8_UNITS=$V8UNITS AIOLOS_V8_COLD=$V8COLD AIOLOS_V8_UNIFIED=$V8UNIFIED AIOLOS_V12_CV=$V12CV AIOLOS_V12_E2_PHI=$V12PHI AIOLOS_V12_E2_RENEWAL=$V12REN AIOLOS_V12_E3=$V12E3 AIOLOS_V12_E1_AGG=$V12AGG \
    nohup "$PY" "$VLLM" "${BASE_ARGS[@]}" "${EXTRA[@]}" > "$OUT/engine-$ARM.log" 2>&1 &
  ENGINE_PID=$!
  echo "$ENGINE_PID" > "$PIDFILE"

  # Wait for readiness while watching for external kill / foreign GPU / deadline
  READY=0
  for _ in $(seq 1 180); do
    if [ -n "${DEADLINE_EPOCH:-}" ] && [ "$(date +%s)" -ge "$DEADLINE_EPOCH" ]; then
      echo "[$(date -u +%FT%TZ)] HARD DEADLINE during startup -- stopping permanently"
      stop_own_engine; exit 98
    fi
    if has_foreign_gpu_process; then
      echo "[$(date -u +%FT%TZ)] BACKOFF during startup: foreign GPU process detected -- stopping permanently"
      stop_own_engine; exit 99
    fi
    if ! kill -0 "$ENGINE_PID" 2>/dev/null; then
      echo "[$(date -u +%FT%TZ)] KILLED/DIED during startup (engine_pid=$ENGINE_PID) -- stopping permanently (no restart)"
      stop_own_engine; exit 97
    fi
    if curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null; then
      READY=1; break
    fi
    sleep 5
  done
  if [ "$READY" -ne 1 ]; then
    echo "[$(date -u +%FT%TZ)] engine $ARM failed to start -- stopping permanently (no restart)"
    tail -40 "$OUT/engine-$ARM.log"
    stop_own_engine; exit 97
  fi

  capture_metrics "$OUT/metrics-$ARM-before.prom" || { stop_own_engine; exit 97; }
  "$PY" "$CODE/workloads/run_workload.py" \
    --workload "$WL" --model-max-len "$MLEN" --base-url "http://127.0.0.1:$PORT" --model "$MNAME" \
    --search-url "http://127.0.0.1:$SEARCH_PORT" \
    --questions "$B/data/questions.jsonl" \
    --code-corpus "$B/data/code_corpus" \
    --latency "$CODE/search/latency_cdfs.json" \
    --swebench-prompts "$CODE/workloads/swebench_verified_prompts.jsonl" \
    --n-programs "$N" --rate "$RATE" --ingest-share "$SHARE" --seed "$SEED" \
    "${CLIENT[@]}" ${CLIENT_EXTRA:-} \
    --out "$OUT/$ARM.jsonl" > "$OUT/client-$ARM.log" 2>&1 &
  CLIENT_PID=$!

  # Continuous 5s sentinel while arm runs
  while kill -0 "$CLIENT_PID" 2>/dev/null; do
    if [ -n "${DEADLINE_EPOCH:-}" ] && [ "$(date +%s)" -ge "$DEADLINE_EPOCH" ]; then
      echo "[$(date -u +%FT%TZ)] HARD DEADLINE mid-arm $ARM -- stopping permanently"
      stop_own_engine; exit 98
    fi
    if has_foreign_gpu_process; then
      echo "[$(date -u +%FT%TZ)] BACKOFF mid-arm $ARM: foreign GPU process detected -- stopping permanently"
      stop_own_engine; exit 99
    fi
    if ! kill -0 "$ENGINE_PID" 2>/dev/null; then
      echo "[$(date -u +%FT%TZ)] ENGINE KILLED EXTERNALLY mid-arm $ARM -- stopping permanently (no restart)"
      stop_own_engine; exit 97
    fi
    if [ "$(count_own_gpu_pids)" -lt "$TP" ]; then
      sleep 2
      if [ "$(count_own_gpu_pids)" -lt "$TP" ]; then
        echo "[$(date -u +%FT%TZ)] TP WORKER KILLED EXTERNALLY mid-arm $ARM -- stopping permanently (no restart)"
        stop_own_engine; exit 97
      fi
    fi
    sleep 5
  done

  CLIENT_RC=0
  wait "$CLIENT_PID" || CLIENT_RC=$?
  CLIENT_PID=""
  if (( CLIENT_RC != 0 && CLIENT_RC != 2 )) || ! kill -0 "$ENGINE_PID" 2>/dev/null || \
     ! curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null; then
    echo "[$(date -u +%FT%TZ)] ARM $ARM aborted or unhealthy (client_rc=$CLIENT_RC) -- stopping permanently" >&2
    stop_own_engine; exit 97
  fi
  if (( CLIENT_RC == 2 )); then
    echo "[$(date -u +%FT%TZ)] [ANOMALY] ARM $ARM INCOMPLETE (rc=2)" >&2
    capture_metrics "$OUT/metrics-$ARM-failed.prom" || true
    continue
  fi
  capture_metrics "$OUT/metrics-$ARM-after.prom" || { stop_own_engine; exit 97; }
  echo "[$(date -u +%FT%TZ)] ARM $ARM done: $(tail -1 "$OUT/client-$ARM.log")"
done
stop_own_engine
echo "[$(date -u +%FT%TZ)] AB $TAG COMPLETE"
