#!/usr/bin/env bash
# Multi-replica A/B runner for one GPU pool of the shared inspur node (8x A800-SXM4-40GB NV8, /data3/lhy).
# Per arm: R fresh vLLM engines on this pool's GPUs -> router/replica_router.py -> run_workload.py --router-headers.
#
# Usage:
#   MODEL=llama8b R=4 GPUS=0,1,2,3 BASE_PORT=8000 ROUTER_PORT=8100 SEARCH_PORT=8300 OFFLOAD=50 \
#     ab_multi_a800.sh <tag> <workload> <n_programs> <rate> <seed> <ingest_share> <router+engine arms...>
#   arms: <router>+<engine>, router in {rr,jsq,sticky,cache_aware,autellix_mr,thunder_mr,horizon_mr,horizon_mr_u},
#         engine = any engine arm of ab_gate_v9_a800.sh (fcfs, v8, v8_sprint2, autellix_nopreempt, ...).
#         e.g. horizon_mr+v8 cache_aware+fcfs cache_aware+v8 horizon_mr+fcfs autellix_mr+autellix_nopreempt
#         v12: horizon_mr_u+v12_unified horizon_mr_u+v8_fix2 horizon_mr_u+fcfs
#
# Plug-in points (no edit of this file needed for engine-side changes):
#   HORIZON_EXTRA_ENV="AIOLOS_FOO=1 AIOLOS_BAR=x"  extra engine env, applied AFTER the arm table (overrides it)
#   ENGINE_EXTRA_ARGS="--flag v"                   appended to every `vllm serve`
#   CLIENT_EXTRA="--lock-trajectory ..."           appended to run_workload.py
#   ROUTER_EXTRA="--poll-s 0.5"                    appended to replica_router.py
#   ROUTER_DISCIPLINE=srpt|fcfs                    override the discipline derived from the engine arm
#   CODE (default $B/code_v10), DEADLINE_EPOCH / DEADLINE_MARGIN_S, FORCE_RERUN=1
#
# Shared-host safety (pool-scoped; the sibling pool on the other GPUs is never touched or flagged):
#   - only GPUs in $GPUS are inspected; a compute PID there that does not descend from one of OUR R engine PIDs is
#     foreign -> stop ONLY our processes, exit 99 (pre-arm, during startup, every 5 s mid-arm);
#   - an engine, a TP worker, the router or the client dying unexpectedly -> stop ours, exit 97 (no restart);
#   - TERM/INT/HUP -> stop ours, exit 96; deadline -> exit 98. Foreign processes are never signalled.
set -uo pipefail
TAG=$1; WL=$2; N=$3; RATE=$4; SEED=$5; SHARE=$6; shift 6; ARMS=("$@")

LHY=${LHY:-/data3/lhy}
B=$LHY/branching
PY=${PY:-$LHY/triage/.venv/bin/python}
VLLM=${VLLM:-$LHY/triage/.venv/bin/vllm}
CODE=${CODE:-$B/code_v10}
R=${R:-4}
BASE_PORT=${BASE_PORT:-8000}
ROUTER_PORT=${ROUTER_PORT:-8100}
SEARCH_PORT=${SEARCH_PORT:-8300}
GPU_UTIL=${GPU_UTIL:-0.88}
OUT=$B/ab/$TAG
mkdir -p "$OUT"
PIDDIR=$B/ab/mr-pids-$BASE_PORT
mkdir -p "$PIDDIR"

MODEL=${MODEL:-llama8b}
case $MODEL in
  llama8b)
    MPATH=$LHY/models/llama-3.1-8b-instruct; MNAME=llama-3.1-8b-instruct; TP=1; MLEN=${MAXLEN:-131072}
    CAL=$B/ab/calibration_llama8b_a800.env
    KV_BYTES_PER_TOK_GPU=131072            # 32 layers x 8 KV heads x 128 x 2 (K,V) x 2 B
    export AIOLOS_STEP_PER_KVTOK_S=${AIOLOS_STEP_PER_KVTOK_S:-1.05e-7}   # 131072 B / (0.8 x 1.555 TB/s)
    ;;
  qwen30b_tp2)
    MPATH=$LHY/models/qwen3-30b-a3b; MNAME=qwen3-30b-a3b; TP=2; MLEN=${MAXLEN:-40960}
    CAL=$B/ab/calibration_qwen30b_tp2_a800.env
    KV_BYTES_PER_TOK_GPU=49152             # 48 layers x 2 of 4 KV heads x 128 x 2 x 2 B
    export AIOLOS_STEP_PER_KVTOK_S=${AIOLOS_STEP_PER_KVTOK_S:-3.9e-8}
    ;;
  qwen30b_tp4)
    MPATH=$LHY/models/qwen3-30b-a3b; MNAME=qwen3-30b-a3b; TP=4; MLEN=${MAXLEN:-40960}
    CAL=$B/ab/calibration_qwen30b_tp4_a800.env
    KV_BYTES_PER_TOK_GPU=24576
    export AIOLOS_STEP_PER_KVTOK_S=${AIOLOS_STEP_PER_KVTOK_S:-1.97e-8}
    ;;
  *) echo "unknown MODEL $MODEL (llama8b | qwen30b_tp2 | qwen30b_tp4)" >&2; exit 1 ;;
esac

IFS=',' read -r -a GPU_LIST <<< "${GPUS:?set GPUS, e.g. 0,1,2,3}"
if [ "${#GPU_LIST[@]}" -ne $((R * TP)) ]; then
  echo "GPUS has ${#GPU_LIST[@]} devices but R=$R x TP=$TP needs $((R * TP))" >&2; exit 1
fi
GROUPS_=()
for ((i = 0; i < R; i++)); do
  g=""
  for ((j = 0; j < TP; j++)); do g="${g:+$g,}${GPU_LIST[$((i * TP + j))]}"; done
  GROUPS_+=("$g")
done
BACKENDS=""
for ((i = 0; i < R; i++)); do BACKENDS="${BACKENDS:+$BACKENDS,}http://127.0.0.1:$((BASE_PORT + i))"; done

[ -d "$MPATH" ] || { echo "missing model dir $MPATH" >&2; exit 1; }
[ -f "$CAL" ] || { echo "missing calibration $CAL -- run MODEL=$MODEL cluster/calibrate_a800.sh first" >&2; exit 1; }
source "$CAL"
[ -f "$CODE/router/replica_router.py" ] || { echo "missing $CODE/router/replica_router.py" >&2; exit 1; }
# Restore cost of an evicted warm token: PCIe reload with a CPU tier (~20 GB/s effective per GPU), else recompute.
if [ -n "${OFFLOAD:-}" ] && [ "${OFFLOAD:-0}" != 0 ]; then
  RESTORE_S=$("$PY" -c "print($KV_BYTES_PER_TOK_GPU / 2.0e10)")
else
  RESTORE_S=""
fi

export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  TOKENIZERS_PARALLELISM=false TMPDIR="$LHY/tmp" XDG_CACHE_HOME="$LHY/.cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"

ENGINE_PIDS=()
ROUTER_PID=""
CLIENT_PID=""

is_descendant_of() {
  local cur="$1" root="$2" hop=0 pp
  [ -z "$root" ] && return 1
  while [ -n "$cur" ] && [ "$cur" -gt 1 ] 2>/dev/null && [ "$hop" -lt 12 ]; do
    [ "$cur" = "$root" ] && return 0
    pp=$(ps -o ppid= -p "$cur" 2>/dev/null | tr -d ' ' || true)
    [ -z "$pp" ] && return 1
    cur="$pp"; hop=$((hop + 1))
  done
  return 1
}

gpu_pids() {   # compute PIDs on the given comma-separated GPUs (default: the whole pool)
  nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "${1:-$GPUS}" 2>/dev/null | tr -d ' ' \
    | grep -E '^[0-9]+$' | sort -u || true
}

owner_of() {   # index of our engine that owns pid, or empty
  local pid="$1" i
  for i in "${!ENGINE_PIDS[@]}"; do
    if is_descendant_of "$pid" "${ENGINE_PIDS[$i]}"; then echo "$i"; return 0; fi
  done
  return 1
}

has_foreign_gpu_process() {
  local pid
  for pid in $(gpu_pids); do
    if ! owner_of "$pid" >/dev/null; then
      echo "[$(date -u +%FT%TZ)] BACKOFF: foreign GPU process pid=$pid on pool GPUs=$GPUS" >&2
      return 0
    fi
  done
  return 1
}

own_gpu_pids() {
  local pid
  for pid in $(gpu_pids); do owner_of "$pid" >/dev/null && echo "$pid"; done
}

engine_gpu_count() {   # GPU processes descending from engine i
  local i="$1" pid cnt=0
  for pid in $(gpu_pids "${GROUPS_[$i]}"); do
    is_descendant_of "$pid" "${ENGINE_PIDS[$i]}" && cnt=$((cnt + 1))
  done
  echo "$cnt"
}

kill_tree() {
  local root="$1" sig="${2:-TERM}" child
  [ -z "$root" ] && return 0
  for child in $(pgrep -P "$root" 2>/dev/null || true); do kill_tree "$child" "$sig"; done
  kill "-$sig" "$root" 2>/dev/null || true
}

stop_own() {
  local tracked p i alive
  tracked=$(own_gpu_pids)
  [ -n "$CLIENT_PID" ] && kill -0 "$CLIENT_PID" 2>/dev/null && kill_tree "$CLIENT_PID" TERM
  [ -n "$ROUTER_PID" ] && kill -0 "$ROUTER_PID" 2>/dev/null && kill_tree "$ROUTER_PID" TERM
  for p in "${ENGINE_PIDS[@]}"; do kill_tree "$p" TERM; done
  for i in $(seq 1 20); do
    alive=0
    for p in "${ENGINE_PIDS[@]}" $ROUTER_PID $tracked; do kill -0 "$p" 2>/dev/null && { alive=1; break; }; done
    [ "$alive" -eq 0 ] && break
    sleep 3
  done
  if [ "$alive" -ne 0 ]; then     # force-kill ONLY our trees and our snapshotted GPU PIDs
    [ -n "$CLIENT_PID" ] && kill_tree "$CLIENT_PID" KILL
    [ -n "$ROUTER_PID" ] && kill_tree "$ROUTER_PID" KILL
    for p in "${ENGINE_PIDS[@]}"; do kill_tree "$p" KILL; done
    for p in $tracked; do kill -KILL "$p" 2>/dev/null || true; done
    sleep 3
  fi
  rm -f "$PIDDIR"/*.pid
  ENGINE_PIDS=(); ROUTER_PID=""; CLIENT_PID=""
}

on_signal() {
  echo "[$(date -u +%FT%TZ)] SIGNAL -- stopping own engines/router/client, exiting permanently"
  stop_own; exit 96
}
trap on_signal TERM INT HUP

past_deadline() {
  [ -n "${DEADLINE_EPOCH:-}" ] && [ "$(date +%s)" -ge "$1" ]
}

curl -sf -m 5 "http://127.0.0.1:$SEARCH_PORT/health" >/dev/null || {
  echo "retrieval_server not running on :$SEARCH_PORT -- SEARCH_PORT=$SEARCH_PORT $CODE/cluster/start_retrieval_a800.sh" >&2
  exit 1
}
if curl -s -m 2 -o /dev/null "http://127.0.0.1:$ROUTER_PORT/health"; then
  echo "port $ROUTER_PORT already in use -- refusing to start" >&2; exit 1
fi
if has_foreign_gpu_process; then
  echo "[$(date -u +%FT%TZ)] SAFETY ABORT pre-start: pool GPUs ($GPUS) in use" >&2; exit 99
fi

arm_complete() {
  local i
  [ -s "$OUT/$ARM.jsonl" ] && [ -s "$OUT/metrics-$ARM-after.prom" ] || return 1
  for ((i = 0; i < R; i++)); do [ -s "$OUT/metrics-$ARM-r$i-after.prom" ] || return 1; done
  "$PY" - "$OUT/$ARM.jsonl" "$N" "$OUT/router-stats-$ARM.json" <<'PY'
import json
import sys
seen = set()
try:
    json.load(open(sys.argv[3], encoding='utf-8'))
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

capture_all() {   # $1 = before|after|failed ; per-replica scrape + merged file (written last = marker)
  local phase=$1 i tmp files=()
  for ((i = 0; i < R; i++)); do
    tmp="$OUT/metrics-$ARM-r$i-$phase.prom.tmp.$$"
    if curl -sf -m 5 "http://127.0.0.1:$((BASE_PORT + i))/metrics" > "$tmp" && [ -s "$tmp" ]; then
      mv -f "$tmp" "$OUT/metrics-$ARM-r$i-$phase.prom"
      files+=("$OUT/metrics-$ARM-r$i-$phase.prom")
    else
      rm -f "$tmp"; echo "[ANOMALY] ARM $ARM replica $i metrics unavailable ($phase)" >&2; return 1
    fi
  done
  "$PY" "$CODE/analysis/mr_report.py" merge --out "$OUT/metrics-$ARM-$phase.prom" "${files[@]}" || return 1
}

INCOMPLETE=0
for ARM in "${ARMS[@]}"; do
  case $ARM in *+*) ;; *) echo "arm '$ARM' must be <router>+<engine>" >&2; exit 1 ;; esac
  RPOL=${ARM%%+*}; EARM=${ARM#*+}
  if [ -n "${DEADLINE_EPOCH:-}" ] && past_deadline $((DEADLINE_EPOCH - ${DEADLINE_MARGIN_S:-1800})); then
    echo "[$(date -u +%FT%TZ)] DEADLINE approaching -- exiting cleanly before ARM $ARM"; stop_own; exit 98
  fi
  if has_foreign_gpu_process; then stop_own; exit 99; fi
  if [ "${FORCE_RERUN:-0}" != 1 ] && arm_complete; then
    echo "[$(date -u +%FT%TZ)] ARM $ARM already complete -- skipping"; continue
  fi
  rm -f "$OUT/$ARM.jsonl" "$OUT"/metrics-"$ARM"-*.prom "$OUT/router-$ARM.jsonl" "$OUT/router-stats-$ARM.json"
  stop_own
  if has_foreign_gpu_process; then exit 99; fi

  # ---- engine arm table (same semantics as ab_gate_v9_a800.sh) ----
  unset MARS_WINDOW_INIT AUTELLIX_DISPLACE AUTELLIX_Q0_S PR65283_CAP_TOKENS CONCUR_W_INIT THUNDER_CHECK_S THUNDER_HIGH_WM
  EXTRA=(); CLIENT=(); RULE=sprint2; MARGIN=2.0; BUDGET=0; PROTECT=0; ORDER=0; GOFF=0; CADN=8; V8=0
  V7RESID=0; V8RULE=${AIOLOS_V8_RULE:-horizon}; V8KV=0; KVDIAG=0; ALLW=0
  V8EST=km; V8NMIN=5; V8ALPHA=2.0; V8WIN=4096; V8REFIT=1.0; V8AGG=sum; V8UNITS=program; V8COLD=0; V8UNIFIED=0; V12CV=${AIOLOS_V12_CV:-0}; V12PHI=${AIOLOS_V12_E2_PHI:-1}; V12REN=${AIOLOS_V12_E2_RENEWAL:-1}; V12E3=${AIOLOS_V12_E3:-1}; V12AGG=${AIOLOS_V12_E1_AGG:-max}
  PGS=(--scheduler-cls prio_gate.PrioGateScheduler)
  case $EARM in
    fcfs|vllm) ;;
    req_sjf) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8 --no-prog-id); ORDER=1; V8=1; ALLW=1; GOFF=1 ;;
    v8_ord|prog_sjf) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; GOFF=1 ;;
    v8|horizon) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon ;;
    v8_fix2) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max ;;
    v8_fix23) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8 --send-finished); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8COLD=1 ;;
    v12_unified) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8 --send-finished); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8COLD=0; V8UNIFIED=1 ;;
    v12_unified_cv1) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8 --send-finished); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8COLD=0; V8UNIFIED=1; V12CV=0 ;;
    v12_unified_slack) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8 --send-finished); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8COLD=0; V8UNIFIED=1; V12CV=1 ;;
    v12_unified_phi0) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8 --send-finished); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8COLD=0; V8UNIFIED=1; V12PHI=0 ;;
    v12_unified_noren) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8 --send-finished); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8COLD=0; V8UNIFIED=1; V12REN=0 ;;
    v12_unified_noe3) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8 --send-finished); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8COLD=0; V8UNIFIED=1; V12E3=0 ;;
    v12_unified_e1sum) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8 --send-finished); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8COLD=0; V8UNIFIED=1; V12AGG=sum ;;
    v8_wo1_mean) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8EST=flatmean ;;
    v8_wo1_smean) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8EST=mean ;;
    v8_wo2_req) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; V8UNITS=request ;;
    v8_wo3_nogate) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8AGG=max; GOFF=1 ;;
    v8_all) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; KVDIAG=1 ;;
    v8_budget) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; BUDGET=1 ;;
    v8_sprint2) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=sprint2 ;;
    v8_point) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8EST=point ;;
    v8_nocensor) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8EST=nocensor ;;
    v8_flatkm) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8EST=flatkm ;;
    req_gate_ord_resid) EXTRA=("${PGS[@]}"); CLIENT=(--send-rank --rank-mode v8 --no-prog-id); ORDER=1; V8=1; ALLW=1; V8RULE=horizon ;;
    pr65283_n*) EXTRA=(--scheduler-cls baselines.Pr65283Scheduler --scheduling-policy priority)
                CLIENT=(--send-rank --rank-mode request --native-priority --native-priority-scale 1000)
                export PR65283_CAP_TOKENS=${EARM#pr65283_n} ;;
    cadence_n*) CADN=${EARM#cadence_n}; EXTRA=(--scheduler-cls baselines.CadenceScheduler) ;;
    autellix) EXTRA=(--scheduler-cls baselines.AutellixScheduler --scheduling-policy priority); CLIENT=(--send-rank --rank-mode id) ;;
    autellix_nopreempt) EXTRA=(--scheduler-cls baselines.AutellixScheduler --scheduling-policy priority)
                        CLIENT=(--send-rank --rank-mode id); export AUTELLIX_DISPLACE=0 ;;
    mars_engine_only) EXTRA=(--scheduler-cls mars.MarsScheduler --scheduling-policy priority) ;;
    *) echo "unknown engine arm '$EARM' (client-side admission arms mars/concur/thunderagent are single-backend; use thunder_mr)" >&2
       exit 1 ;;
  esac
  [ -n "${OFFLOAD:-}" ] && [ "${OFFLOAD:-0}" != 0 ] && EXTRA+=(--kv-offloading-size "$OFFLOAD" --kv-offloading-backend native)
  # v12 router (horizon_mr_u) learns final program footprints from finish notices, which ride on vllm_xargs:
  # make sure the client sends them (engines that do not read them ignore extra_args; v8 / fcfs behaviour unchanged)
  if [ "$RPOL" = horizon_mr_u ]; then
    case " ${CLIENT[*]} " in *" --send-rank "*) ;; *) CLIENT+=(--send-rank --rank-mode v8) ;; esac
    case " ${CLIENT[*]} " in *" --send-finished "*) ;; *) CLIENT+=(--send-finished) ;; esac
  fi
  # shellcheck disable=SC2206
  [ -n "${ENGINE_EXTRA_ARGS:-}" ] && EXTRA+=($ENGINE_EXTRA_ARGS)
  if [ -n "${ROUTER_DISCIPLINE:-}" ]; then DISC=$ROUTER_DISCIPLINE
  elif [ "$V8" = 1 ] && [ "$ORDER" = 1 ]; then DISC=srpt
  else DISC=fcfs
  fi
  ENGINE_ENV=(PYTHONPATH="$CODE/engine_hook"
    AIOLOS_STATS_EVERY_S=30 AIOLOS_GATE_RULE=$RULE AIOLOS_RANK_MARGIN=$MARGIN AIOLOS_PAUSE_BUDGET=$BUDGET
    AIOLOS_PROTECT_PROGRESS=$PROTECT AIOLOS_ORDER_WAITING=$ORDER AIOLOS_GATE_OFF=$GOFF AIOLOS_V8=$V8
    AIOLOS_V8_RULE=$V8RULE AIOLOS_V8_KV=$V8KV AIOLOS_KV_DIAG=$KVDIAG AIOLOS_ALL_WAITING=$ALLW
    AIOLOS_V7_RESID=$V7RESID AIOLOS_CADENCE_N=$CADN AIOLOS_V8_ESTIMATOR=$V8EST AIOLOS_V8_N_MIN=$V8NMIN
    AIOLOS_V8_ALPHA=$V8ALPHA AIOLOS_V8_WINDOW=$V8WIN AIOLOS_V8_REFIT_S=$V8REFIT AIOLOS_V8_AGG=$V8AGG AIOLOS_V8_UNITS=$V8UNITS AIOLOS_V8_COLD=$V8COLD
    AIOLOS_V8_UNIFIED=$V8UNIFIED AIOLOS_V12_CV=$V12CV AIOLOS_V12_E2_PHI=$V12PHI AIOLOS_V12_E2_RENEWAL=$V12REN AIOLOS_V12_E3=$V12E3 AIOLOS_V12_E1_AGG=$V12AGG)
  [ -n "$RESTORE_S" ] && ENGINE_ENV+=(AIOLOS_RESTORE_S_PER_TOK="$RESTORE_S")
  # shellcheck disable=SC2206
  [ -n "${HORIZON_EXTRA_ENV:-}" ] && ENGINE_ENV+=($HORIZON_EXTRA_ENV)

  echo "[$(date -u +%FT%TZ)] ARM $ARM start (MODEL=$MODEL R=$R TP=$TP GPUS=$GPUS router=$RPOL/$DISC engine=$EARM OFFLOAD=${OFFLOAD:-0})"
  {
    echo "arm=$ARM router=$RPOL discipline=$DISC engine=$EARM model=$MODEL R=$R TP=$TP gpus=$GPUS groups=${GROUPS_[*]}"
    echo "engine_env=${ENGINE_ENV[*]}"; echo "engine_args=${EXTRA[*]}"; echo "client=${CLIENT[*]} ${CLIENT_EXTRA:-}"
    echo "router_extra=${ROUTER_EXTRA:-} restore_s=${RESTORE_S:-recompute} code=$CODE"
  } > "$OUT/manifest-$ARM.txt"

  for ((i = 0; i < R; i++)); do
    RCACHE="$LHY/.cache/mr_${BASE_PORT}_r${i}"
    mkdir -p "$RCACHE/vllm" "$RCACHE/triton" "$RCACHE/inductor"
    CUDA_VISIBLE_DEVICES=${GROUPS_[$i]} env "${ENGINE_ENV[@]}" \
      VLLM_CACHE_ROOT="$RCACHE/vllm" TRITON_CACHE_DIR="$RCACHE/triton" TORCHINDUCTOR_CACHE_DIR="$RCACHE/inductor" \
      nohup "$PY" "$VLLM" serve "$MPATH" \
      --served-model-name "$MNAME" --host 127.0.0.1 --port $((BASE_PORT + i)) --dtype bfloat16 \
      --tensor-parallel-size "$TP" --gpu-memory-utilization "$GPU_UTIL" --max-model-len "$MLEN" \
      --max-num-seqs 64 --max-num-batched-tokens 8192 --enable-prefix-caching --enable-prompt-tokens-details \
      --seed 17 "${EXTRA[@]}" > "$OUT/engine-$ARM-r$i.log" 2>&1 &
    ENGINE_PIDS+=($!)
    echo "${ENGINE_PIDS[$i]}" > "$PIDDIR/engine-r$i.pid"
    sleep 1
  done

  READY=0
  for _ in $(seq 1 180); do
    if [ -n "${DEADLINE_EPOCH:-}" ] && past_deadline "$DEADLINE_EPOCH"; then stop_own; exit 98; fi
    if has_foreign_gpu_process; then stop_own; exit 99; fi
    for ((i = 0; i < R; i++)); do
      if ! kill -0 "${ENGINE_PIDS[$i]}" 2>/dev/null; then
        echo "[$(date -u +%FT%TZ)] engine r$i DIED during startup -- stopping permanently"
        tail -30 "$OUT/engine-$ARM-r$i.log"; stop_own; exit 97
      fi
    done
    up=0
    for ((i = 0; i < R; i++)); do curl -sf -m 3 "http://127.0.0.1:$((BASE_PORT + i))/health" >/dev/null && up=$((up + 1)); done
    if [ "$up" -eq "$R" ]; then READY=1; break; fi
    sleep 5
  done
  if [ "$READY" -ne 1 ]; then echo "engines for $ARM failed to start" >&2; stop_own; exit 97; fi
  for ((i = 0; i < R; i++)); do grep -m1 -E "GPU KV cache size" "$OUT/engine-$ARM-r$i.log" | sed "s/^/[r$i] /"; done

  RARGS=(--port "$ROUTER_PORT" --backends "$BACKENDS" --policy "$RPOL" --engine-discipline "$DISC"
         --decisions "$OUT/router-$ARM.jsonl" --stats-out "$OUT/router-stats-$ARM.live.json")
  [ -n "$RESTORE_S" ] && RARGS+=(--restore-s-per-tok "$RESTORE_S")
  [ -f "$B/ab/probe_${MODEL}_a800.json" ] && RARGS+=(--probe "$B/ab/probe_${MODEL}_a800.json")
  # shellcheck disable=SC2206
  [ -n "${ROUTER_EXTRA:-}" ] && RARGS+=($ROUTER_EXTRA)
  nohup "$PY" "$CODE/router/replica_router.py" "${RARGS[@]}" > "$OUT/router-$ARM.log" 2>&1 &
  ROUTER_PID=$!
  echo "$ROUTER_PID" > "$PIDDIR/router.pid"
  for _ in $(seq 1 30); do
    curl -sf -m 3 "http://127.0.0.1:$ROUTER_PORT/health" >/dev/null && break
    kill -0 "$ROUTER_PID" 2>/dev/null || break
    sleep 1
  done
  if ! curl -sf -m 5 "http://127.0.0.1:$ROUTER_PORT/health" >/dev/null; then
    echo "router failed to start" >&2; tail -30 "$OUT/router-$ARM.log"; stop_own; exit 97
  fi

  capture_all before || { stop_own; exit 97; }
  "$PY" "$CODE/workloads/run_workload.py" \
    --workload "$WL" --model-max-len "$MLEN" --base-url "http://127.0.0.1:$ROUTER_PORT" --model "$MNAME" \
    --search-url "http://127.0.0.1:$SEARCH_PORT" --questions "$B/data/questions.jsonl" \
    --code-corpus "$B/data/code_corpus" --latency "$CODE/search/latency_cdfs.json" \
    --swebench-prompts "$CODE/workloads/swebench_verified_prompts.jsonl" \
    --n-programs "$N" --rate "$RATE" --ingest-share "$SHARE" --seed "$SEED" --router-headers \
    "${CLIENT[@]}" ${CLIENT_EXTRA:-} --out "$OUT/$ARM.jsonl" > "$OUT/client-$ARM.log" 2>&1 &
  CLIENT_PID=$!

  while kill -0 "$CLIENT_PID" 2>/dev/null; do
    if [ -n "${DEADLINE_EPOCH:-}" ] && past_deadline "$DEADLINE_EPOCH"; then
      echo "[$(date -u +%FT%TZ)] HARD DEADLINE mid-arm $ARM"; stop_own; exit 98
    fi
    if has_foreign_gpu_process; then echo "[$(date -u +%FT%TZ)] BACKOFF mid-arm $ARM"; stop_own; exit 99; fi
    for ((i = 0; i < R; i++)); do
      if ! kill -0 "${ENGINE_PIDS[$i]}" 2>/dev/null; then
        echo "[$(date -u +%FT%TZ)] ENGINE r$i KILLED EXTERNALLY mid-arm $ARM"; stop_own; exit 97
      fi
      if [ "$(engine_gpu_count "$i")" -lt "$TP" ]; then
        sleep 2
        if [ "$(engine_gpu_count "$i")" -lt "$TP" ]; then
          echo "[$(date -u +%FT%TZ)] TP WORKER of r$i KILLED EXTERNALLY mid-arm $ARM"; stop_own; exit 97
        fi
      fi
    done
    if ! kill -0 "$ROUTER_PID" 2>/dev/null; then
      echo "[$(date -u +%FT%TZ)] ROUTER DIED mid-arm $ARM"; tail -20 "$OUT/router-$ARM.log"; stop_own; exit 97
    fi
    sleep 5
  done
  CLIENT_RC=0
  wait "$CLIENT_PID" || CLIENT_RC=$?
  CLIENT_PID=""
  curl -sf -m 10 "http://127.0.0.1:$ROUTER_PORT/router/stats" > "$OUT/router-stats-$ARM.json.tmp" \
    && mv -f "$OUT/router-stats-$ARM.json.tmp" "$OUT/router-stats-$ARM.json"
  HEALTHY=1
  for ((i = 0; i < R; i++)); do
    kill -0 "${ENGINE_PIDS[$i]}" 2>/dev/null && curl -sf -m 5 "http://127.0.0.1:$((BASE_PORT + i))/health" >/dev/null || HEALTHY=0
  done
  if (( CLIENT_RC != 0 && CLIENT_RC != 2 )) || [ "$HEALTHY" -ne 1 ] || [ ! -s "$OUT/router-stats-$ARM.json" ]; then
    echo "[$(date -u +%FT%TZ)] ARM $ARM aborted or unhealthy (client_rc=$CLIENT_RC healthy=$HEALTHY)" >&2
    stop_own; exit 97
  fi
  if (( CLIENT_RC == 2 )); then
    echo "[$(date -u +%FT%TZ)] [ANOMALY] ARM $ARM INCOMPLETE (rc=2)" >&2
    INCOMPLETE=1
    capture_all failed || true
    continue
  fi
  capture_all after || { stop_own; exit 97; }
  if ! "$PY" "$CODE/analysis/mr_report.py" report "$OUT" "$ARM" > "$OUT/mr-report-$ARM.json.tmp" 2>>"$OUT/router-$ARM.log"; then
    rm -f "$OUT/mr-report-$ARM.json.tmp"
    echo "[ANOMALY] mr_report.py failed for ARM $ARM" >&2
  else
    mv -f "$OUT/mr-report-$ARM.json.tmp" "$OUT/mr-report-$ARM.json"
  fi
  echo "[$(date -u +%FT%TZ)] ARM $ARM done: $(tail -1 "$OUT/client-$ARM.log")"
done
stop_own
if (( INCOMPLETE )); then
  echo "[$(date -u +%FT%TZ)] AB $TAG FINISHED WITH INCOMPLETE ARMS" >&2
  exit 2
fi
echo "[$(date -u +%FT%TZ)] AB $TAG COMPLETE"
