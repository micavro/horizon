#!/usr/bin/env bash
# No-revive single/multi-GPU v9 runner for gpu01..gpu04 (/data01/lhy, symlinked to /home/lhy).
# Strictly honors "被 kill 不复活":
#   - Scoped strictly to own $ENGINE_PID / $CLIENT_PID process tree & own GPU (-i $GPUS) so GPU 0 & GPU 1 coexist safely.
#   - Client crash or engine failure -> clean own tree and EXIT 97. Client rc=2 with healthy engine -> flag and continue.
#   - Signal trap (TERM/INT/HUP) -> cleans own tree & EXITS 96 permanently.
#   - All caches & TMPDIR redirected to /data01/lhy to keep `/` untouched (critical on gpu01/gpu04!).
set -uo pipefail
TAG=$1; WL=$2; N=$3; RATE=$4; SEED=$5; SHARE=$6; shift 6; ARMS=("$@")

B=/data01/lhy/branching
PY=/data01/lhy/triage/.venv/bin/python
VLLM=/data01/lhy/triage/.venv/bin/vllm
CODE=${CODE:-$B/code_v9}
PORT=${PORT:-8000}
SEARCH_PORT=${SEARCH_PORT:-8300}
PIDFILE=$B/ab/engine-v9-${PORT}.pid
OUT=$B/ab/$TAG
mkdir -p "$OUT" /data01/lhy/tmp /data01/lhy/.cache/triton /data01/lhy/.cache/vllm /data01/lhy/.cache/inductor

export TMPDIR=/data01/lhy/tmp
export XDG_CACHE_HOME=/data01/lhy/.cache
export TRITON_CACHE_DIR=/data01/lhy/.cache/triton
export VLLM_CACHE_ROOT=/data01/lhy/.cache/vllm
export TORCHINDUCTOR_CACHE_DIR=/data01/lhy/.cache/inductor
export HF_HOME=/data01/lhy/.cache/huggingface
export CPATH=/data01/lhy/triage/py310/include/python3.10

MODEL=${MODEL:-llama8b}
case $MODEL in
  qwen) MPATH=/data01/lhy/models/qwen3-30b-a3b; MNAME=qwen3-30b-a3b; TP=2; MLEN=${MAXLEN:-40960}; GPUS=${GPUS:-0,1}
        CAL=$B/ab/calibration.env; export AIOLOS_STEP_PER_KVTOK_S=${AIOLOS_STEP_PER_KVTOK_S:-1.07e-7}; export AIOLOS_RESTORE_S_PER_TOK=${AIOLOS_RESTORE_S_PER_TOK:-2.46e-6} ;;
  llama8b) MPATH=/data01/lhy/models/llama-3.1-8b-instruct; MNAME=llama-3.1-8b-instruct; TP=1; MLEN=${MAXLEN:-131072}
        GPUS=${GPU:-0}; CAL=$B/ab/calibration_llama8b.env; export CUDA_VISIBLE_DEVICES=$GPUS
        export AIOLOS_STEP_PER_KVTOK_S=${AIOLOS_STEP_PER_KVTOK_S:-1.7e-7}; export AIOLOS_RESTORE_S_PER_TOK=${AIOLOS_RESTORE_S_PER_TOK:-6.55e-6} ;;
  *) echo "unknown MODEL $MODEL"; exit 1 ;;
esac
[ -f "$CAL" ] || { echo "missing calibration $CAL"; exit 1; }
source "$CAL"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  TOKENIZERS_PARALLELISM=false

BASE_ARGS=(serve "$MPATH" --served-model-name "$MNAME" --host 127.0.0.1 --port "$PORT"
  --dtype bfloat16 --tensor-parallel-size "$TP" --gpu-memory-utilization 0.88 --max-model-len "$MLEN"
  --max-num-seqs 64 --max-num-batched-tokens 8192 --enable-prefix-caching --enable-prompt-tokens-details --seed 17)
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

list_target_gpu_pids() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$GPUS" 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$' | sort -u || true
}

list_own_gpu_pids() {
  local pid
  [ -z "${ENGINE_PID:-}" ] && return 0
  for pid in $(list_target_gpu_pids); do
    is_descendant_of "$pid" "$ENGINE_PID" && echo "$pid"
  done
}

has_foreign_gpu_on_target() {
  local pid
  for pid in $(list_target_gpu_pids); do
    if [ -z "${ENGINE_PID:-}" ] || ! is_descendant_of "$pid" "$ENGINE_PID"; then
      echo "[$(date -u +%FT%TZ)] BACKOFF: foreign GPU process pid=$pid on GPUs=$GPUS -- exiting permanently (no revive)" >&2
      return 0
    fi
  done
  return 1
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
  local tracked="" i still p
  [ -n "${ENGINE_PID:-}" ] && tracked=$(list_own_gpu_pids)
  [ -n "${CLIENT_PID:-}" ] && kill_tree "$CLIENT_PID" TERM
  if [ -n "${ENGINE_PID:-}" ]; then
    kill_tree "$ENGINE_PID" TERM
  elif [ -f "$PIDFILE" ]; then
    local pf
    pf=$(cat "$PIDFILE" 2>/dev/null || true)
    [ -n "$pf" ] && kill -0 "$pf" 2>/dev/null && kill_tree "$pf" TERM
  fi
  for i in $(seq 1 15); do
    still=0
    [ -n "${ENGINE_PID:-}" ] && kill -0 "$ENGINE_PID" 2>/dev/null && still=1
    for p in $tracked; do
      kill -0 "$p" 2>/dev/null && { still=1; break; }
    done
    if [ "$still" -eq 0 ] && [ -z "$(list_own_gpu_pids)" ]; then
      rm -f "$PIDFILE"; ENGINE_PID=""; CLIENT_PID=""; return 0
    fi
    sleep 3
  done
  [ -n "${CLIENT_PID:-}" ] && kill_tree "$CLIENT_PID" KILL
  [ -n "${ENGINE_PID:-}" ] && kill_tree "$ENGINE_PID" KILL
  for p in $tracked; do kill -KILL "$p" 2>/dev/null || true; done
  sleep 2
  rm -f "$PIDFILE"; ENGINE_PID=""; CLIENT_PID=""
}

trap 'echo "[$(date -u +%FT%TZ)] SIGNAL received -- stopping own tree permanently (no revive)"; stop_own_engine; exit 96' TERM INT HUP

curl -sf -m 5 "http://127.0.0.1:$SEARCH_PORT/health" >/dev/null || { echo "retrieval_server not running on :$SEARCH_PORT"; exit 1; }

# Refuse to start if target GPU is already occupied by another process
if [ -n "$(list_target_gpu_pids)" ]; then
  echo "[$(date -u +%FT%TZ)] Target GPU ($GPUS) already occupied -- exiting without starting"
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
  if [ "${FORCE_RERUN:-0}" != 1 ] && arm_complete; then
    echo "[$(date -u +%FT%TZ)] ARM $ARM already complete -- skipping"
    continue
  fi
  rm -f "$OUT/$ARM.jsonl" "$OUT/metrics-$ARM-before.prom" "$OUT/metrics-$ARM-after.prom" "$OUT/metrics-$ARM-failed.prom" || { stop_own_engine; exit 97; }
  echo "[$(date -u +%FT%TZ)] ARM $ARM start (GPU=$GPUS PORT=$PORT OFFLOAD=${OFFLOAD:-0})"
  stop_own_engine
  if [ -n "$(list_target_gpu_pids)" ]; then
    echo "[$(date -u +%FT%TZ)] Target GPU ($GPUS) occupied before ARM $ARM -- exiting permanently (no revive)"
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
    v8_point) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8EST=point ;;
    v8_nocensor) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8EST=nocensor ;;
    v8_flatkm) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8EST=flatkm ;;
    v8_nmin*) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8NMIN=${ARM#v8_nmin} ;;
    v8_alpha*) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8ALPHA=${ARM#v8_alpha} ;;
    v8_win*) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8WIN=${ARM#v8_win} ;;
    v8_refit*) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=horizon; V8REFIT=${ARM#v8_refit} ;;
    v8_sprint2) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8); ORDER=1; V8=1; ALLW=1; V8RULE=sprint2 ;;
    req_gate_ord_resid) EXTRA=(--scheduler-cls prio_gate.PrioGateScheduler); CLIENT=(--send-rank --rank-mode v8 --no-prog-id); ORDER=1; V8=1; ALLW=1; V8RULE=horizon ;;
    pr65283_n*) EXTRA=(--scheduler-cls baselines.Pr65283Scheduler --scheduling-policy priority); CLIENT=(--send-rank --rank-mode request --native-priority --native-priority-scale 1000); export PR65283_CAP_TOKENS=${ARM#pr65283_n} ;;
    autellix_nopreempt) EXTRA=(--scheduler-cls baselines.AutellixScheduler --scheduling-policy priority); CLIENT=(--send-rank --rank-mode id); export AUTELLIX_DISPLACE=0 ;;
    mars_engine_only) EXTRA=(--scheduler-cls mars.MarsScheduler --scheduling-policy priority) ;;
    mars) EXTRA=(--scheduler-cls mars.MarsScheduler --scheduling-policy priority); CLIENT=(--mars-admission) ;;
    concur) CLIENT=(--concur-admission) ;;
    thunderagent) CLIENT=(--thunder-admission) ;;
    *) echo "unknown arm $ARM"; exit 1 ;;
  esac
  [ -n "${OFFLOAD:-}" ] && EXTRA+=(--kv-offloading-size "$OFFLOAD" --kv-offloading-backend native)

  PYTHONPATH=$CODE/engine_hook AIOLOS_STATS_EVERY_S=30 AIOLOS_GATE_RULE=$RULE AIOLOS_RANK_MARGIN=$MARGIN AIOLOS_PAUSE_BUDGET=$BUDGET AIOLOS_PROTECT_PROGRESS=$PROTECT AIOLOS_ORDER_WAITING=$ORDER AIOLOS_GATE_OFF=$GOFF AIOLOS_V8=$V8 AIOLOS_V8_RULE=$V8RULE AIOLOS_V8_KV=$V8KV AIOLOS_KV_DIAG=$KVDIAG AIOLOS_ALL_WAITING=$ALLW AIOLOS_V7_RESID=$V7RESID AIOLOS_CADENCE_N=$CADN \
    AIOLOS_V8_ESTIMATOR=$V8EST AIOLOS_V8_N_MIN=$V8NMIN AIOLOS_V8_ALPHA=$V8ALPHA AIOLOS_V8_WINDOW=$V8WIN AIOLOS_V8_REFIT_S=$V8REFIT AIOLOS_V8_AGG=$V8AGG AIOLOS_V8_UNITS=$V8UNITS AIOLOS_V8_COLD=$V8COLD AIOLOS_V8_UNIFIED=$V8UNIFIED AIOLOS_V12_CV=$V12CV AIOLOS_V12_E2_PHI=$V12PHI AIOLOS_V12_E2_RENEWAL=$V12REN AIOLOS_V12_E3=$V12E3 AIOLOS_V12_E1_AGG=$V12AGG nohup "$PY" "$VLLM" "${BASE_ARGS[@]}" "${EXTRA[@]}" \
    > "$OUT/engine-$ARM.log" 2>&1 &
  ENGINE_PID=$!
  echo "$ENGINE_PID" > "$PIDFILE"

  READY=0
  for _ in $(seq 1 120); do
    if has_foreign_gpu_on_target; then
      stop_own_engine; exit 99
    fi
    if ! kill -0 "$ENGINE_PID" 2>/dev/null; then
      echo "[$(date -u +%FT%TZ)] Engine killed/died during startup -- exiting permanently (no revive)"
      stop_own_engine; exit 97
    fi
    if curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null; then READY=1; break; fi
    sleep 5
  done
  [ "$READY" -eq 1 ] || { echo "engine $ARM failed to start"; tail -30 "$OUT/engine-$ARM.log"; stop_own_engine; exit 97; }

  capture_metrics "$OUT/metrics-$ARM-before.prom" || { stop_own_engine; exit 97; }
  "$PY" "$CODE/workloads/run_workload.py" --workload "$WL" --model-max-len "$MLEN" --base-url "http://127.0.0.1:$PORT" --model "$MNAME" \
    --search-url "http://127.0.0.1:$SEARCH_PORT" --questions "$B/data/questions.jsonl" --code-corpus "$B/data/code_corpus" \
    --latency "$CODE/search/latency_cdfs.json" --swebench-prompts "$CODE/workloads/swebench_verified_prompts.jsonl" \
    --n-programs "$N" --rate "$RATE" --ingest-share "$SHARE" --seed "$SEED" "${CLIENT[@]}" ${CLIENT_EXTRA:-} \
    --out "$OUT/$ARM.jsonl" > "$OUT/client-$ARM.log" 2>&1 &
  CLIENT_PID=$!

  while kill -0 "$CLIENT_PID" 2>/dev/null; do
    if has_foreign_gpu_on_target; then
      stop_own_engine; exit 99
    fi
    if ! kill -0 "$ENGINE_PID" 2>/dev/null; then
      echo "[$(date -u +%FT%TZ)] Engine killed mid-arm $ARM -- exiting permanently (no revive)"
      stop_own_engine; exit 97
    fi
    if [ -z "$(list_own_gpu_pids)" ]; then
      sleep 2
      if [ -z "$(list_own_gpu_pids)" ]; then
        echo "[$(date -u +%FT%TZ)] GPU worker killed mid-arm $ARM -- exiting permanently (no revive)"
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
