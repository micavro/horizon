#!/usr/bin/env bash
# Single-boot A800 hardware calibration + lightweight 3-rate arrival probe (kill-safe, process-tree backoff).
# Starts ONE vLLM TP8 engine, runs qwen_probe.py -> calibration_<model>_a800.env, then runs 3 short n=24
# all6_uniform probes to choose a genuinely congested sweet-spot arrival rate -> rates_<model>_a800.env.
# Usage: MODEL=llama70b bash /data3/lhy/branching/code_v9/cluster/calibrate_and_probe_a800.sh
set -uo pipefail

LHY=/data3/lhy
B=$LHY/branching
CODE=${CODE:-$B/code_v9}
PY=$LHY/triage/.venv/bin/python
VLLM=$LHY/triage/.venv/bin/vllm
PORT=${PORT:-8000}
SEARCH_PORT=${SEARCH_PORT:-8300}
MODEL=${MODEL:-llama70b}
OFFLOAD=${OFFLOAD:-200}

case $MODEL in
  llama70b)
    MPATH=$LHY/models/llama-3.3-70b-instruct; MNAME=llama-3.3-70b-instruct
    TP=8; MLEN=65536; GPUS=${GPUS:-0,1,2,3,4,5,6,7}
    CAL_OUT=$B/ab/calibration_llama70b_a800.env
    RATE_OUT=$B/ab/rates_llama70b_a800.env
    PROBE_RATES=(0.15 0.25 0.40)
    ;;
  glm45air)
    MPATH=$LHY/models/glm-4.5-air; MNAME=glm-4.5-air
    TP=8; MLEN=65536; GPUS=${GPUS:-0,1,2,3,4,5,6,7}
    CAL_OUT=$B/ab/calibration_glm45air_a800.env
    RATE_OUT=$B/ab/rates_glm45air_a800.env
    PROBE_RATES=(0.20 0.30 0.45)
    ;;
  *) echo "unknown MODEL $MODEL" >&2; exit 1 ;;
esac

export CUDA_VISIBLE_DEVICES=$GPUS
mkdir -p "$B/ab/rate_probe_$MODEL"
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

has_foreign_gpu_process() {
  local pid
  for pid in $(list_target_gpu_pids); do
    if [ -z "${ENGINE_PID:-}" ] || ! is_descendant_of "$pid" "$ENGINE_PID"; then
      echo "[$(date -u +%FT%TZ)] BACKOFF: foreign GPU pid=$pid detected on GPUs=$GPUS" >&2
      return 0
    fi
  done
  return 1
}

count_own_gpu_pids() {
  local pid cnt=0
  [ -z "${ENGINE_PID:-}" ] && { echo 0; return 0; }
  for pid in $(list_target_gpu_pids); do
    is_descendant_of "$pid" "$ENGINE_PID" && cnt=$((cnt + 1))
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

list_own_gpu_pids() {
  local pid
  [ -z "${ENGINE_PID:-}" ] && return 0
  for pid in $(list_target_gpu_pids); do
    is_descendant_of "$pid" "$ENGINE_PID" && echo "$pid"
  done
}

stop_own_engine() {
  local tracked_gpu_pids="" i still_alive p
  [ -n "${ENGINE_PID:-}" ] && tracked_gpu_pids=$(list_own_gpu_pids)
  [ -n "${CLIENT_PID:-}" ] && kill_tree "$CLIENT_PID" TERM
  [ -n "${ENGINE_PID:-}" ] && kill_tree "$ENGINE_PID" TERM
  for i in $(seq 1 15); do
    still_alive=0
    [ -n "${ENGINE_PID:-}" ] && kill -0 "$ENGINE_PID" 2>/dev/null && still_alive=1
    for p in $tracked_gpu_pids; do
      kill -0 "$p" 2>/dev/null && { still_alive=1; break; }
    done
    if [ "$still_alive" -eq 0 ] && [ "$(count_own_gpu_pids)" -eq 0 ]; then
      ENGINE_PID=""; CLIENT_PID=""; return 0
    fi
    sleep 3
  done
  [ -n "${CLIENT_PID:-}" ] && kill_tree "$CLIENT_PID" KILL
  [ -n "${ENGINE_PID:-}" ] && kill_tree "$ENGINE_PID" KILL
  for p in $tracked_gpu_pids; do kill -KILL "$p" 2>/dev/null || true; done
  sleep 3
  ENGINE_PID=""; CLIENT_PID=""
}

trap 'echo "[$(date -u +%FT%TZ)] SIGNAL received in calibrate_and_probe -- stopping permanently"; stop_own_engine; exit 96' TERM INT HUP

curl -sf -m 3 "http://127.0.0.1:$SEARCH_PORT/health" >/dev/null || { echo "retrieval_server down on :$SEARCH_PORT" >&2; exit 1; }
has_foreign_gpu_process && exit 99

export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
EXTRA=()
[ -n "$OFFLOAD" ] && EXTRA+=(--kv-offloading-size "$OFFLOAD" --kv-offloading-backend native)

nohup "$PY" "$VLLM" serve "$MPATH" --served-model-name "$MNAME" --host 127.0.0.1 --port "$PORT" \
  --dtype bfloat16 --tensor-parallel-size "$TP" --gpu-memory-utilization 0.88 \
  --max-model-len "$MLEN" --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --enable-prefix-caching --enable-prompt-tokens-details --seed 17 "${EXTRA[@]}" \
  > "$B/ab/rate_probe_$MODEL/engine.log" 2>&1 &
ENGINE_PID=$!

READY=0
for _ in $(seq 1 180); do
  has_foreign_gpu_process && { stop_own_engine; exit 99; }
  if ! kill -0 "$ENGINE_PID" 2>/dev/null; then
    echo "[$(date -u +%FT%TZ)] KILLED/DIED during calibrate_and_probe startup" >&2
    stop_own_engine; exit 97
  fi
  if curl -s -m 2 "http://127.0.0.1:$PORT/health" >/dev/null; then READY=1; break; fi
  sleep 5
done
[ "$READY" -eq 1 ] || { tail -30 "$B/ab/rate_probe_$MODEL/engine.log"; stop_own_engine; exit 97; }

# Step 1: Hardware calibration (if missing)
if [ ! -f "$CAL_OUT" ]; then
  echo "[$(date -u +%FT%TZ)] Running hardware calibration for $MODEL..."
  "$PY" "$CODE/cluster/qwen_probe.py" --base-url "http://127.0.0.1:$PORT" --model "$MNAME" --out "$B/ab/probe_${MODEL}_a800.json" >/dev/null &
  CLIENT_PID=$!
  while kill -0 "$CLIENT_PID" 2>/dev/null; do
    has_foreign_gpu_process && { stop_own_engine; exit 99; }
    if ! kill -0 "$ENGINE_PID" 2>/dev/null || [ "$(count_own_gpu_pids)" -lt "$TP" ]; then stop_own_engine; exit 97; fi
    sleep 5
  done
  wait "$CLIENT_PID"; rc=$?; CLIENT_PID=""
  [ "$rc" -eq 0 ] || { stop_own_engine; exit 97; }
  "$PY" "$CODE/cluster/calibrate.py" "$B/ab/probe_${MODEL}_a800.json" "$CAL_OUT"
  echo "[$(date -u +%FT%TZ)] CALIBRATED $MODEL -> $CAL_OUT"
  cat "$CAL_OUT"
fi

# Step 2: Quick 3-rate arrival probe on all6_uniform (n=24 programs each, ~3-5 min each)
SUMMARY_JSON="$B/ab/rate_probe_$MODEL/summary.jsonl"
rm -f "$SUMMARY_JSON"
for R in "${PROBE_RATES[@]}"; do
  has_foreign_gpu_process && { stop_own_engine; exit 99; }
  OUT_JL="$B/ab/rate_probe_$MODEL/all6_r${R}.jsonl"
  MET_CSV="$B/ab/rate_probe_$MODEL/metrics_r${R}.csv"
  echo "ts,running,waiting,kv_perc" > "$MET_CSV"
  echo "[$(date -u +%FT%TZ)] Probing $MODEL all6_uniform n=24 rate=$R..."
  "$PY" "$CODE/workloads/run_workload.py" \
    --workload all6_uniform --base-url "http://127.0.0.1:$PORT" --model "$MNAME" \
    --search-url "http://127.0.0.1:$SEARCH_PORT" \
    --questions "$B/data/questions.jsonl" --code-corpus "$B/data/code_corpus" \
    --latency "$CODE/search/latency_cdfs.json" \
    --swebench-prompts "$CODE/workloads/swebench_verified_prompts.jsonl" \
    --n-programs 24 --rate "$R" --ingest-share 0.2 --seed 71 \
    --lock-trajectory --uniform-max-tokens 4096 \
    --out "$OUT_JL" > "$B/ab/rate_probe_$MODEL/client_r${R}.log" 2>&1 &
  CLIENT_PID=$!

  while kill -0 "$CLIENT_PID" 2>/dev/null; do
    has_foreign_gpu_process && { stop_own_engine; exit 99; }
    if ! kill -0 "$ENGINE_PID" 2>/dev/null || [ "$(count_own_gpu_pids)" -lt "$TP" ]; then stop_own_engine; exit 97; fi
    M=$(curl -s -m 2 "http://127.0.0.1:$PORT/metrics" 2>/dev/null || true)
    RUN=$(echo "$M" | awk '/^vllm:num_requests_running\{/{print $2; exit}')
    WAI=$(echo "$M" | awk '/^vllm:num_requests_waiting\{/{print $2; exit}')
    KV=$(echo "$M" | awk '/^vllm:kv_cache_usage_perc\{/{print $2; exit}')
    echo "$(date +%s),${RUN:-0},${WAI:-0},${KV:-0}" >> "$MET_CSV"
    sleep 5
  done
  wait "$CLIENT_PID"; rc=$?; CLIENT_PID=""
  [ "$rc" -eq 0 ] || { stop_own_engine; exit 97; }

  "$PY" - "$R" "$OUT_JL" "$MET_CSV" "$SUMMARY_JSON" <<'PY'
import csv, json, sys
rate = float(sys.argv[1])
jl = [json.loads(l) for l in open(sys.argv[2]) if l.strip()]
jcts = [d["end_s"] - d["arrival_s"] for d in jl if d.get("status") == "ok"]
peak_run = peak_wait = peak_kv = 0.0
with open(sys.argv[3]) as f:
    for row in csv.DictReader(f):
        peak_run = max(peak_run, float(row["running"] or 0))
        peak_wait = max(peak_wait, float(row["waiting"] or 0))
        peak_kv = max(peak_kv, float(row["kv_perc"] or 0))
rec = {
    "rate": rate, "n_ok": len(jcts), "n_tot": len(jl),
    "mean_jct_s": round(sum(jcts)/len(jcts), 1) if jcts else None,
    "peak_running": peak_run, "peak_waiting": peak_wait, "peak_kv_perc": round(peak_kv, 3),
}
print("[RATE_PROBE]", json.dumps(rec))
with open(sys.argv[4], "a") as out:
    out.write(json.dumps(rec) + "\n")
PY
  # Early stop probe if already strongly congested (peak_waiting >= 18)
  PW=$(tail -1 "$SUMMARY_JSON" | "$PY" -c "import json,sys; print(int(json.loads(sys.stdin.read())['peak_waiting']))")
  if [ "$PW" -ge 18 ]; then
    echo "[$(date -u +%FT%TZ)] Rate $R already strongly congested (peak_waiting=$PW) -- skipping higher probe rates"
    break
  fi
done

# Pick sweet-spot arrival rate automatically and export to RATE_OUT
"$PY" - "$SUMMARY_JSON" "$RATE_OUT" <<'PY'
import json, sys
recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
chosen = None
# Prefer the lowest rate that reaches real queueing contention (peak_waiting >= 8)
for r in recs:
    if r["peak_waiting"] >= 8:
        chosen = r["rate"]
        break
if chosen is None:
    chosen = recs[-1]["rate"]
r_all6 = chosen
r_mix = round(chosen * 1.25, 2)
r_swe = round(chosen * 0.70, 2)
with open(sys.argv[2], "w") as f:
    f.write(f"export R_ALL6={r_all6}\n")
    f.write(f"export R_MIX={r_mix}\n")
    f.write(f"export R_SWE={r_swe}\n")
print(f"[RATE_SELECT] Selected R_ALL6={r_all6}, R_MIX={r_mix}, R_SWE={r_swe} -> {sys.argv[2]}")
PY

stop_own_engine
echo "[$(date -u +%FT%TZ)] calibrate_and_probe DONE for $MODEL"
