#!/usr/bin/env bash
# Overnight deadline-guarded MoE-30B (TP2) flagship queue for asus01
# Strictly exits & releases all GPUs before 2026-12-19 08:50 CST (10 min buffer before 09:00 CST)
set -uo pipefail
B=/home/lhy/branching
CODE=$B/code_v9
AB=$CODE/cluster/ab_gate_v9.sh
export MODEL=qwen CODE=$CODE PORT=8000 GPUS=0,1
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"
export DEADLINE_EPOCH=$(date -u -d "2026-12-19 00:50:00 UTC" +%s)
export DEADLINE_MARGIN_S=2400

MAIN8=(fcfs req_sjf v8_ord autellix_nopreempt mars_engine_only mars concur thunderagent v8)
OPTB=(pr65283_n16 req_gate_ord_resid v8_sprint2)

# Hard watchdog: at 08:50 CST sharp, terminate our queue + vLLM engine cleanly so GPUs are 100% free before 09:00 CST
(
  WAIT_S=$((DEADLINE_EPOCH - $(date +%s)))
  if [ "$WAIT_S" -gt 0 ]; then sleep "$WAIT_S"; fi
  echo "[$(date -u +%FT%TZ)] WATCHDOG 08:50 CST reached on asus01 -- stopping lhy v9 engine cleanly"
  [ -f "$B/ab/engine-v9-8000.pid" ] && kill "$(cat "$B/ab/engine-v9-8000.pid")" 2>/dev/null || true
  pkill -f "code_v9/workloads/run_workload.py" 2>/dev/null || true
  pkill -f "queue_v9_asus01_overnight.sh" 2>/dev/null || true
) &
WD_PID=$!
trap 'kill $WD_PID 2>/dev/null || true' EXIT

echo "[$(date -u +%FT%TZ)] === START asus01 OVERNIGHT MoE-30B FLAGSHIP (deadline=08:50 CST) ==="

# 1. P0 Flagship: MoE 100G All-6 Uniform Mix (full 9 main + 3 Opt B)
OFFLOAD=100 bash "$AB" v9_moe_all6_uniform_s61 all6_uniform 72 0.20 61 0.2 "${MAIN8[@]}" "${OPTB[@]}"

# 2. If time remains before 08:10 CST: MoE 0G Tight-KV All-6 Uniform Mix
OFFLOAD="" bash "$AB" v9_moe_all6_uniform_s61_nooff all6_uniform 72 0.20 61 0.2 "${MAIN8[@]}"

echo "[$(date -u +%FT%TZ)] === COMPLETE asus01 OVERNIGHT QUEUE (GPUs released) ==="
