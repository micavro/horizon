#!/usr/bin/env bash
# Reordered, Kill-Safe Master ICML Module 1 + Module 4 Queue for inspur (8x A800-SXM4-40GB, /data3/lhy)
# Priority order:
#   STAGE 0 (while Llama-3.3-70B downloads): GLM-4.5-Air flagship all6_uniform with auto-handover between arms!
#   STAGE 1 (CROWN JEWEL #1 — 70B FIRST!): Calibrate + 3-rate probe Llama-3.3-70B-Instruct TP8 -> 3 Flagship Tables + Mod4 Est + Sens
#   STAGE 2 (CROWN JEWEL #2 — 106B MoE):   Resume GLM-4.5-Air TP8 -> 3 Flagship Tables + Mod4 Est + Sens (auto-skips Stage 0 arms)
#   STAGE 3 (Bonus after BOTH Crown Jewels are locked): Real Tight-KV (reduced GPU_UTIL, 0G offload) + 5-point curves + 6 single workloads
#
# STRICT SHARED-HOST SAFETY:
#   ANY external kill / foreign GPU process / signal (rc 96/97/98/99 or non-zero != 95) exits IMMEDIATELY with ZERO restart!
set -euo pipefail
trap 'pkill -TERM -P $$ 2>/dev/null || true; sleep 3; exit 96' TERM INT HUP

LHY=/data3/lhy
CODE=$LHY/branching/code_v9
AB=$CODE/cluster/ab_gate_v9_a800.sh
CP=$CODE/cluster/calibrate_and_probe_a800.sh
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"

MAIN8=(fcfs req_sjf v8_ord autellix_nopreempt mars_engine_only mars concur thunderagent v8)
OPTB=(pr65283_n16 req_gate_ord_resid v8_sprint2)
MOD4_EST=(v8_point v8_nocensor v8_flatkm)
MOD4_SENS=(v8_nmin3 v8_nmin10 v8_alpha1.5 v8_alpha3.0 v8_win1024 v8_refit5.0)
RATE5=(fcfs req_sjf autellix_nopreempt concur v8)

bash "$CODE/cluster/start_retrieval_a800.sh"

# ==============================================================================
# STAGE 0: Zero-idle utilization while Llama-3.3-70B-Instruct finishes downloading
#   Runs GLM-4.5-Air all6_uniform (already verified Running=64/64, Waiting=9+ at r=0.25)
#   and hands over CLEANLY between arms (rc=95) as soon as 70B SHA-256 completes!
# ==============================================================================
STAGE70_LOG="$LHY/models/stage_llama70b.log"
if ! grep -q "DONE all files verified" "$STAGE70_LOG" 2>/dev/null; then
  echo "[$(date -u +%FT%TZ)] === STAGE 0: GLM-4.5-Air pre-work while Llama-3.3-70B downloads (auto-handover on ready) ==="
  set +e
  MODEL=glm45air GPUS=0,1,2,3,4,5,6,7 OFFLOAD=200 \
    STOP_WHEN_FILE_HAS="DONE all files verified::$STAGE70_LOG" \
    bash "$AB" v9_a800_glm45air_all6_uniform_s61 all6_uniform 72 0.25 61 0.2 "${MAIN8[@]}" "${OPTB[@]}" "${MOD4_EST[@]}"
  RC0=$?
  set -e
  if [ "$RC0" -ne 0 ] && [ "$RC0" -ne 95 ]; then
    echo "[$(date -u +%FT%TZ)] STAGE 0 stopped by kill/backoff/error (rc=$RC0) -- exiting queue permanently!"
    exit "$RC0"
  fi
  echo "[$(date -u +%FT%TZ)] STAGE 0 handed over cleanly (rc=$RC0)"
fi

# Wait cleanly if Stage 0 finished all 15 GLM arms before 70B download finished
while pgrep -f "Llama-3.3-70B-Instruct" >/dev/null 2>&1; do
  echo "[$(date -u +%FT%TZ)] Waiting for Llama-3.3-70B-Instruct ModelScope download to finish..."
  sleep 30
done
grep -q "DONE all files verified" "$STAGE70_LOG" || {
  echo "[ERROR] Llama-3.3-70B-Instruct download did not finish cleanly -- check $STAGE70_LOG" >&2
  exit 1
}

# ==============================================================================
# STAGE 1 (CROWN JEWEL #1): Llama-3.3-70B-Instruct (70B Dense, TP8) — FIRST!
# ==============================================================================
export MODEL=llama70b GPUS=0,1,2,3,4,5,6,7
if [ ! -f "$LHY/branching/ab/calibration_llama70b_a800.env" ] || [ ! -f "$LHY/branching/ab/rates_llama70b_a800.env" ]; then
  echo "[$(date -u +%FT%TZ)] === STAGE 1A: Calibrate + Mini 3-Rate Probe for Llama-3.3-70B-Instruct TP8 ==="
  MODEL=llama70b OFFLOAD=200 bash "$CP"
fi
source "$LHY/branching/ab/rates_llama70b_a800.env"
echo "[$(date -u +%FT%TZ)] === STAGE 1B: Llama-3.3-70B-Instruct Flagship 3 Tables + Mod4 (R_ALL6=$R_ALL6 R_MIX=$R_MIX R_SWE=$R_SWE) ==="

OFFLOAD=200 bash "$AB" v9_a800_llama70b_all6_uniform_s61 all6_uniform 72 "$R_ALL6" 61 0.2 "${MAIN8[@]}" "${OPTB[@]}" "${MOD4_EST[@]}"
OFFLOAD=200 bash "$AB" v9_a800_llama70b_suite_mixed_s61 suite_mixed 100 "$R_MIX" 61 0.2 "${MAIN8[@]}" "${OPTB[@]}" "${MOD4_EST[@]}"
OFFLOAD=200 bash "$AB" v9_a800_llama70b_swebench_s61 swebench_verified 48 "$R_SWE" 61 0.2 "${MAIN8[@]}" "${OPTB[@]}" "${MOD4_EST[@]}"
OFFLOAD=200 bash "$AB" v9_a800_llama70b_all6_uniform_s61 all6_uniform 72 "$R_ALL6" 61 0.2 "${MOD4_SENS[@]}"

# ==============================================================================
# STAGE 2 (CROWN JEWEL #2): GLM-4.5-Air (106B-A12B MoE, TP8) Flagship 3 Tables + Mod4
# ==============================================================================
export MODEL=glm45air GPUS=0,1,2,3,4,5,6,7
echo "[$(date -u +%FT%TZ)] === STAGE 2: GLM-4.5-Air Flagship 3 Tables + Mod4 (resumes & skips Stage 0 arms) ==="

OFFLOAD=200 bash "$AB" v9_a800_glm45air_all6_uniform_s61 all6_uniform 72 0.25 61 0.2 "${MAIN8[@]}" "${OPTB[@]}" "${MOD4_EST[@]}"
OFFLOAD=200 bash "$AB" v9_a800_glm45air_suite_mixed_s61 suite_mixed 100 0.30 61 0.2 "${MAIN8[@]}" "${OPTB[@]}" "${MOD4_EST[@]}"
OFFLOAD=200 bash "$AB" v9_a800_glm45air_swebench_s61 swebench_verified 48 0.16 61 0.2 "${MAIN8[@]}" "${OPTB[@]}" "${MOD4_EST[@]}"
OFFLOAD=200 bash "$AB" v9_a800_glm45air_all6_uniform_s61 all6_uniform 72 0.25 61 0.2 "${MOD4_SENS[@]}"

# ==============================================================================
# STAGE 3 (EXTENDED): Genuine Tight-KV (reduced GPU_UTIL, 0G offload) + 5-Point Curves + Single Workloads
# ==============================================================================
export MODEL=llama70b GPUS=0,1,2,3,4,5,6,7
echo "[$(date -u +%FT%TZ)] === STAGE 3A: Llama-3.3-70B Tight-KV (GPU_UTIL=0.65, 0G) + 5-Point Curve ==="
GPU_UTIL=0.65 OFFLOAD="" bash "$AB" v9_a800_llama70b_all6_uniform_s61_nooff all6_uniform 72 "$R_ALL6" 61 0.2 "${MAIN8[@]}"
# 5-point arrival rate curve (5 lean lines for publication clarity & speed)
OFFLOAD=200 bash "$AB" v9_a800_llama70b_all6_r010 all6_uniform 72 0.10 61 0.2 "${RATE5[@]}"
OFFLOAD=200 bash "$AB" v9_a800_llama70b_all6_r018 all6_uniform 72 0.18 61 0.2 "${RATE5[@]}"
OFFLOAD=200 bash "$AB" v9_a800_llama70b_all6_r035 all6_uniform 72 0.35 61 0.2 "${RATE5[@]}"
OFFLOAD=200 bash "$AB" v9_a800_llama70b_all6_r050 all6_uniform 72 0.50 61 0.2 "${RATE5[@]}"

export MODEL=glm45air GPUS=0,1,2,3,4,5,6,7
echo "[$(date -u +%FT%TZ)] === STAGE 3B: GLM-4.5-Air Tight-KV (GPU_UTIL=0.80, 0G) + 5-Point Curve ==="
GPU_UTIL=0.80 OFFLOAD="" bash "$AB" v9_a800_glm45air_all6_uniform_s61_nooff all6_uniform 72 0.25 61 0.2 "${MAIN8[@]}"
OFFLOAD=200 bash "$AB" v9_a800_glm45air_all6_r010 all6_uniform 72 0.10 61 0.2 "${RATE5[@]}"
OFFLOAD=200 bash "$AB" v9_a800_glm45air_all6_r018 all6_uniform 72 0.18 61 0.2 "${RATE5[@]}"
OFFLOAD=200 bash "$AB" v9_a800_glm45air_all6_r036 all6_uniform 72 0.36 61 0.2 "${RATE5[@]}"
OFFLOAD=200 bash "$AB" v9_a800_glm45air_all6_r050 all6_uniform 72 0.50 61 0.2 "${RATE5[@]}"

echo "[$(date -u +%FT%TZ)] === COMPLETE inspur 8xA800 v2 QUEUE ==="
