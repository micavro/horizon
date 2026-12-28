#!/usr/bin/env bash
# Master ICML Module 1 + Module 4 Queue for inspur (8x A800-SXM4-40GB, /data3/lhy)
# Order:
#   PART 1: Large MoE  -- GLM-4.5-Air (106B-A12B BF16, TP8 on 8x A800-40GB) [already 100% staged on NVMe]
#   PART 2: Large Dense -- Llama-3.3-70B-Instruct (70B BF16, TP8 on 8x A800-40GB) [auto-waits for ModelScope SHA-256 completion + auto-calibrates]
# Safety: calibrate_a800.sh and ab_gate_v9_a800.sh abort immediately if ANY foreign GPU process appears.
set -euo pipefail

LHY=/data3/lhy
CODE=$LHY/branching/code_v9
AB=$CODE/cluster/ab_gate_v9_a800.sh
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"

MAIN8=(fcfs req_sjf v8_ord autellix_nopreempt mars_engine_only mars concur thunderagent v8)
OPTB=(pr65283_n16 req_gate_ord_resid v8_sprint2)
MOD4_EST=(v8_point v8_nocensor v8_flatkm)
MOD4_SENS=(v8_nmin3 v8_nmin10 v8_alpha1.5 v8_alpha3.0 v8_win1024 v8_refit5.0)
RATE7=(fcfs req_sjf v8_ord autellix_nopreempt concur thunderagent v8)

bash "$CODE/cluster/start_retrieval_a800.sh"

# ==============================================================================
# PART 1: LARGE MoE — GLM-4.5-Air 106B-A12B (BF16, TP8 on 8x A800-40GB)
# ==============================================================================
export MODEL=glm45air GPUS=0,1,2,3,4,5,6,7
[ -f "$LHY/branching/ab/calibration_glm45air_a800.env" ] || MODEL=glm45air bash "$CODE/cluster/calibrate_a800.sh"

echo "[$(date -u +%FT%TZ)] === PART 1 START: GLM-4.5-Air (106B-A12B MoE, TP8) ==="

# M1-P0 + M4 Estimator Ablations on 3 flagship workloads (200 GiB CPU offload)
OFFLOAD=200 bash "$AB" v9_a800_glm45air_all6_uniform_s61 all6_uniform 72 0.25 61 0.2 "${MAIN8[@]}" "${OPTB[@]}" "${MOD4_EST[@]}"
OFFLOAD=200 bash "$AB" v9_a800_glm45air_suite_mixed_s61 suite_mixed 100 0.30 61 0.2 "${MAIN8[@]}" "${OPTB[@]}" "${MOD4_EST[@]}"
OFFLOAD=200 bash "$AB" v9_a800_glm45air_swebench_s61 swebench_verified 48 0.16 61 0.2 "${MAIN8[@]}" "${OPTB[@]}" "${MOD4_EST[@]}"

# M4 Hyperparameter sensitivity on Large MoE (reuses fcfs/v8 in same dir)
OFFLOAD=200 bash "$AB" v9_a800_glm45air_all6_uniform_s61 all6_uniform 72 0.25 61 0.2 "${MOD4_SENS[@]}"

# M1-P0 Tight-KV (0 GiB) fair home turf for CONCUR / ThunderAgent / MARS on Large MoE
OFFLOAD="" bash "$AB" v9_a800_glm45air_all6_uniform_s61_nooff all6_uniform 72 0.25 61 0.2 "${MAIN8[@]}"

# M1-P1 6 individual workload coverage on 106B-A12B MoE TP8
OFFLOAD=200 bash "$AB" v9_a800_glm45air_dr_mixed_s44 dr_mixed 120 0.25 44 0.16 "${RATE7[@]}"
OFFLOAD=200 bash "$AB" v9_a800_glm45air_multiwave_s61 dr_multiwave 36 0.10 61 0.2 "${RATE7[@]}"
OFFLOAD=200 bash "$AB" v9_a800_glm45air_swe_loop_s61 swe_loop 48 0.16 61 0.2 "${RATE7[@]}"
OFFLOAD=200 bash "$AB" v9_a800_glm45air_api_s61 api_agent 120 0.50 61 0.2 "${RATE7[@]}"
OFFLOAD=200 bash "$AB" v9_a800_glm45air_tree_s61 tree_search 80 0.20 61 0.2 "${RATE7[@]}"
OFFLOAD=200 bash "$AB" v9_a800_glm45air_pipeline_s61 pipeline 60 0.15 61 0.2 "${RATE7[@]}"

# 5-point arrival-rate curve on 106B-A12B MoE TP8 all6_uniform (0.10, 0.18, 0.25[done], 0.36, 0.50)
OFFLOAD=200 bash "$AB" v9_a800_glm45air_all6_r010 all6_uniform 72 0.10 61 0.2 "${RATE7[@]}"
OFFLOAD=200 bash "$AB" v9_a800_glm45air_all6_r018 all6_uniform 72 0.18 61 0.2 "${RATE7[@]}"
OFFLOAD=200 bash "$AB" v9_a800_glm45air_all6_r036 all6_uniform 72 0.36 61 0.2 "${RATE7[@]}"
OFFLOAD=200 bash "$AB" v9_a800_glm45air_all6_r050 all6_uniform 72 0.50 61 0.2 "${RATE7[@]}"

# ==============================================================================
# PART 2: LARGE DENSE — Llama-3.3-70B-Instruct (BF16, TP8 on 8x A800-40GB)
# ==============================================================================
echo "[$(date -u +%FT%TZ)] === PART 2 PREP: Verifying Llama-3.3-70B-Instruct staging ==="
while pgrep -f "Llama-3.3-70B-Instruct" >/dev/null 2>&1; do
  echo "[$(date -u +%FT%TZ)] Waiting for Llama-3.3-70B-Instruct ModelScope download to finish..."
  sleep 30
done
grep -q "DONE all files verified" "$LHY/models/stage_llama70b.log" || {
  echo "[ERROR] Llama-3.3-70B-Instruct download did not finish cleanly -- check $LHY/models/stage_llama70b.log" >&2
  exit 1
}

export MODEL=llama70b GPUS=0,1,2,3,4,5,6,7
[ -f "$LHY/branching/ab/calibration_llama70b_a800.env" ] || MODEL=llama70b bash "$CODE/cluster/calibrate_a800.sh"

echo "[$(date -u +%FT%TZ)] === PART 2 START: Llama-3.3-70B-Instruct (70B Dense, TP8) ==="

# M1-P0 + M4 Estimator Ablations on 3 flagship workloads (200 GiB CPU offload)
OFFLOAD=200 bash "$AB" v9_a800_llama70b_all6_uniform_s61 all6_uniform 72 0.20 61 0.2 "${MAIN8[@]}" "${OPTB[@]}" "${MOD4_EST[@]}"
OFFLOAD=200 bash "$AB" v9_a800_llama70b_suite_mixed_s61 suite_mixed 100 0.25 61 0.2 "${MAIN8[@]}" "${OPTB[@]}" "${MOD4_EST[@]}"
OFFLOAD=200 bash "$AB" v9_a800_llama70b_swebench_s61 swebench_verified 48 0.14 61 0.2 "${MAIN8[@]}" "${OPTB[@]}" "${MOD4_EST[@]}"

# M4 Hyperparameter sensitivity on 70B TP8 all6_uniform
OFFLOAD=200 bash "$AB" v9_a800_llama70b_all6_uniform_s61 all6_uniform 72 0.20 61 0.2 "${MOD4_SENS[@]}"

# M1-P0 Tight-KV (0 GiB) fair home turf for CONCUR / ThunderAgent / MARS
OFFLOAD="" bash "$AB" v9_a800_llama70b_all6_uniform_s61_nooff all6_uniform 72 0.20 61 0.2 "${MAIN8[@]}"

# M1-P1 6 individual workload coverage on 70B TP8
OFFLOAD=200 bash "$AB" v9_a800_llama70b_dr_mixed_s44 dr_mixed 120 0.22 44 0.16 "${RATE7[@]}"
OFFLOAD=200 bash "$AB" v9_a800_llama70b_multiwave_s61 dr_multiwave 36 0.08 61 0.2 "${RATE7[@]}"
OFFLOAD=200 bash "$AB" v9_a800_llama70b_swe_loop_s61 swe_loop 48 0.14 61 0.2 "${RATE7[@]}"
OFFLOAD=200 bash "$AB" v9_a800_llama70b_api_s61 api_agent 120 0.40 61 0.2 "${RATE7[@]}"
OFFLOAD=200 bash "$AB" v9_a800_llama70b_tree_s61 tree_search 80 0.16 61 0.2 "${RATE7[@]}"
OFFLOAD=200 bash "$AB" v9_a800_llama70b_pipeline_s61 pipeline 60 0.12 61 0.2 "${RATE7[@]}"

# 5-point arrival-rate curve on 70B TP8 all6_uniform (0.08, 0.14, 0.20[done], 0.30, 0.42)
OFFLOAD=200 bash "$AB" v9_a800_llama70b_all6_r008 all6_uniform 72 0.08 61 0.2 "${RATE7[@]}"
OFFLOAD=200 bash "$AB" v9_a800_llama70b_all6_r014 all6_uniform 72 0.14 61 0.2 "${RATE7[@]}"
OFFLOAD=200 bash "$AB" v9_a800_llama70b_all6_r030 all6_uniform 72 0.30 61 0.2 "${RATE7[@]}"
OFFLOAD=200 bash "$AB" v9_a800_llama70b_all6_r042 all6_uniform 72 0.42 61 0.2 "${RATE7[@]}"

echo "[$(date -u +%FT%TZ)] === COMPLETE inspur 8xA800 Module 1 + Module 4 QUEUE ==="
