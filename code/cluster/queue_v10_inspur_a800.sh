#!/usr/bin/env bash
# v10 Table 1 (Main CPU-Offload) -> Table 3 (Ablations, reusing Table 1 arms) Queue for inspur (8x A800-40GB)
# Strictly exits permanently on foreign GPU / kill / signal (rc != 0).
set -euo pipefail
trap 'pkill -TERM -P $$ 2>/dev/null || true; sleep 3; exit 96' TERM INT HUP

LHY=/data3/lhy
CODE=$LHY/branching/code_v10
AB=$CODE/cluster/ab_gate_v9_a800.sh
export CODE
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"

MAIN9=(fcfs req_sjf v8_ord autellix_nopreempt mars_engine_only mars concur thunderagent v8)
ABL5=(req_gate_ord_resid v8_sprint2 v8_point v8_nocensor v8_flatkm)

bash "$CODE/cluster/start_retrieval_a800.sh"

R_ALL6=0.40
R_MIX=0.50
R_SWE=0.28

echo "[$(date -u +%FT%TZ)] === START inspur 8xA800 v10 TABLE 1 (R_ALL6=$R_ALL6 R_MIX=$R_MIX R_SWE=$R_SWE) ==="

# Phase 1: Table 1 Main Experiments (Llama-3.3-70B + GLM-4.5-Air 106B, all 9 MAIN9 arms)
MODEL=llama70b GPUS=0,1,2,3,4,5,6,7 MAXLEN=65536 OFFLOAD=200 \
  bash "$AB" v10_a800_llama70b_all6_uniform_s61 all6_uniform 72 "$R_ALL6" 61 0.2 "${MAIN9[@]}"
MODEL=llama70b GPUS=0,1,2,3,4,5,6,7 MAXLEN=65536 OFFLOAD=200 \
  bash "$AB" v10_a800_llama70b_suite_mixed_s61 suite_mixed 100 "$R_MIX" 61 0.2 "${MAIN9[@]}"
MODEL=llama70b GPUS=0,1,2,3,4,5,6,7 MAXLEN=65536 OFFLOAD=200 \
  bash "$AB" v10_a800_llama70b_swebench_s61 swebench_verified 48 "$R_SWE" 61 0.2 "${MAIN9[@]}"

MODEL=glm45air GPUS=0,1,2,3,4,5,6,7 MAXLEN=65536 OFFLOAD=200 \
  bash "$AB" v10_a800_glm45air_all6_uniform_s61 all6_uniform 72 0.25 61 0.2 "${MAIN9[@]}"
MODEL=glm45air GPUS=0,1,2,3,4,5,6,7 MAXLEN=65536 OFFLOAD=200 \
  bash "$AB" v10_a800_glm45air_suite_mixed_s61 suite_mixed 100 0.30 61 0.2 "${MAIN9[@]}"
MODEL=glm45air GPUS=0,1,2,3,4,5,6,7 MAXLEN=65536 OFFLOAD=200 \
  bash "$AB" v10_a800_glm45air_swebench_s61 swebench_verified 48 0.16 61 0.2 "${MAIN9[@]}"

echo "[$(date -u +%FT%TZ)] === START inspur 8xA800 v10 TABLE 3 ABLATIONS (ONLY ABL5; REUSES TABLE 1 ARMS) ==="

# Phase 2: Table 3 Ablations (ONLY extra 5 arms written into same directories -> 0 duplicate runs; Llama-70B only, no GLM ablation)
MODEL=llama70b GPUS=0,1,2,3,4,5,6,7 MAXLEN=65536 OFFLOAD=200 \
  bash "$AB" v10_a800_llama70b_all6_uniform_s61 all6_uniform 72 "$R_ALL6" 61 0.2 "${ABL5[@]}"
MODEL=llama70b GPUS=0,1,2,3,4,5,6,7 MAXLEN=65536 OFFLOAD=200 \
  bash "$AB" v10_a800_llama70b_suite_mixed_s61 suite_mixed 100 "$R_MIX" 61 0.2 "${ABL5[@]}"
MODEL=llama70b GPUS=0,1,2,3,4,5,6,7 MAXLEN=65536 OFFLOAD=200 \
  bash "$AB" v10_a800_llama70b_swebench_s61 swebench_verified 48 "$R_SWE" 61 0.2 "${ABL5[@]}"

echo "[$(date -u +%FT%TZ)] === COMPLETE inspur 8xA800 v10 QUEUE ==="
