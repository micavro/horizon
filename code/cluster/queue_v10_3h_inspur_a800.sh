#!/usr/bin/env bash
# Dedicated v10 Queue for inspur (8x A800-40GB TP8, MAXLEN=65536, OFFLOAD=200)
# Runs remaining Llama-70B Table 1 (v8 Horizon FIRST!) -> GLM-4.5-Air 106B Table 1 -> Llama-70B Table 3 Ablations
# Uses ab_gate_v9_a800.sh (foreign GPU auto-backoff intact; existing 100% arms auto-skipped by arm_complete).
set -euo pipefail
trap 'pkill -TERM -P $$ 2>/dev/null || true; sleep 3; exit 96' TERM INT HUP

LHY=/data3/lhy
CODE=$LHY/branching/code_v10
AB=$CODE/cluster/ab_gate_v9_a800.sh
export CODE
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"

MAIN9=(fcfs v8 req_sjf v8_ord autellix_nopreempt mars_engine_only mars concur thunderagent)
ABL5=(req_gate_ord_resid v8_sprint2 v8_point v8_nocensor v8_flatkm)

bash "$CODE/cluster/start_retrieval_a800.sh"

echo "[$(date -u +%FT%TZ)] === PHASE 1 inspur: Remaining Llama-70B Table 1 (v8 FIRST on all 3 workloads) ==="
MODEL=llama70b GPUS=0,1,2,3,4,5,6,7 MAXLEN=65536 OFFLOAD=200 \
  bash "$AB" v10_a800_llama70b_all6_uniform_s61 all6_uniform 72 0.40 61 0.2 v8 mars concur thunderagent
MODEL=llama70b GPUS=0,1,2,3,4,5,6,7 MAXLEN=65536 OFFLOAD=200 \
  bash "$AB" v10_a800_llama70b_suite_mixed_s61 suite_mixed 100 0.50 61 0.2 v8 mars concur thunderagent
MODEL=llama70b GPUS=0,1,2,3,4,5,6,7 MAXLEN=65536 OFFLOAD=200 \
  bash "$AB" v10_a800_llama70b_swebench_s61 swebench_verified 48 0.28 61 0.2 v8 mars concur thunderagent mars_engine_only

echo "[$(date -u +%FT%TZ)] === PHASE 2 inspur: GLM-4.5-Air 106B Table 1 (27 arms) ==="
MODEL=glm45air GPUS=0,1,2,3,4,5,6,7 MAXLEN=65536 OFFLOAD=200 \
  bash "$AB" v10_a800_glm45air_all6_uniform_s61 all6_uniform 72 0.25 61 0.2 "${MAIN9[@]}"
MODEL=glm45air GPUS=0,1,2,3,4,5,6,7 MAXLEN=65536 OFFLOAD=200 \
  bash "$AB" v10_a800_glm45air_suite_mixed_s61 suite_mixed 100 0.30 61 0.2 "${MAIN9[@]}"
MODEL=glm45air GPUS=0,1,2,3,4,5,6,7 MAXLEN=65536 OFFLOAD=200 \
  bash "$AB" v10_a800_glm45air_swebench_s61 swebench_verified 48 0.16 61 0.2 "${MAIN9[@]}"

echo "[$(date -u +%FT%TZ)] === PHASE 3 inspur: Llama-70B Table 3 Ablations (15 arms, no GLM ablation) ==="
MODEL=llama70b GPUS=0,1,2,3,4,5,6,7 MAXLEN=65536 OFFLOAD=200 \
  bash "$AB" v10_a800_llama70b_all6_uniform_s61 all6_uniform 72 0.40 61 0.2 "${ABL5[@]}"
MODEL=llama70b GPUS=0,1,2,3,4,5,6,7 MAXLEN=65536 OFFLOAD=200 \
  bash "$AB" v10_a800_llama70b_suite_mixed_s61 suite_mixed 100 0.50 61 0.2 "${ABL5[@]}"
MODEL=llama70b GPUS=0,1,2,3,4,5,6,7 MAXLEN=65536 OFFLOAD=200 \
  bash "$AB" v10_a800_llama70b_swebench_s61 swebench_verified 48 0.28 61 0.2 "${ABL5[@]}"

echo "[$(date -u +%FT%TZ)] === COMPLETE inspur 8xA800 v10 QUEUE ==="
