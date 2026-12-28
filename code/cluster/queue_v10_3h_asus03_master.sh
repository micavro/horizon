#!/usr/bin/env bash
# Dedicated v10 Master Queue for asus03 (2x A6000)
# Stage 1 (~55m): GPU0 reruns Llama-8B SWE mars_engine_only (with waiting aging fix -> 40/40)
#                 GPU1 runs Llama-8B SWE req_gate_ord_resid (first Table 3 ablation)
# Stage 2 (~5h+): Switches both GPUs to TP2 MoE-30B (YaRN 65K rope_theta=1e6, 100G) for Suite-Mixed (9 arms + ABL5)
# Stage 3: Splits back to GPU0+GPU1 TP1 Llama-8B to complete remaining 14 Table 3 ablation arms
set -uo pipefail
B=/home/lhy/branching
CODE=$B/code_v10
AB=$CODE/cluster/ab_gate_v9.sh
export CODE
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"

MAIN9=(fcfs v8 req_sjf v8_ord autellix_nopreempt mars_engine_only mars concur thunderagent)
ABL5=(req_gate_ord_resid v8_sprint2 v8_point v8_nocensor v8_flatkm)

echo "[$(date -u +%FT%TZ)] === STAGE 1 asus03: Llama-8B SWE mars_engine_only (G0) + req_gate_ord_resid (G1) ==="
(
  export MODEL=llama8b MAXLEN=131072 GPU=0 PORT=8000 OFFLOAD=50
  bash "$AB" v10_llama8b_swebench_verified_s61 swebench_verified 40 0.06 61 0.2 mars_engine_only
) &
P0=$!
(
  export MODEL=llama8b MAXLEN=131072 GPU=1 PORT=8001 OFFLOAD=50
  bash "$AB" v10_llama8b_swebench_verified_s61 swebench_verified 40 0.06 61 0.2 req_gate_ord_resid
) &
P1=$!
wait "$P0"; RC0=$?
wait "$P1"; RC1=$?
echo "[$(date -u +%FT%TZ)] === STAGE 1 DONE (rc0=$RC0 rc1=$RC1) ==="

# Brief settle so both GPUs are 100% clean before TP2 MoE
sleep 5

echo "[$(date -u +%FT%TZ)] === STAGE 2 asus03: TP2 MoE-30B Suite-Mixed (9 arms + ABL5) ==="
(
  export MODEL=qwen MAXLEN=65536 GPUS=0,1 PORT=8000 OFFLOAD=100
  unset GPU
  bash "$AB" v10_moe_suite_mixed_s62_all8 suite_mixed 120 0.30 62 0.2 "${MAIN9[@]}"
  bash "$AB" v10_moe_suite_mixed_s62_all8 suite_mixed 120 0.30 62 0.2 "${ABL5[@]}"
)
echo "[$(date -u +%FT%TZ)] === STAGE 2 DONE ==="

sleep 5

echo "[$(date -u +%FT%TZ)] === STAGE 3 asus03: Llama-8B Remaining Table 3 Ablations (G0 + G1 parallel) ==="
(
  export MODEL=llama8b MAXLEN=131072 GPU=0 PORT=8000 OFFLOAD=50
  bash "$AB" v10_llama8b_all6_uniform_s61 all6_uniform 60 0.08 61 0.2 "${ABL5[@]}"
  bash "$AB" v10_llama8b_swebench_verified_s61 swebench_verified 40 0.06 61 0.2 v8_sprint2 v8_point
) &
P2=$!
(
  export MODEL=llama8b MAXLEN=131072 GPU=1 PORT=8001 OFFLOAD=50
  bash "$AB" v10_llama8b_suite_mixed_s61_all8 suite_mixed 80 0.10 61 0.2 "${ABL5[@]}"
  bash "$AB" v10_llama8b_swebench_verified_s61 swebench_verified 40 0.06 61 0.2 v8_nocensor v8_flatkm
) &
P3=$!
wait "$P2"; wait "$P3"

echo "[$(date -u +%FT%TZ)] === COMPLETE asus03 v10 MASTER QUEUE ==="
