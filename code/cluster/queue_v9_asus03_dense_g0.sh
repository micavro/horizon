#!/usr/bin/env bash
# Continuous Dense-8B (TP1, GPU 0, Port 8000) v9 queue for asus03: All-6 Uniform + Tight-KV + 5-point curves
set -uo pipefail
B=/home/lhy/branching
CODE=$B/code_v9
AB=$CODE/cluster/ab_gate_v9.sh
export MODEL=llama8b CODE=$CODE PORT=8000 GPU=0
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"

MAIN8=(fcfs req_sjf v8_ord autellix_nopreempt mars_engine_only mars concur thunderagent v8)
OPTB=(pr65283_n16 req_gate_ord_resid v8_sprint2)
RATE6=(fcfs req_sjf v8_ord autellix_nopreempt concur thunderagent v8)

echo "[$(date -u +%FT%TZ)] === START asus03 GPU 0 Dense-8B v9 QUEUE ==="

# 1. P0 Flagship: Dense 50G All-6 Uniform Mix (exact 1/6 across 6 workloads, full 8+ arms + Opt B)
OFFLOAD=50 bash "$AB" v9_llama8b_all6_uniform_s61 all6_uniform 60 0.08 61 0.2 "${MAIN8[@]}" "${OPTB[@]}"

# 2. P0 Tight-KV (0G) Fair Home Turf for CONCUR / ThunderAgent / MARS on All-6 Uniform & suite_mixed
OFFLOAD="" bash "$AB" v9_llama8b_all6_uniform_s61_nooff all6_uniform 60 0.08 61 0.2 "${MAIN8[@]}"
OFFLOAD="" bash "$AB" v9_llama8b_suite_mixed_s61_nooff_all8 suite_mixed 80 0.08 61 0.2 "${MAIN8[@]}"

# 3. P0 Complete new arms (req_sjf, mars, concur, thunderagent) on original Dense 50G suite_mixed & Fork-Join DR
OFFLOAD=50 bash "$AB" v9_llama8b_suite_mixed_s61_all8 suite_mixed 80 0.10 61 0.2 "${MAIN8[@]}" "${OPTB[@]}"

# 4. P1 5-Point Arrival-Rate Scaling on Dense 50G All-6 Uniform (0.03, 0.05, 0.08[done], 0.12, 0.16)
OFFLOAD=50 bash "$AB" v9_llama8b_all6_uniform_s61_r003 all6_uniform 60 0.03 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_all6_uniform_s61_r005 all6_uniform 60 0.05 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_all6_uniform_s61_r012 all6_uniform 60 0.12 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_all6_uniform_s61_r016 all6_uniform 60 0.16 61 0.2 "${RATE6[@]}"

# 5. P1 3x Replicates for Dense 50G All-6 Uniform
OFFLOAD=50 bash "$AB" v9_llama8b_all6_uniform_s62 all6_uniform 60 0.08 62 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_all6_uniform_s63 all6_uniform 60 0.08 63 0.2 "${RATE6[@]}"

# 6. P1 5-Point Arrival-Rate Scaling on Dense 50G Fork-Join DR (0.04, 0.07, 0.10, 0.14, 0.18)
OFFLOAD=50 bash "$AB" v9_llama8b_drlock_s44_r004 dr_mixed 100 0.04 44 0.16 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_drlock_s44_r007 dr_mixed 100 0.07 44 0.16 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_drlock_s44_r010 dr_mixed 100 0.10 44 0.16 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_drlock_s44_r014 dr_mixed 100 0.14 44 0.16 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_drlock_s44_r018 dr_mixed 100 0.18 44 0.16 "${RATE6[@]}"

echo "[$(date -u +%FT%TZ)] === COMPLETE asus03 GPU 0 Dense-8B v9 QUEUE ==="
