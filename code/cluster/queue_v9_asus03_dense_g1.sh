#!/usr/bin/env bash
# Continuous Dense-8B (TP1, GPU 1, Port 8001) v9 queue for asus03: SWE-bench Verified + suite_mixed 5pt + per-workload 5pt
set -uo pipefail
B=/home/lhy/branching
CODE=$B/code_v9
AB=$CODE/cluster/ab_gate_v9.sh
export MODEL=llama8b CODE=$CODE PORT=8001 GPU=1
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"

MAIN8=(fcfs req_sjf v8_ord autellix_nopreempt mars_engine_only mars concur thunderagent v8)
OPTB=(pr65283_n16 req_gate_ord_resid v8_sprint2)
RATE6=(fcfs req_sjf v8_ord autellix_nopreempt concur thunderagent v8)

echo "[$(date -u +%FT%TZ)] === START asus03 GPU 1 Dense-8B v9 QUEUE ==="

# 1. P0 Flagship: Dense 50G SWE-bench Verified (real 500 GitHub issues, full 8+ arms + Opt B)
OFFLOAD=50 bash "$AB" v9_llama8b_swebench_verified_s61 swebench_verified 40 0.06 61 0.2 "${MAIN8[@]}" "${OPTB[@]}"

# 2. P1 Complete Dense 50G suite_mixed 5-point arrival-rate curve (0.03, 0.06, 0.10, 0.14, 0.18)
OFFLOAD=50 bash "$AB" v9_llama8b_suite_mixed_s61_r003 suite_mixed 80 0.03 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_suite_mixed_s61_r006 suite_mixed 80 0.06 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_suite_mixed_s61_r014 suite_mixed 80 0.14 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_suite_mixed_s61_r018 suite_mixed 80 0.18 61 0.2 "${RATE6[@]}"

# 3. P1 5-Point Arrival-Rate Scaling on Dense 50G SWE-bench Verified (0.02, 0.04, 0.06[done], 0.09, 0.12)
OFFLOAD=50 bash "$AB" v9_llama8b_swebench_verified_s61_r002 swebench_verified 40 0.02 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_swebench_verified_s61_r004 swebench_verified 40 0.04 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_swebench_verified_s61_r009 swebench_verified 40 0.09 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_swebench_verified_s61_r012 swebench_verified 40 0.12 61 0.2 "${RATE6[@]}"

# 4. P1 3x Replicates for Dense 50G SWE-bench Verified
OFFLOAD=50 bash "$AB" v9_llama8b_swebench_verified_s62 swebench_verified 40 0.06 62 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_swebench_verified_s63 swebench_verified 40 0.06 63 0.2 "${RATE6[@]}"

# 5. P1 5-Point Arrival-Rate Scaling on Dense 50G Multi-Wave DAG & Tree-Search & STORM Pipeline
OFFLOAD=50 bash "$AB" v9_llama8b_dr_multiwave_s61_r002 dr_multiwave 30 0.02 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_dr_multiwave_s61_r004 dr_multiwave 30 0.04 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_dr_multiwave_s61_r006 dr_multiwave 30 0.06 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_dr_multiwave_s61_r009 dr_multiwave 30 0.09 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_dr_multiwave_s61_r012 dr_multiwave 30 0.12 61 0.2 "${RATE6[@]}"

OFFLOAD=50 bash "$AB" v9_llama8b_tree_s61_r004 tree_search 80 0.04 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_tree_s61_r008 tree_search 80 0.08 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_tree_s61_r012 tree_search 80 0.12 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_tree_s61_r016 tree_search 80 0.16 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_tree_s61_r022 tree_search 80 0.22 61 0.2 "${RATE6[@]}"

OFFLOAD=50 bash "$AB" v9_llama8b_storm_pipe_s61_r003 pipeline 50 0.03 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_storm_pipe_s61_r006 pipeline 50 0.06 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_storm_pipe_s61_r009 pipeline 50 0.09 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_storm_pipe_s61_r012 pipeline 50 0.12 61 0.2 "${RATE6[@]}"
OFFLOAD=50 bash "$AB" v9_llama8b_storm_pipe_s61_r016 pipeline 50 0.16 61 0.2 "${RATE6[@]}"

echo "[$(date -u +%FT%TZ)] === COMPLETE asus03 GPU 1 Dense-8B v9 QUEUE ==="
