#!/usr/bin/env bash
# Continuous MoE-30B (TP2, GPUs 0,1) v9 queue for asus04 (100 GiB offload + 0G tight-KV home turf + 5-point load scaling)
set -uo pipefail
B=/home/lhy/branching
CODE=$B/code_v9
AB=$CODE/cluster/ab_gate_v9.sh
export MODEL=qwen CODE=$CODE PORT=8000 GPUS=0,1
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"

MAIN8=(fcfs req_sjf v8_ord autellix_nopreempt mars_engine_only mars concur thunderagent v8)
OPTB=(pr65283_n16 req_gate_ord_resid v8_sprint2)
RATE6=(fcfs req_sjf v8_ord autellix_nopreempt concur thunderagent v8)

echo "[$(date -u +%FT%TZ)] === START asus04 MoE-30B v9 QUEUE ==="

# 1. P0 Flagship: MoE 100G suite_mixed full 8+ arms (fills the #1 reviewer gap!)
OFFLOAD=100 bash "$AB" v9_moe_suite_mixed_s62_all8 suite_mixed 120 0.30 62 0.2 "${MAIN8[@]}" "${OPTB[@]}"

# 2. P0 Flagship: MoE 100G All-6 Uniform Mix (exact 1/6 across 6 workloads, 3 runs: s61 full 8+, s62/s63 core)
OFFLOAD=100 bash "$AB" v9_moe_all6_uniform_s61 all6_uniform 72 0.20 61 0.2 "${MAIN8[@]}" "${OPTB[@]}"

# 3. P0 Flagship: MoE 100G SWE-bench Verified (real 500 GitHub issues, full 8+ arms)
OFFLOAD=100 bash "$AB" v9_moe_swebench_verified_s61 swebench_verified 48 0.15 61 0.2 "${MAIN8[@]}" "${OPTB[@]}"

# 4. P0 Tight-KV (0G) Fair Home Turf for CONCUR / ThunderAgent / MARS on All-6 Uniform & Fork-Join DR
OFFLOAD="" bash "$AB" v9_moe_all6_uniform_s61_nooff all6_uniform 72 0.20 61 0.2 "${MAIN8[@]}"
OFFLOAD="" bash "$AB" v9_moe_drlock_s44_nooff_all8 dr_mixed 150 0.25 44 0.16 "${MAIN8[@]}"

# 5. P1 5-Point Arrival-Rate Scaling on MoE 100G: All-6 Uniform (0.08, 0.14, 0.20[done], 0.30, 0.42)
OFFLOAD=100 bash "$AB" v9_moe_all6_uniform_s61_r008 all6_uniform 72 0.08 61 0.2 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_all6_uniform_s61_r014 all6_uniform 72 0.14 61 0.2 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_all6_uniform_s61_r030 all6_uniform 72 0.30 61 0.2 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_all6_uniform_s61_r042 all6_uniform 72 0.42 61 0.2 "${RATE6[@]}"

# 6. P1 5-Point Arrival-Rate Scaling on MoE 100G: suite_mixed (complete 0.08, 0.15, 0.30, 0.45, 0.60)
OFFLOAD=100 bash "$AB" v9_moe_suite_mixed_s62_r008 suite_mixed 120 0.08 62 0.2 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_suite_mixed_s62_r060 suite_mixed 120 0.60 62 0.2 "${RATE6[@]}"

# 7. P1 5-Point Arrival-Rate Scaling on MoE 100G: SWE-bench Verified (0.06, 0.10, 0.15[done], 0.22, 0.30)
OFFLOAD=100 bash "$AB" v9_moe_swebench_verified_s61_r006 swebench_verified 48 0.06 61 0.2 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_swebench_verified_s61_r010 swebench_verified 48 0.10 61 0.2 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_swebench_verified_s61_r022 swebench_verified 48 0.22 61 0.2 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_swebench_verified_s61_r030 swebench_verified 48 0.30 61 0.2 "${RATE6[@]}"

# 8. P1 Additional runs for 3x replicates on All-6 Uniform & SWE-bench Verified
OFFLOAD=100 bash "$AB" v9_moe_all6_uniform_s62 all6_uniform 72 0.20 62 0.2 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_all6_uniform_s63 all6_uniform 72 0.20 63 0.2 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_swebench_verified_s62 swebench_verified 48 0.15 62 0.2 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_swebench_verified_s63 swebench_verified 48 0.15 63 0.2 "${RATE6[@]}"

# 9. P1 MoE 5-Point Arrival-Rate Scaling on Fork-Join DR & Multi-Wave DAG
OFFLOAD=100 bash "$AB" v9_moe_drlock_s44_r010 dr_mixed 150 0.10 44 0.16 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_drlock_s44_r018 dr_mixed 150 0.18 44 0.16 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_drlock_s44_r025 dr_mixed 150 0.25 44 0.16 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_drlock_s44_r035 dr_mixed 150 0.35 44 0.16 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_drlock_s44_r050 dr_mixed 150 0.50 44 0.16 "${RATE6[@]}"

echo "[$(date -u +%FT%TZ)] === COMPLETE asus04 MoE-30B v9 QUEUE ==="
