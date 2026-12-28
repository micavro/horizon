#!/usr/bin/env bash
# Interruptible MoE-30B TP2 acceleration queue on asus02 (zero overlap with asus04/asus01).
# STRICT AUTO-BACKOFF: ab_gate_v9_backoff.sh detects any non-lhy GPU process or external kill within 5s
# and exits permanently (rc 96/97/99) with ZERO restart/renewal!
set -euo pipefail
trap 'pkill -TERM -P $$ 2>/dev/null || true; sleep 2; exit 96' TERM INT HUP

B=/home/lhy/branching
CODE=$B/code_v9
AB=$CODE/cluster/ab_gate_v9_backoff.sh
export MODEL=qwen CODE=$CODE PORT=8000 GPUS=0,1
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"
unset DEADLINE_EPOCH DEADLINE_MARGIN_S

RATE6=(fcfs req_sjf v8_ord autellix_nopreempt concur thunderagent v8)

echo "[$(date -u +%FT%TZ)] === START asus02 AUTO-BACKOFF ACCEL QUEUE ==="

# 1. MoE 100G SWE-bench Verified 5-point arrival-rate curve (0.06, 0.10, [0.15 done], 0.22, 0.30)
OFFLOAD=100 bash "$AB" v9_moe_swebench_verified_s61_r006 swebench_verified 48 0.06 61 0.2 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_swebench_verified_s61_r010 swebench_verified 48 0.10 61 0.2 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_swebench_verified_s61_r022 swebench_verified 48 0.22 61 0.2 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_swebench_verified_s61_r030 swebench_verified 48 0.30 61 0.2 "${RATE6[@]}"

# 2. MoE 100G SWE-bench Verified 3x replicates (s62, s63)
OFFLOAD=100 bash "$AB" v9_moe_swebench_verified_s62 swebench_verified 48 0.15 62 0.2 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_swebench_verified_s63 swebench_verified 48 0.15 63 0.2 "${RATE6[@]}"

# 3. MoE 100G Fork-Join DR 5-point arrival-rate curve
OFFLOAD=100 bash "$AB" v9_moe_drlock_s44_r010 dr_mixed 150 0.10 44 0.16 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_drlock_s44_r018 dr_mixed 150 0.18 44 0.16 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_drlock_s44_r025 dr_mixed 150 0.25 44 0.16 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_drlock_s44_r035 dr_mixed 150 0.35 44 0.16 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_drlock_s44_r050 dr_mixed 150 0.50 44 0.16 "${RATE6[@]}"

echo "[$(date -u +%FT%TZ)] === COMPLETE asus02 AUTO-BACKOFF ACCEL QUEUE ==="
