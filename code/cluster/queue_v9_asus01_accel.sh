#!/usr/bin/env bash
# Interruptible MoE-30B TP2 acceleration queue on asus01 (zero overlap with asus04/asus02).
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

echo "[$(date -u +%FT%TZ)] === START asus01 AUTO-BACKOFF ACCEL QUEUE ==="

# 1. MoE 100G All-6 Uniform highest arrival-rate point r=0.42 (completes 5-pt curve alongside asus04 r=0.30!)
OFFLOAD=100 bash "$AB" v9_moe_all6_uniform_s61_r042 all6_uniform 72 0.42 61 0.2 "${RATE6[@]}"

# 2. MoE 100G suite_mixed 5-point endpoints (r=0.08, r=0.60)
OFFLOAD=100 bash "$AB" v9_moe_suite_mixed_s62_r008 suite_mixed 120 0.08 62 0.2 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_suite_mixed_s62_r060 suite_mixed 120 0.60 62 0.2 "${RATE6[@]}"

# 3. MoE 100G All-6 Uniform 3x replicates (s62, s63)
OFFLOAD=100 bash "$AB" v9_moe_all6_uniform_s62 all6_uniform 72 0.20 62 0.2 "${RATE6[@]}"
OFFLOAD=100 bash "$AB" v9_moe_all6_uniform_s63 all6_uniform 72 0.20 63 0.2 "${RATE6[@]}"

echo "[$(date -u +%FT%TZ)] === COMPLETE asus01 AUTO-BACKOFF ACCEL QUEUE ==="
