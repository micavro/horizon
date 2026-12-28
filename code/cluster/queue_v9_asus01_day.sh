#!/usr/bin/env bash
# Interruptible daytime burst on asus01 (MoE-30B TP2) until Beijing 2026-12-19 15:50 CST (10 min buffer before 16:00).
# STRICT: ANY kill, backoff (rc 96/97/98/99), or error exits IMMEDIATELY with ZERO retry/renewal!
set -euo pipefail
trap 'pkill -TERM -P $$ 2>/dev/null || true; sleep 2; exit 96' TERM INT HUP
B=/home/lhy/branching
CODE=$B/code_v9
AB=$CODE/cluster/ab_gate_v9_backoff.sh
export MODEL=qwen CODE=$CODE PORT=8000 GPUS=0,1
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"
export DEADLINE_EPOCH=1797666600
export DEADLINE_MARGIN_S=1500

RATE6=(fcfs req_sjf v8_ord autellix_nopreempt concur thunderagent v8)

echo "[$(date -u +%FT%TZ)] === START asus01 DAYTIME BURST (auto-backoff, hard cutoff 15:50 CST) ==="

# 1. MoE 100G All-6 Uniform arrival-rate r=0.14 (7 arms, ~3.0h)
OFFLOAD=100 bash "$AB" v9_moe_all6_uniform_s61_r014 all6_uniform 72 0.14 61 0.2 "${RATE6[@]}"

# 2. If time remains before 15:25 CST, start r=0.30 (completed arms mirrored to asus04 to auto-skip)
OFFLOAD=100 bash "$AB" v9_moe_all6_uniform_s61_r030 all6_uniform 72 0.30 61 0.2 "${RATE6[@]}"

echo "[$(date -u +%FT%TZ)] === COMPLETE asus01 DAYTIME BURST ==="
