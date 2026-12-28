#!/usr/bin/env bash
# Interruptible daytime burst on asus02 (MoE-30B TP2) until Beijing 2026-12-19 15:50 CST (10 min buffer before 16:00).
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

MAIN8=(fcfs req_sjf v8_ord autellix_nopreempt mars_engine_only mars concur thunderagent v8)
RATE6=(fcfs req_sjf v8_ord autellix_nopreempt concur thunderagent v8)

echo "[$(date -u +%FT%TZ)] === START asus02 DAYTIME BURST (auto-backoff, hard cutoff 15:50 CST) ==="

# 1. Finish remaining 3/9 arms (concur, thunderagent, v8) of MoE 0G Tight-KV Fork-Join DR (~1.0h!)
OFFLOAD="" bash "$AB" v9_moe_drlock_s44_nooff_all8 dr_mixed 150 0.25 44 0.16 "${MAIN8[@]}"

# 2. MoE 100G All-6 Uniform arrival-rate r=0.08 (7 arms, ~2.8h)
OFFLOAD=100 bash "$AB" v9_moe_all6_uniform_s61_r008 all6_uniform 72 0.08 61 0.2 "${RATE6[@]}"

# 3. If time remains before 15:25 CST, start suite_mixed r=0.08
OFFLOAD=100 bash "$AB" v9_moe_suite_mixed_s62_r008 suite_mixed 120 0.08 62 0.2 "${RATE6[@]}"

echo "[$(date -u +%FT%TZ)] === COMPLETE asus02 DAYTIME BURST ==="
