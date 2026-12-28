#!/usr/bin/env bash
# No-revive auto-backoff v10 queue for gpu04 (2x A6000 TP2, 124G /dev/shm, Qwen3-30B-A3B YaRN 65K rope_theta=1e6)
# Strict no-revive: set -e guarantees any kill/backoff exit (96/97/99) stops the queue permanently.
set -euo pipefail
B=/data01/lhy/branching
CODE=$B/code_v10
AB=$CODE/cluster/ab_gate_v9_norevive.sh
export MODEL=qwen MAXLEN=65536 CODE=$CODE PORT=8000 GPUS=0,1 OFFLOAD=100
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"

echo "[$(date -u +%FT%TZ)] === START gpu04 NO-REVIVE MoE (All-6 4 MAIN + SWE 4 MAIN + SWE 5 ABL) ==="
bash "$AB" v10_moe_all6_uniform_s61 all6_uniform 72 0.20 61 0.2 mars_engine_only mars concur thunderagent
bash "$AB" v10_moe_swebench_verified_s61 swebench_verified 48 0.15 61 0.2 mars_engine_only mars concur thunderagent
bash "$AB" v10_moe_swebench_verified_s61 swebench_verified 48 0.15 61 0.2 req_gate_ord_resid v8_sprint2 v8_point v8_nocensor v8_flatkm
echo "[$(date -u +%FT%TZ)] === COMPLETE gpu04 NO-REVIVE QUEUE ==="
