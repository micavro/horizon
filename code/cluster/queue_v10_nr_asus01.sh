#!/usr/bin/env bash
# No-revive auto-backoff v10 queue for asus01 (2x A6000 TP2, Qwen3-30B-A3B YaRN 65K rope_theta=1e6)
# Strict no-revive: set -e guarantees any kill/backoff exit (96/97/99) stops the queue permanently.
set -euo pipefail
B=/home/lhy/branching
CODE=$B/code_v10
AB=$CODE/cluster/ab_gate_v9_backoff.sh
export MODEL=qwen MAXLEN=65536 CODE=$CODE PORT=8000 GPUS=0,1 OFFLOAD=100
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"

echo "[$(date -u +%FT%TZ)] === START asus01 NO-REVIVE MoE All-6 (5 MAIN + 5 ABL) ==="
bash "$AB" v10_moe_all6_uniform_s61 all6_uniform 72 0.20 61 0.2 fcfs v8 req_sjf v8_ord autellix_nopreempt
bash "$AB" v10_moe_all6_uniform_s61 all6_uniform 72 0.20 61 0.2 req_gate_ord_resid v8_sprint2 v8_point v8_nocensor v8_flatkm
echo "[$(date -u +%FT%TZ)] === COMPLETE asus01 NO-REVIVE QUEUE ==="
