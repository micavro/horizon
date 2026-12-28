#!/usr/bin/env bash
# No-revive auto-backoff v10 queue for asus02 (2x A6000 TP2, Qwen3-30B-A3B YaRN 65K rope_theta=1e6)
# Strict no-revive: set -e guarantees any kill/backoff exit (96/97/99) stops the queue permanently.
set -euo pipefail
B=/home/lhy/branching
CODE=$B/code_v10
AB=$CODE/cluster/ab_gate_v9_backoff.sh
export MODEL=qwen MAXLEN=65536 CODE=$CODE PORT=8000 GPUS=0,1 OFFLOAD=100
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"

echo "[$(date -u +%FT%TZ)] === START asus02 NO-REVIVE MoE Suite-Mixed (4 MAIN + 5 ABL) ==="
bash "$AB" v10_moe_suite_mixed_s62_all8 suite_mixed 120 0.30 62 0.2 mars_engine_only mars concur thunderagent
bash "$AB" v10_moe_suite_mixed_s62_all8 suite_mixed 120 0.30 62 0.2 req_gate_ord_resid v8_sprint2 v8_point v8_nocensor v8_flatkm
echo "[$(date -u +%FT%TZ)] === COMPLETE asus02 NO-REVIVE QUEUE ==="
