#!/usr/bin/env bash
# No-revive v10 queue for gpu03 (single-card GPU=0 TP1 Llama-8B; fits 50G OFFLOAD inside 64G /dev/shm!)
# Strict no-revive: set -e guarantees any kill/backoff exit (96/97/99) stops the queue permanently.
set -euo pipefail
B=/data01/lhy/branching
CODE=$B/code_v10
AB=$CODE/cluster/ab_gate_v9_norevive.sh
export CODE MODEL=llama8b MAXLEN=131072 GPU=0 PORT=8000 OFFLOAD=50
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"

echo "[$(date -u +%FT%TZ)] === START gpu03 NO-REVIVE 1-GPU Llama-8B Table 3 ABL (50G <= 64G shm) ==="
bash "$AB" v10_llama8b_swebench_verified_s61 swebench_verified 40 0.06 61 0.2 v8_sprint2 v8_point v8_nocensor v8_flatkm
bash "$AB" v10_llama8b_suite_mixed_s61_all8 suite_mixed 80 0.10 61 0.2 req_gate_ord_resid v8_sprint2 v8_point v8_nocensor v8_flatkm
bash "$AB" v10_llama8b_all6_uniform_s61 all6_uniform 60 0.08 61 0.2 req_gate_ord_resid v8_sprint2 v8_point v8_nocensor v8_flatkm
echo "[$(date -u +%FT%TZ)] === COMPLETE gpu03 NO-REVIVE QUEUE ==="
