#!/usr/bin/env bash
# No-revive v10 queue for gpu01 (2x A6000 TP1 Llama-8B Table 3 All-6 Uniform ABL5)
# Each GPU exits permanently on kill/foreign-GPU (no revive).
set -uo pipefail
B=/data01/lhy/branching
CODE=$B/code_v10
AB=$CODE/cluster/ab_gate_v9_norevive.sh
export CODE
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"

echo "[$(date -u +%FT%TZ)] === START gpu01 NO-REVIVE Llama-8B All-6 ABL5 (G0+G1 parallel) ==="
(
  set -euo pipefail
  export MODEL=llama8b MAXLEN=131072 GPU=0 PORT=8000 OFFLOAD=50
  bash "$AB" v10_llama8b_all6_uniform_s61 all6_uniform 60 0.08 61 0.2 req_gate_ord_resid v8_sprint2 v8_point
) &
P0=$!
(
  set -euo pipefail
  export MODEL=llama8b MAXLEN=131072 GPU=1 PORT=8001 OFFLOAD=50
  bash "$AB" v10_llama8b_all6_uniform_s61 all6_uniform 60 0.08 61 0.2 v8_nocensor v8_flatkm
) &
P1=$!
wait "$P0"; RC0=$?
wait "$P1"; RC1=$?
echo "[$(date -u +%FT%TZ)] === COMPLETE gpu01 NO-REVIVE QUEUE (rc0=$RC0 rc1=$RC1) ==="
