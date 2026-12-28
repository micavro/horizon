#!/usr/bin/env bash
# Final 2 Llama-8B Suite-Mixed Table-3 ablation arms on asus03 (G0+G1 parallel, retrieval --seed 0!)
set -uo pipefail
B=/home/lhy/branching
CODE=$B/code_v10
AB=$CODE/cluster/ab_gate_v9.sh
export CODE
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"

echo "[$(date -u +%FT%TZ)] === START asus03 Final 2 Llama-8B Suite-Mixed ABL (retrieval --seed 0, G0+G1 parallel) ==="
(
  export MODEL=llama8b MAXLEN=131072 GPU=0 PORT=8000 OFFLOAD=50
  bash "$AB" v10_llama8b_suite_mixed_s61_all8 suite_mixed 80 0.10 61 0.2 v8_nocensor
) &
P0=$!
(
  export MODEL=llama8b MAXLEN=131072 GPU=1 PORT=8001 OFFLOAD=50
  bash "$AB" v10_llama8b_suite_mixed_s61_all8 suite_mixed 80 0.10 61 0.2 v8_flatkm
) &
P1=$!
wait "$P0"; RC0=$?
wait "$P1"; RC1=$?
echo "[$(date -u +%FT%TZ)] === COMPLETE asus03 Final 2 Llama-8B Suite-Mixed ABL (rc0=$RC0 rc1=$RC1) ==="
