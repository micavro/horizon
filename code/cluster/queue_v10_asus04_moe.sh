#!/usr/bin/env bash
# v10 Balanced Table 1 -> Table 3 Ablation Queue for asus04 (2x A6000 dedicated, MoE-30B TP2 YaRN 65K)
set -euo pipefail
B=/home/lhy/branching
CODE=$B/code_v10
AB=$CODE/cluster/ab_gate_v9.sh
export MODEL=qwen MAXLEN=65536 CODE=$CODE PORT=8000 GPUS=0,1 OFFLOAD=100
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"

MAIN9=(fcfs req_sjf v8_ord autellix_nopreempt mars_engine_only mars concur thunderagent v8)
ABL5=(req_gate_ord_resid v8_sprint2 v8_point v8_nocensor v8_flatkm)

echo "[$(date -u +%FT%TZ)] === START asus04 MoE-30B v10 TABLE 1 ==="
# Phase 1: Table 1 (~7.7h) — All-6 (9 arms) + SWE-bench first 5 arms (paired with asus01 last 4 arms)
bash "$AB" v10_moe_all6_uniform_s61 all6_uniform 72 0.20 61 0.2 "${MAIN9[@]}"
bash "$AB" v10_moe_swebench_verified_s61 swebench_verified 48 0.15 61 0.2 fcfs req_sjf v8_ord autellix_nopreempt v8

echo "[$(date -u +%FT%TZ)] === START asus04 MoE-30B v10 ABLATIONS (ONLY ABL5; REUSES TABLE 1) ==="
# Phase 2: Table 3 Ablations (ONLY extra 5 arms into same tags -> 0 duplicate runs)
bash "$AB" v10_moe_all6_uniform_s61 all6_uniform 72 0.20 61 0.2 "${ABL5[@]}"
bash "$AB" v10_moe_swebench_verified_s61 swebench_verified 48 0.15 61 0.2 "${ABL5[@]}"

echo "[$(date -u +%FT%TZ)] === COMPLETE asus04 MoE-30B v10 QUEUE ==="
