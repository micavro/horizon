#!/usr/bin/env bash
# v10 Balanced Table 1 -> Table 3 Ablation Queue for asus01 (2x A6000 auto-backoff, MoE-30B TP2 YaRN 65K)
# Strict set -e: exits permanently on foreign GPU backoff (99) / external kill (97) / signal (96).
set -euo pipefail
B=/home/lhy/branching
CODE=$B/code_v10
AB=$CODE/cluster/ab_gate_v9_backoff.sh
export MODEL=qwen MAXLEN=65536 CODE=$CODE PORT=8000 GPUS=0,1 OFFLOAD=100
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"

MAIN9=(fcfs req_sjf v8_ord autellix_nopreempt mars_engine_only mars concur thunderagent v8)
ABL5=(req_gate_ord_resid v8_sprint2 v8_point v8_nocensor v8_flatkm)

echo "[$(date -u +%FT%TZ)] === START asus01 MoE-30B v10 TABLE 1 (auto-backoff) ==="
# Phase 1: Table 1 (~8.0h) — Suite-Mixed (9 arms) + SWE-bench last 4 arms (paired with asus04 first 5 arms)
bash "$AB" v10_moe_suite_mixed_s62_all8 suite_mixed 120 0.30 62 0.2 "${MAIN9[@]}"
bash "$AB" v10_moe_swebench_verified_s61 swebench_verified 48 0.15 61 0.2 mars_engine_only mars concur thunderagent

echo "[$(date -u +%FT%TZ)] === START asus01 MoE-30B v10 ABLATIONS (ONLY ABL5; REUSES TABLE 1) ==="
# Phase 2: Table 3 Ablations
bash "$AB" v10_moe_suite_mixed_s62_all8 suite_mixed 120 0.30 62 0.2 "${ABL5[@]}"

echo "[$(date -u +%FT%TZ)] === COMPLETE asus01 MoE-30B v10 QUEUE ==="
