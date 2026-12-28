#!/usr/bin/env bash
# v10 Balanced Table 1 -> Table 3 Ablation Queue for asus02 GPU 0 (1x A6000 auto-backoff, Llama-8B TP1)
# Strict set -e: exits permanently on foreign GPU backoff (99) / external kill (97) / signal (96).
set -euo pipefail
B=/home/lhy/branching
CODE=$B/code_v10
AB=$CODE/cluster/ab_gate_v9_backoff.sh
export MODEL=llama8b MAXLEN=131072 CODE=$CODE GPU=0 PORT=8000 OFFLOAD=50
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"

echo "[$(date -u +%FT%TZ)] === START asus02 GPU0 Llama-8B v10 TABLE 1 (auto-backoff) ==="
# Phase 1: Table 1 (~7.6h) — Suite-Mixed first 5 arms + SWE 2 arms
bash "$AB" v10_llama8b_suite_mixed_s61_all8 suite_mixed 80 0.10 61 0.2 fcfs req_sjf v8_ord autellix_nopreempt mars_engine_only
bash "$AB" v10_llama8b_swebench_verified_s61 swebench_verified 40 0.06 61 0.2 mars concur

echo "[$(date -u +%FT%TZ)] === START asus02 GPU0 Llama-8B v10 ABLATIONS (REUSES TABLE 1) ==="
# Phase 2: Table 3 Ablations — Suite-Mixed first 3 ABL5 arms
bash "$AB" v10_llama8b_suite_mixed_s61_all8 suite_mixed 80 0.10 61 0.2 req_gate_ord_resid v8_sprint2 v8_point

echo "[$(date -u +%FT%TZ)] === COMPLETE asus02 GPU0 Llama-8B v10 QUEUE ==="
