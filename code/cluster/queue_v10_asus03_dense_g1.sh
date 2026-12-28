#!/usr/bin/env bash
# v10 Balanced Table 1 -> Table 3 Ablation Queue for asus03 GPU 1 (1x A6000 dedicated, Llama-8B TP1)
set -euo pipefail
B=/home/lhy/branching
CODE=$B/code_v10
AB=$CODE/cluster/ab_gate_v9.sh
export MODEL=llama8b MAXLEN=131072 CODE=$CODE GPU=1 PORT=8001 OFFLOAD=50
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"

echo "[$(date -u +%FT%TZ)] === START asus03 GPU1 Llama-8B v10 TABLE 1 ==="
# Phase 1: Table 1 (~8.2h) — All-6 last 4 arms + SWE 3 arms
bash "$AB" v10_llama8b_all6_uniform_s61 all6_uniform 60 0.08 61 0.2 mars concur thunderagent v8
bash "$AB" v10_llama8b_swebench_verified_s61 swebench_verified 40 0.06 61 0.2 v8_ord autellix_nopreempt mars_engine_only

echo "[$(date -u +%FT%TZ)] === START asus03 GPU1 Llama-8B v10 ABLATIONS (REUSES TABLE 1) ==="
# Phase 2: Table 3 Ablations — All-6 last 2 ABL5 arms + SWE first 2 ABL5 arms
bash "$AB" v10_llama8b_all6_uniform_s61 all6_uniform 60 0.08 61 0.2 v8_nocensor v8_flatkm
bash "$AB" v10_llama8b_swebench_verified_s61 swebench_verified 40 0.06 61 0.2 req_gate_ord_resid v8_sprint2

echo "[$(date -u +%FT%TZ)] === COMPLETE asus03 GPU1 Llama-8B v10 QUEUE ==="
