#!/usr/bin/env bash
# Dedicated v10 Queue for asus04 (2x A6000 TP2, Qwen3-30B-A3B YaRN 65K rope_theta=1e6, 100G offload)
# Table 1: MoE SWE-bench (9 arms) + MoE All-6 Uniform (9 arms) -> Table 3: ABL5 for both
set -uo pipefail
B=/home/lhy/branching
CODE=$B/code_v10
AB=$CODE/cluster/ab_gate_v9.sh
export MODEL=qwen MAXLEN=65536 CODE=$CODE PORT=8000 GPUS=0,1 OFFLOAD=100
export CLIENT_EXTRA="--lock-trajectory --uniform-max-tokens 4096"

MAIN9=(fcfs v8 req_sjf v8_ord autellix_nopreempt mars_engine_only mars concur thunderagent)
ABL5=(req_gate_ord_resid v8_sprint2 v8_point v8_nocensor v8_flatkm)

echo "[$(date -u +%FT%TZ)] === START asus04 MoE-30B v10 (YaRN 65K rope_theta=1e6) ==="

# 1. Table 1: MoE SWE-bench Verified (fcfs & v8 first for immediate verification)
bash "$AB" v10_moe_swebench_verified_s61 swebench_verified 48 0.15 61 0.2 "${MAIN9[@]}"

# 2. Table 1: MoE All-6 Uniform
bash "$AB" v10_moe_all6_uniform_s61 all6_uniform 72 0.20 61 0.2 "${MAIN9[@]}"

# 3. Table 3: Ablations (reuses Table 1 arms)
bash "$AB" v10_moe_swebench_verified_s61 swebench_verified 48 0.15 61 0.2 "${ABL5[@]}"
bash "$AB" v10_moe_all6_uniform_s61 all6_uniform 72 0.20 61 0.2 "${ABL5[@]}"

echo "[$(date -u +%FT%TZ)] === COMPLETE asus04 MoE-30B v10 QUEUE ==="
