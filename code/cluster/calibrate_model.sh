#!/usr/bin/env bash
# Calibrate the gate's cost model for a model on an idle stock engine (same base args as ab_gate_v7.sh):
# qwen_probe.py -> calibrate.py -> ab/calibration_<tag>.env. Refuses to run if a foreign GPU process is present.
# Usage: MODEL=llama8b GPU=0 cluster/calibrate_model.sh
set -uo pipefail
B=/home/lhy/branching; PY=/home/lhy/triage/.venv/bin/python; VLLM=/home/lhy/triage/.venv/bin/vllm
MODEL=${MODEL:-llama8b}
case $MODEL in
  llama8b) MPATH=/home/lhy/models/llama-3.1-8b-instruct; MNAME=llama-3.1-8b-instruct; TP=1; MLEN=${MAXLEN:-131072}
           export CUDA_VISIBLE_DEVICES=${GPU:-0}; OUT=$B/ab/calibration_llama8b.env ;;
  qwen)    MPATH=/home/lhy/models/qwen3-30b-a3b; MNAME=qwen3-30b-a3b; TP=2; MLEN=40960; OUT=$B/ab/calibration_qwen_recal.env ;;
  *) echo "unknown MODEL $MODEL"; exit 1 ;;
esac
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
  [ "$(ps -o user= -p $pid | tr -d ' ')" != lhy ] && { echo "foreign GPU process $pid -- not starting"; exit 2; }
done
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  TOKENIZERS_PARALLELISM=false CPATH=/home/lhy/triage/pyinc/python3.10:/home/lhy/triage/pyinc
$PY $VLLM serve $MPATH --served-model-name $MNAME --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --tensor-parallel-size $TP --gpu-memory-utilization 0.88 --max-model-len $MLEN --max-num-seqs 64 \
  --max-num-batched-tokens 8192 --enable-prefix-caching --enable-prompt-tokens-details --seed 17 \
  > $B/ab/engine-calib-$MODEL.log 2>&1 &
EP=$!
trap 'kill $EP 2>/dev/null; wait $EP 2>/dev/null' EXIT
for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:8000/health >/dev/null && break; sleep 5; done
curl -s -m 2 http://127.0.0.1:8000/health >/dev/null || { echo "engine failed"; tail -20 $B/ab/engine-calib-$MODEL.log; exit 1; }
grep -m1 -E "GPU KV cache size|num_gpu_blocks" $B/ab/engine-calib-$MODEL.log
$PY $B/code/cluster/qwen_probe.py --model $MNAME --out $B/ab/probe_$MODEL.json > /dev/null || exit 1
$PY $B/code/cluster/calibrate.py $B/ab/probe_$MODEL.json $OUT
echo "[$(date -u +%FT%TZ)] CALIBRATED $MODEL -> $OUT"
