#!/usr/bin/env bash
# Calibrate Horizon hardware step constants on idle inspur 8xA800-SXM4-40GB GPUs.
# Refuses to run if ANY GPU process is present on target GPUs.
# Usage: MODEL=llama70b /data3/lhy/branching/code_v9/cluster/calibrate_a800.sh
#        MODEL=glm45air /data3/lhy/branching/code_v9/cluster/calibrate_a800.sh
#        MODEL=llama8b GPUS=0 /data3/lhy/branching/code_v9/cluster/calibrate_a800.sh   (multi-replica Tier 1)
set -uo pipefail
LHY=/data3/lhy
B=$LHY/branching
CODE=$B/code_v9
PY=$LHY/triage/.venv/bin/python
VLLM=$LHY/triage/.venv/bin/vllm
PORT=${PORT:-8000}
MODEL=${MODEL:-llama70b}

case $MODEL in
  llama70b)
    MPATH=$LHY/models/llama-3.3-70b-instruct; MNAME=llama-3.3-70b-instruct
    TP=8; MLEN=65536; GPUS=${GPUS:-0,1,2,3,4,5,6,7}
    OUT=$B/ab/calibration_llama70b_a800.env
    ;;
  glm45air)
    MPATH=$LHY/models/glm-4.5-air; MNAME=glm-4.5-air
    TP=8; MLEN=65536; GPUS=${GPUS:-0,1,2,3,4,5,6,7}
    OUT=$B/ab/calibration_glm45air_a800.env
    ;;
  qwen30b_tp4)
    MPATH=$LHY/models/qwen3-30b-a3b; MNAME=qwen3-30b-a3b
    TP=4; MLEN=40960; GPUS=${GPUS:-0,1,2,3}
    OUT=$B/ab/calibration_qwen30b_tp4_a800.env
    ;;
  llama8b)
    MPATH=$LHY/models/llama-3.1-8b-instruct; MNAME=llama-3.1-8b-instruct
    TP=1; MLEN=131072; GPUS=${GPUS:-0}
    OUT=$B/ab/calibration_llama8b_a800.env
    ;;
  *) echo "unknown MODEL $MODEL" >&2; exit 1 ;;
esac

export CUDA_VISIBLE_DEVICES=$GPUS
busy=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader -i "$GPUS" 2>/dev/null | grep -v '^$' || true)
if [ -n "$busy" ]; then
  echo "[SAFETY ABORT] Target GPUs ($GPUS) are busy -- refusing to calibrate:" >&2
  echo "$busy" >&2
  exit 2
fi

mkdir -p "$B/ab"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
"$PY" "$VLLM" serve "$MPATH" --served-model-name "$MNAME" --host 127.0.0.1 --port "$PORT" \
  --dtype bfloat16 --tensor-parallel-size "$TP" --gpu-memory-utilization 0.88 \
  --max-model-len "$MLEN" --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --enable-prefix-caching --enable-prompt-tokens-details --seed 17 \
  > "$B/ab/engine-calib-$MODEL.log" 2>&1 &
EP=$!
trap 'kill $EP 2>/dev/null; wait $EP 2>/dev/null' EXIT

for _ in $(seq 1 180); do
  curl -s -m 2 "http://127.0.0.1:$PORT/health" >/dev/null && break
  sleep 5
done
curl -s -m 2 "http://127.0.0.1:$PORT/health" >/dev/null || { echo "engine failed"; tail -30 "$B/ab/engine-calib-$MODEL.log"; exit 1; }
grep -m1 -E "GPU KV cache size|num_gpu_blocks" "$B/ab/engine-calib-$MODEL.log" || true
"$PY" "$CODE/cluster/qwen_probe.py" --base-url "http://127.0.0.1:$PORT" --model "$MNAME" --out "$B/ab/probe_${MODEL}_a800.json" >/dev/null || exit 1
"$PY" "$CODE/cluster/calibrate.py" "$B/ab/probe_${MODEL}_a800.json" "$OUT"
echo "[$(date -u +%FT%TZ)] CALIBRATED $MODEL -> $OUT"
