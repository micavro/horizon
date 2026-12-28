#!/usr/bin/env bash
# Zero-GPU pre-run readiness check for /data3/lhy on inspur (8x A800-SXM4-40GB).
set -uo pipefail
LHY=/data3/lhy
echo "=== 1. VENV & HOOK IMPORT ==="
if [ -x "$LHY/triage/.venv/bin/python" ]; then
  "$LHY/triage/.venv/bin/python" - <<'PY' 2>&1 || true
import sys, importlib
for m in ("vllm", "torch", "transformers", "aiohttp", "fastapi", "uvicorn", "scipy", "pytest"):
    mod = importlib.import_module(m)
    print(f"  {m:14s}: {getattr(mod, '__version__', 'ok')}")
sys.path.insert(0, "/data3/lhy/branching/code_v9/engine_hook")
import v8_core, prio_gate, baselines, mars
assert prio_gate.PrioGateScheduler is not None
assert issubclass(prio_gate.PrioGateScheduler, prio_gate.AsyncScheduler)
print("  HOOK_OK       : PrioGateScheduler(AsyncScheduler) + v8_core + baselines + mars")
PY
else
  echo "  MISSING $LHY/triage/.venv/bin/python"
fi

echo "=== 2. DATASETS (/data3/lhy/branching/data & swebench) ==="
ls -lh "$LHY/branching/data/" 2>/dev/null || true
ls -lh "$LHY/branching/code_v9/workloads/swebench_verified_prompts.jsonl" 2>/dev/null || true

echo "=== 3. MODELS (/data3/lhy/models) ==="
for m in llama-3.3-70b-instruct glm-4.5-air qwen3-30b-a3b; do
  d="$LHY/models/$m"
  if [ -d "$d" ]; then
    sz=$(du -sh "$d" 2>/dev/null | cut -f1)
    parts=$(find "$d" -name '*.part' 2>/dev/null | wc -l)
    st=$(find "$d" -name '*.safetensors' 2>/dev/null | wc -l)
    echo "  $m: size=$sz safetensors=$st in_progress_parts=$parts"
  else
    echo "  $m: NOT PRESENT"
  fi
done
echo "  Running background staging processes:"
pgrep -af "uv pip|fetch_modelscope_model|stage_local_moe_copy|rsync.*/data3/lhy/models" || echo "  (none -- all staging finished!)"

echo "=== 4. CALIBRATION FILES (generated only once GPUs are free) ==="
ls -lh "$LHY/branching/ab/"calibration_*_a800.env 2>/dev/null || echo "  (pending -- run calibrate_a800.sh when A800 GPUs are free)"

echo "=== 5. DISK & GPU STATUS (read-only) ==="
df -h /data3 | tail -n 1
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader
