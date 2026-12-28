#!/usr/bin/env bash
# Pilot: open-loop mixed workload at a given rate for PILOT_S seconds against the running engine; samples GPU
# utilization (nvidia-smi, GPUs 0-1) and vLLM running/waiting gauges every second. Prints busy fraction summary.
# Usage: [WL=mixed|dr_mixed] [PILOT_EXTRA='client args'] pilot_load.sh <rate> <share> <seconds> <seed>
set -uo pipefail
RATE=$1; SHARE=$2; PILOT_S=$3; SEED=$4
B=/home/lhy/branching; PY=/home/lhy/triage/.venv/bin/python; WL=${WL:-mixed}; OUT=$B/ab/pilot-$WL-$RATE-$SHARE; mkdir -p "$OUT"
N=$($PY -c "print(int($RATE*$PILOT_S)+5)")
timeout "$PILOT_S" $PY $B/code/workloads/run_workload.py --workload "$WL" --base-url http://127.0.0.1:8000 \
  --model qwen3-30b-a3b --search-url http://127.0.0.1:8300 --questions $B/data/questions.jsonl \
  --latency $B/code/search/latency_cdfs.json --n-programs "$N" --rate "$RATE" --ingest-share "$SHARE" --seed "$SEED" \
  --send-rank ${PILOT_EXTRA:-} --out "$OUT/pilot.jsonl" > "$OUT/client.log" 2>&1 &
CPID=$!
: > "$OUT/samples.txt"
for i in $(seq 1 "$PILOT_S"); do
  u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i 0 | head -1)
  m=$(curl -s -m 1 http://127.0.0.1:8000/metrics | grep -E '^vllm:num_requests_(running|waiting)\{' | awk '{s=s" "$2} END{print s}')
  echo "$u $m" >> "$OUT/samples.txt"; sleep 1
done
wait $CPID 2>/dev/null
$PY - "$OUT/samples.txt" <<'EOF'
import sys
rows=[l.split() for l in open(sys.argv[1]) if l.strip()]
rows=rows[len(rows)//3:]                      # skip ramp-up
u=[float(r[0]) for r in rows]; run=[float(r[1]) for r in rows if len(r)>2]; wait=[float(r[2]) for r in rows if len(r)>2]
print({'samples': len(rows), 'gpu_util_mean': round(sum(u)/len(u),1), 'busy_frac(util>50)': round(sum(x>50 for x in u)/len(u),2),
       'running_mean': round(sum(run)/max(1,len(run)),1), 'waiting_mean': round(sum(wait)/max(1,len(wait)),1)})
EOF
