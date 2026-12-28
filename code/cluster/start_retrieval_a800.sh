#!/usr/bin/env bash
# Start CPU-only local retrieval server on inspur reading /data3/lhy/branching/data (zero GPU usage).
set -euo pipefail
LHY=/data3/lhy
B=$LHY/branching
CODE=${CODE:-$B/code_v10}
PY=$LHY/triage/.venv/bin/python
PORT=${SEARCH_PORT:-8300}
PIDFILE=$B/ab/retrieval_server-${PORT}.pid
LOGFILE=$B/ab/retrieval_server-${PORT}.log

if curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null; then
  echo "retrieval_server already healthy on :$PORT"
  exit 0
fi

mkdir -p "$B/ab"
nohup "$PY" "$CODE/search/retrieval_server.py" \
  --corpus "$B/data/corpus.jsonl" \
  --index "$B/data/bm25.pkl" \
  --latency "$CODE/search/latency_cdfs.json" \
  --port "$PORT" > "$LOGFILE" 2>&1 &
echo $! > "$PIDFILE"

for _ in $(seq 1 60); do
  if curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null; then
    echo "retrieval_server READY on :$PORT (pid=$(cat "$PIDFILE"))"
    curl -s "http://127.0.0.1:$PORT/health"; echo ""
    exit 0
  fi
  sleep 2
done
echo "retrieval_server failed to start" >&2
tail -30 "$LOGFILE" >&2
exit 1
