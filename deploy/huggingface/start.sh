#!/usr/bin/env bash
# Starts the API on 127.0.0.1:8000 (not exposed), waits until it is healthy, then runs
# the Streamlit UI on the public port. If the API dies, the container exits, so the
# platform restarts it rather than serving a UI with no backend.
set -euo pipefail

PORT="${PORT:-7860}"

uvicorn api.main:app --host 127.0.0.1 --port 8000 &
API_PID=$!

echo "==> Waiting for the API (loads models and builds the index)..."
for _ in $(seq 1 120); do
  if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" 2>/dev/null; then
    echo "==> API is up"
    break
  fi
  if ! kill -0 "$API_PID" 2>/dev/null; then
    echo "API process exited during startup" >&2
    exit 1
  fi
  sleep 2
done

streamlit run frontend/app.py \
  --server.port "$PORT" \
  --server.address 0.0.0.0 \
  --server.headless true \
  --browser.gatherUsageStats false &
UI_PID=$!

# Exit (and let the platform restart us) as soon as either process stops.
wait -n "$API_PID" "$UI_PID"
exit 1
