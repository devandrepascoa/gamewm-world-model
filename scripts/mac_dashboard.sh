#!/bin/bash
set -euo pipefail
PORT="${1:-7860}"
G="$(cd "$(dirname "$0")/.." && pwd)"
cd "$G"
PY="$G/.venv/bin/python"
if [ ! -x "$PY" ]; then PY="python"; fi
PROBE_PID=""
cleanup() {
  if [ -n "$PROBE_PID" ]; then
    sudo -n kill "$PROBE_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM
echo "Requesting sudo for the GPU probe (one password prompt)..."
sudo -v
sudo -n caffeinate -is bash "$G/scripts/gpu_probe_macos.sh" >/dev/null 2>&1 &
PROBE_PID=$!
sleep 2
open "http://127.0.0.1:$PORT"
exec "$PY" -m gamewm.scripts.dashboard --port "$PORT" --host 127.0.0.1
