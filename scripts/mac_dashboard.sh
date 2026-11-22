#!/bin/bash
set -euo pipefail
PORT="${1:-7860}"
G="$(cd "$(dirname "$0")/.." && pwd)"
cd "$G"
PY="$G/.venv/bin/python"
if [ ! -x "$PY" ]; then PY="python"; fi
PROBE_PID=""
DASH_PID=""
cleanup() {
  if [ -n "$DASH_PID" ]; then kill "$DASH_PID" >/dev/null 2>&1 || true; fi
  if [ -n "$PROBE_PID" ]; then sudo -n kill "$PROBE_PID" >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT INT TERM
echo "Requesting sudo for the GPU probe (one password prompt)..."
sudo -v
( while true; do sudo -n -v >/dev/null 2>&1 || exit 0; sleep 45; done ) &
SUDO_KEEPALIVE_PID=$!
GAMEWM_OWNER_PID=$$ sudo -n caffeinate -is bash "$G/scripts/gpu_probe_macos.sh" >/dev/null 2>&1 &
PROBE_PID=$!
"$PY" -m gamewm.scripts.dashboard --port "$PORT" --host 127.0.0.1 &
DASH_PID=$!
for i in $(seq 1 100); do
  if curl -sf -o /dev/null "http://127.0.0.1:$PORT/"; then break; fi
  if ! kill -0 "$DASH_PID" 2>/dev/null; then echo "dashboard exited early" >&2; break; fi
  sleep 0.2
done
open "http://127.0.0.1:$PORT"
wait "$DASH_PID"
