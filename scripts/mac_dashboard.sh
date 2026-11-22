#!/bin/bash
set -euo pipefail
REQUESTED_PORT="${1:-7860}"
G="$(cd "$(dirname "$0")/.." && pwd)"
cd "$G"
PY="$G/.venv/bin/python"
if [ ! -x "$PY" ]; then PY="python"; fi
PROBE_PID=""
DASH_PID=""
SUDO_KEEPALIVE_PID=""
cleanup() {
  if [ -n "$DASH_PID" ]; then kill "$DASH_PID" >/dev/null 2>&1 || true; fi
  if [ -n "$PROBE_PID" ]; then sudo -n kill "$PROBE_PID" >/dev/null 2>&1 || true; fi
  if [ -n "$SUDO_KEEPALIVE_PID" ]; then kill "$SUDO_KEEPALIVE_PID" >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT INT TERM
pick_port() {
  "$PY" - "$1" <<'PY'
import socket
import sys
start = int(sys.argv[1])
for port in range(start, start + 30):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", port))
        print(port)
        break
    except OSError:
        continue
    finally:
        sock.close()
PY
}
echo "Requesting sudo for the GPU probe (one password prompt)..."
sudo -v
( while true; do sudo -n -v >/dev/null 2>&1 || exit 0; sleep 45; done ) &
SUDO_KEEPALIVE_PID=$!
PORT="$(pick_port "$REQUESTED_PORT")"
if [ -z "$PORT" ]; then echo "no free local port in range $REQUESTED_PORT..$((REQUESTED_PORT + 29))" >&2; exit 1; fi
if [ "$PORT" != "$REQUESTED_PORT" ]; then echo "port $REQUESTED_PORT busy; using $PORT"; fi
sudo -n caffeinate -is bash "$G/scripts/gpu_probe_macos.sh" "$$" >/dev/null 2>&1 &
PROBE_PID=$!
"$PY" -m gamewm.scripts.dashboard --port "$PORT" --host 127.0.0.1 &
DASH_PID=$!
READY=0
for _ in $(seq 1 100); do
  if curl -sf --max-time 1 -o /dev/null "http://127.0.0.1:$PORT/"; then READY=1; break; fi
  if ! kill -0 "$DASH_PID" 2>/dev/null; then echo "dashboard exited before answering on port $PORT" >&2; exit 1; fi
  sleep 0.2
done
if [ "$READY" != "1" ]; then
  echo "dashboard did not answer on port $PORT within 20s; not opening a browser" >&2
  exit 1
fi
open "http://127.0.0.1:$PORT"
wait "$DASH_PID"
