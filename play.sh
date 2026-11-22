#!/usr/bin/env bash
# Launch the instrumented SuperTux build for manual play.
#
#   ./play.sh                                  # main menu
#   ./play.sh data/levels/world1/welcome_antarctica.stl
#   ./play.sh --disable-sound data/levels/world1/entrance_cave.stl
#
# Runs windowed with hardware GL on your display. The bot/capture hooks only
# activate when SUPERTUX_BOT_PORT / SUPERTUX_CAPTURE_FIFO are set, so normal
# play is unaffected.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$ROOT/vendor/supertux/build/supertux2"
DATA="$ROOT/vendor/supertux/data"
USERDIR="${SUPERTUX_USERDIR:-$ROOT/.play-userdir}"

if [ ! -x "$BIN" ]; then
  echo "missing binary: $BIN" >&2
  exit 1
fi

mkdir -p "$USERDIR"
export DISPLAY="${DISPLAY:-:0}"

exec "$BIN" -w -g 1280x800 \
  --datadir "$DATA" \
  --userdir "$USERDIR" \
  "$@"
