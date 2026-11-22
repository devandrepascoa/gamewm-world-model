#!/usr/bin/env bash
# Level-1 dynamics sweep: locomotion patterns + mixed-goal runs, spawned at
# coordinates validated to be grounded (derived from prior states).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

POS=$(python3 -c "import json;print(' '.join(f'{x}:{y}' for x,y in json.load(open('/tmp/spawn_positions.json')) if x>=0))")
echo "positions: $POS"
rm -rf runs_l1_patterns runs_l1_sweep
mkdir -p runs_l1_patterns runs_l1_sweep

echo "== locomotion patterns =="
for p in walkrun zigzag stopgo duck jumpmix dirjump walkjump; do
  for xy in $POS; do
    for S in 1 2; do echo "$p $xy $S"; done
  done
done | xargs -P6 -n3 sh -c '
  p=$1; xy=$2; S=$3
  X=${xy%:*}; Y=${xy#*:}
  d="runs_l1_patterns/${p}_${X}_${S}"
  mkdir -p "$d"
  python3 supertux_bot/session.py --level data/levels/world1/welcome_antarctica.stl \
    --offscreen --turbo-hz 720 --duration 6 --pattern "$p" --pattern-period 24 \
    --spawn-pos "${X},${Y}" --capture "$d/video.mp4" --logdir "$d" >/dev/null 2>&1
' _

echo "== mixed-goal sweep =="
for xy in $POS; do
  for S in 1 2 3; do echo "$xy $S"; done
done | xargs -P6 -n2 sh -c '
  xy=$1; S=$2
  X=${xy%:*}; Y=${xy#*:}
  d="runs_l1_sweep/x${X}_${S}"
  mkdir -p "$d"
  python3 supertux_bot/session.py --level data/levels/world1/welcome_antarctica.stl \
    --offscreen --turbo-hz 720 --duration 6 --goal mixed \
    --spawn-pos "${X},${Y}" --capture "$d/video.mp4" --logdir "$d" >/dev/null 2>&1
' _

echo "done"
