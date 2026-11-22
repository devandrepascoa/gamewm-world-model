#!/usr/bin/env bash
# Full level-1 richness campaign: expert, curiosity goals, key probes, and
# block-row spawn runs. Writes to runs_l1*, then stops.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "== expert/mixed =="
python3 supertux_bot/capture_l1.py --workers 6 --duration 8 --turbo-hz 720 \
  --out runs_l1 --clean || true

echo "== curiosity goals =="
python3 supertux_bot/capture_l1.py --workers 6 --duration 8 --turbo-hz 720 \
  --goals enemies,blocks,mixed,coins --per-goal 50 \
  --out runs_l1_goals --clean || true

echo "== key probes =="
rm -rf runs_l1_probes && mkdir -p runs_l1_probes
i=0
for k in left right jump action down up; do
  for h in 12 24 40; do
    for r in 1 2; do
      i=$((i+1)); echo "$k $h $i"
    done
  done
done | xargs -P6 -n3 sh -c '
  k=$1; h=$2; i=$3
  d="runs_l1_probes/${k}_${h}_${i}"
  mkdir -p "$d"
  python3 supertux_bot/session.py --level data/levels/world1/welcome_antarctica.stl \
    --offscreen --turbo-hz 720 --duration 6 --probe "$k" --probe-hold "$h" \
    --capture "$d/video.mp4" --logdir "$d" >/dev/null 2>&1
' _

echo "== block-row spawn runs =="
rm -rf runs_l1_blocks && mkdir -p runs_l1_blocks
for X in 1500 1650 1800 1950; do
  for S in 1 2 3 4 5 6; do
    echo "$X $S"
  done
done | xargs -P6 -n2 sh -c '
  X=$1; S=$2
  d="runs_l1_blocks/x${X}_${S}"
  mkdir -p "$d"
  python3 supertux_bot/session.py --level data/levels/world1/welcome_antarctica.stl \
    --offscreen --turbo-hz 720 --duration 6 --goal blocks --spawn-pos "${X},500" \
    --capture "$d/video.mp4" --logdir "$d" >/dev/null 2>&1
' _

echo "done"
