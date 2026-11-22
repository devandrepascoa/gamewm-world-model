#!/usr/bin/env bash
# Locomotion-pattern sweep and mixed-goal position sweep for level 1.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "== locomotion patterns x positions =="
rm -rf runs_l1_patterns && mkdir -p runs_l1_patterns
for p in walkrun zigzag stopgo duck jumpmix dirjump walkjump; do
  for X in 400 1200 2000 2800 3600 4400 5200 6000 6800 7600; do
    for S in 1 2; do echo "$p $X $S"; done
  done
done | xargs -P6 -n3 sh -c '
  p=$1; X=$2; S=$3
  d="runs_l1_patterns/${p}_${X}_${S}"
  mkdir -p "$d"
  python3 supertux_bot/session.py --level data/levels/world1/welcome_antarctica.stl \
    --offscreen --turbo-hz 720 --duration 6 --pattern "$p" --pattern-period 24 \
    --spawn-pos "${X},500" --capture "$d/video.mp4" --logdir "$d" >/dev/null 2>&1
' _

echo "== mixed-goal position sweep =="
rm -rf runs_l1_sweep && mkdir -p runs_l1_sweep
for X in 300 1200 2100 3000 3900 4800 5700 6600 7500 8400 9300; do
  for S in 1 2 3; do echo "$X $S"; done
done | xargs -P6 -n2 sh -c '
  X=$1; S=$2
  d="runs_l1_sweep/x${X}_${S}"
  mkdir -p "$d"
  python3 supertux_bot/session.py --level data/levels/world1/welcome_antarctica.stl \
    --offscreen --turbo-hz 720 --duration 6 --goal mixed --spawn-pos "${X},500" \
    --capture "$d/video.mp4" --logdir "$d" >/dev/null 2>&1
' _

echo "done"
