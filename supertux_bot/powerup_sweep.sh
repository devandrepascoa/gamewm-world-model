#!/usr/bin/env bash
# Capture big/fire Tux states, fire-flower pickups, damage/shrink and ducking.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
POS=$(python3 -c "import json;print(' '.join(f'{x}:{y}' for x,y in json.load(open('/tmp/spawn_positions.json')) if x>=0))")
rm -rf runs_l1_power && mkdir -p runs_l1_power

echo "== fire Tux =="
for xy in $POS; do for S in 1 2; do echo "fire $xy $S"; done; done | xargs -P6 -n3 sh -c '
  mode=$1; xy=$2; S=$3; X=${xy%:*}; Y=${xy#*:}
  d="runs_l1_power/fire_${X}_${S}"; mkdir -p "$d"
  SUPERTUX_START_BONUS=fire python3 supertux_bot/session.py --level data/levels/world1/welcome_antarctica.stl \
    --offscreen --turbo-hz 720 --duration 6 --goal mixed --spawn-pos "${X},${Y}" \
    --capture "$d/video.mp4" --logdir "$d" >/dev/null 2>&1
' _

echo "== grow Tux (duck) =="
for xy in 250:577 1250:577 2250:577 4250:577 5250:481 6250:481 7250:577; do
  d="runs_l1_power/grow_${xy%:*}_1"; mkdir -p "$d"
  SUPERTUX_START_BONUS=grow python3 supertux_bot/session.py --level data/levels/world1/welcome_antarctica.stl \
    --offscreen --turbo-hz 720 --duration 5 --pattern duckmove --pattern-period 20 \
    --spawn-pos "${xy%:*},${xy#*:}" --capture "$d/video.mp4" --logdir "$d" >/dev/null 2>&1
done

echo "== fire Tux passive (damage/shrink) =="
python3 - <<'PY' > /tmp/dmg_jobs.txt
import json
for cls,x,y in json.load(open('/tmp/enemies.json')):
    sx=max(80,x-100)
    print(f"{sx} {y} {cls}_{x}")
PY
head -10 /tmp/dmg_jobs.txt | while read -r sx sy tag; do
  d="runs_l1_power/dmg_${tag}"; mkdir -p "$d"
  SUPERTUX_START_BONUS=fire python3 supertux_bot/session.py --level data/levels/world1/welcome_antarctica.stl \
    --offscreen --turbo-hz 720 --duration 5 --passive --spawn-pos "${sx},${sy}" \
    --capture "$d/video.mp4" --logdir "$d" >/dev/null 2>&1
done
echo done
