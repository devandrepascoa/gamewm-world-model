#!/usr/bin/env bash
# Final power-up dataset campaign:
#   A fire Tux walking (big Tux, correct spawn height)
#   B big Tux -> fire Tux transition at the three fire-flower blocks
#   C small Tux -> big Tux egg runs at the same blocks
#   D grow-Tux ducking
#   E damage/shrink (passive near grounded enemies)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

rm -rf runs_l1_power runs_l1_trans
mkdir -p runs_l1_power runs_l1_trans

POS=$(python3 -c "import json;print(' '.join(f'{x}:{y}' for x,y in json.load(open('/tmp/spawn_positions.json')) if x>=0))")

echo "== A: fire Tux walking =="
for xy in $POS; do for S in 1 2; do echo "$xy $S"; done; done | xargs -P6 -n2 sh -c '
  xy=$1; S=$2; X=${xy%:*}; Y=${xy#*:}; Y=$((Y-16))
  d="runs_l1_power/fire_${X}_${S}"; mkdir -p "$d"
  SUPERTUX_START_BONUS=fire python3 supertux_bot/session.py --level data/levels/world1/welcome_antarctica.stl \
    --offscreen --turbo-hz 720 --duration 6 --goal mixed --spawn-pos "${X},${Y}" \
    --capture "$d/video.mp4" --logdir "$d" >/dev/null 2>&1
' _

echo "== B: big -> fire transitions =="
for xy in 1260:545 1260:561 3750:433 3800:433 6250:465 6300:465; do
  for S in 1 2 3; do echo "$xy $S"; done
done | xargs -P6 -n2 sh -c '
  xy=$1; S=$2; X=${xy%:*}; Y=${xy#*:}
  d="runs_l1_trans/firetrans_${X}_${S}"; mkdir -p "$d"
  SUPERTUX_START_BONUS=grow python3 supertux_bot/session.py --level data/levels/world1/welcome_antarctica.stl \
    --offscreen --turbo-hz 720 --duration 8 --goal fire --spawn-pos "${X},${Y}" \
    --capture "$d/video.mp4" --logdir "$d" >/dev/null 2>&1
' _

echo "== C: small -> big egg runs =="
for xy in 1250:577 1280:577 1320:577 3750:449 3800:449 6250:481 6280:481 6320:481; do
  for S in 1 2; do echo "$xy $S"; done
done | xargs -P6 -n2 sh -c '
  xy=$1; S=$2; X=${xy%:*}; Y=${xy#*:}
  d="runs_l1_trans/growtrans_${X}_${S}"; mkdir -p "$d"
  python3 supertux_bot/session.py --level data/levels/world1/welcome_antarctica.stl \
    --offscreen --turbo-hz 720 --duration 8 --goal fire --spawn-pos "${X},${Y}" \
    --capture "$d/video.mp4" --logdir "$d" >/dev/null 2>&1
' _

echo "== D: grow duck =="
for xy in 250:577 1250:577 2250:577 4250:577 5250:481 6250:481 7250:577; do
  X=${xy%:*}; Y=${xy#*:}; Y=$((Y-16))
  d="runs_l1_power/grow_${X}"; mkdir -p "$d"
  SUPERTUX_START_BONUS=grow python3 supertux_bot/session.py --level data/levels/world1/welcome_antarctica.stl \
    --offscreen --turbo-hz 720 --duration 5 --pattern duckmove --pattern-period 20 \
    --spawn-pos "${X},${Y}" --capture "$d/video.mp4" --logdir "$d" >/dev/null 2>&1
done

echo "== E: damage/shrink =="
python3 - <<'PY' > /tmp/dmg_jobs.txt
import json
ground=[(x,y) for x,y in json.load(open('/tmp/spawn_positions.json')) if x>=0]
for cls,ex,ey in json.load(open('/tmp/enemies.json')):
    bx,by=min(ground,key=lambda p:abs(p[0]-ex))
    print(f"{bx} {by-16} {cls}_{ex}")
PY
cat /tmp/dmg_jobs.txt | xargs -P6 -n3 sh -c '
  x=$1; y=$2; tag=$3
  d="runs_l1_power/dmg_${tag}"; mkdir -p "$d"
  SUPERTUX_START_BONUS=fire python3 supertux_bot/session.py --level data/levels/world1/welcome_antarctica.stl \
    --offscreen --turbo-hz 720 --duration 6 --passive --spawn-pos "${x},${y}" \
    --capture "$d/video.mp4" --logdir "$d" >/dev/null 2>&1
' _

echo "== summary =="
echo "fire runs: $(find runs_l1_power -name 'fire_*' -name video.mp4 | wc -l)"
echo "transitions 1->2: $(grep -h 'EVENT transform' runs_l1_trans/firetrans_*/bot.log 2>/dev/null | grep -c '1->2')"
echo "transitions 0->1: $(grep -h 'EVENT transform' runs_l1_trans/growtrans_*/bot.log 2>/dev/null | grep -c '0->1')"
echo "damage events: $(grep -h 'EVENT damage' runs_l1_power/dmg_*/bot.log 2>/dev/null | wc -l)"
echo "done"
