#!/usr/bin/env bash
# Spawn Tux just left of every enemy in level 1 and have the curiosity policy
# engage it, to capture stomps/kills. 3 seeds per enemy.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

rm -rf runs_l1_enemies && mkdir -p runs_l1_enemies

python3 - <<'EOF' > /tmp/enemy_jobs.txt
import json
for cls, x, y in json.load(open('/tmp/enemies.json')):
    sx = max(80, x - 130)
    for s in (1, 2, 3):
        print(f"{sx} {y} {s} {cls} {x}")
EOF

xargs -P6 -n5 sh -c '
  sx=$1; sy=$2; s=$3; cls=$4; ex=$5
  d="runs_l1_enemies/${cls}_${ex}_${s}"
  mkdir -p "$d"
  python3 supertux_bot/session.py --level data/levels/world1/welcome_antarctica.stl \
    --offscreen --turbo-hz 720 --duration 4 --goal enemies \
    --spawn-pos "${sx},${sy}" --capture "$d/video.mp4" --logdir "$d" >/dev/null 2>&1
' _ < /tmp/enemy_jobs.txt

echo "== stomp events =="
grep -h '^EVENT stomp' runs_l1_enemies/*/bot.log 2>/dev/null | wc -l
echo done
