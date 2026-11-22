#!/usr/bin/env bash
# Sparse-cell fill: rare state-action combinations the analysis flagged
# (jump-left, walk-only, duck-move, air up/down) across grounded spawns.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

POS=$(python3 -c "import json;print(' '.join(f'{x}:{y}' for x,y in json.load(open('/tmp/spawn_positions.json')) if x>=0))")
rm -rf runs_l1_sparse && mkdir -p runs_l1_sparse

for p in jumpleft walkleft walkonly duckmove airupdown; do
  for xy in $POS; do
    for S in 1 2; do echo "$p $xy $S"; done
  done
done | xargs -P6 -n3 sh -c '
  p=$1; xy=$2; S=$3
  X=${xy%:*}; Y=${xy#*:}
  d="runs_l1_sparse/${p}_${X}_${S}"
  mkdir -p "$d"
  python3 supertux_bot/session.py --level data/levels/world1/welcome_antarctica.stl \
    --offscreen --turbo-hz 720 --duration 6 --pattern "$p" --pattern-period 24 \
    --spawn-pos "${X},${Y}" --capture "$d/video.mp4" --logdir "$d" >/dev/null 2>&1
' _

echo "sparse runs: $(find runs_l1_sparse -name video.mp4 | wc -l)"
echo done
