#!/usr/bin/env bash
# Laptop-side val monitor: appends each NEW val row once to /tmp/world_vals.txt; stops at 20k or on
# trainer death. Runs detached so it survives the agent's ssh session.
R=/home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
OUT="$R/data/ckpt/edm96_world/metrics.csv"
OUTF=/tmp/world_vals.txt
LASTROW=""
for i in $(seq 1 400); do
  ROW=$(python3 - "$OUT" <<'PY'
import csv, sys
try:
    rows = [r for r in csv.DictReader(open(sys.argv[1])) if r.get("val_psnr")]
except FileNotFoundError:
    rows = []
if rows:
    r = rows[-1]
    print(r["step"], r["val_psnr"], r["test_psnr"])
PY
)
  if [ -n "$ROW" ] && [ "$ROW" != "$LASTROW" ]; then
    echo "$(date -u +%H:%M) val $ROW" >> "$OUTF"
    LASTROW="$ROW"
  fi
  STEP=$(echo "$ROW" | cut -d' ' -f1)
  if [ -n "$STEP" ] && [ "$STEP" -ge 20000 ]; then
    echo "$(date -u +%H:%M) monitor stop at $STEP" >> "$OUTF"
    exit 0
  fi
  if ! pgrep -f '[e]dm96_train' > /dev/null; then
    echo "$(date -u +%H:%M) TRAINER_DOWN" >> "$OUTF"
    exit 1
  fi
  sleep 120
done
