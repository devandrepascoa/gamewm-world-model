#!/usr/bin/env bash
# Goal v6 launch: diffusion-forcing transformer, one run.
set -euo pipefail
R=/home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
cd "$R"
# the previous run's protection must die first, matched by its REAL filenames
pkill -f world_supervisor.sh 2>/dev/null || true
pkill -f world_watchdog.sh 2>/dev/null || true
pkill -f edm96_world_watchdog.sh 2>/dev/null || true
pkill -f edm96_world_supervisor.sh 2>/dev/null || true
pkill -f edm96_bal_watchdog.sh 2>/dev/null || true
pkill -f edm96_bal_supervisor.sh 2>/dev/null || true
sleep 2
if pgrep -f "[e]dm96_train" > /dev/null; then
  echo "ERROR: a trainer is still running; refusing to launch" >&2
  exit 1
fi
GAMEWM_ROOT=$R/data/mix_l16 PYTHONPATH=/tmp/gw-edm96/src "$R/scripts/detach.sh" /tmp/dit96_v6.log \
  "$R/.venv/bin/python" -m gamewm.train.dit96_train \
  --steps 1000000 \
  --lr 2e-4 --lr-warmup-steps 5000 --lr-min-frac 0.1 \
  --micro-batch 4 --grad-accum 2 \
  --mirror-prob 0.5 --strata-weights 0.30,0.20,0.30,0.20 \
  --ckpt-every 10000 --val-every 2500 \
  --probe-every 500 --probe-data "$R/data/holdout_cov,$R/data/supertux_l1_96_cov_v7" \
  --out "$R/data/ckpt/dit96_v6"
