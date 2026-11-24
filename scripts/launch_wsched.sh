#!/usr/bin/env bash
# Launch the stage AFTER edm96_world, using what the world-coverage measurements established.
#
# Decisions and the evidence behind them:
#  * mix_l9, NOT mix_l11. Sprint-reversal conditioning was already strong at baseline (+5.69 dB) and
#    coverage reversals diluted it (+2.26 dB for +0.8 dB of absolute fidelity), so more reversal data
#    is not the lever. mix_l9 gives the standstill-reversal win without that cost.
#  * scheduled rate, because 2e-4 with no schedule cost -0.11 dB in 2.5k steps this stage.
#  * same pair_frac/strata as the live run so the only changes are the schedule and the horizon.
set -euo pipefail
R=/home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
cd "$R"
GAMEWM_ROOT=$R/data/mix_l9 PYTHONPATH=/tmp/gw-edm96/src "$R/scripts/detach.sh" /tmp/edm96_wsched.log \
  "$R/.venv/bin/python" -m gamewm.train.edm96_train \
  --steps 150000 \
  --lr 2.5e-4 --lr-warmup-steps 500 --lr-min-frac 0.1 \
  --gen-frac 0 --feedback-frac 1.0 --history-corrupt-prob 0.375 \
  --pair-frac 0.45 --stratified-sample --strata-weights 0.30,0.20,0.30,0.20 \
  --ckpt-every 10000 --val-every 2500 --media-every 2000 --media-contexts 5 \
  --out "$R/data/ckpt/edm96_wsched"
