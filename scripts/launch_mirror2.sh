#!/usr/bin/env bash
# Launch the stage AFTER edm96_world, using what the world-coverage measurements established.
#
# Decisions and the evidence behind them:
#  * mix_l15, not mix_l9/l11/l13. Reasons, all measured:
#      - mix_l11's reversal data dilutes sprint-reversal conditioning (+5.69 dB at baseline -> +2.26),
#        so it is out;
#      - mix_l9 already showed NO held-out capability gain from 8.8 % coverage draws, so repeating it
#        answers nothing;
#      - a per-behaviour camera-pan measurement showed the LEFT behaviours are the most parked in the
#        whole coverape set: left_long 0.12, left_jump 0.23, stand_left 0.25 px/frame, against
#        stand_right 1.24. 65 % of cov_v1 is below 0.6 px/frame, so the sampler spent a third of every
#        batch on the least-moving data in the corpus;
#      - mix_l15 fixes exactly that: mirrored copies of only the runs with pan >= 0.5 (30 of 84, mean
#        pan 1.21), weighted x3 so mirrored draws are 11 % of the batch. Every leftward example it adds
#        carries ~5x the motion of the game's own leftward data.
#  * scheduled rate, because 2e-4 with no schedule cost -0.11 dB in 2.5k steps this stage.
#  * same pair_frac/strata as the live run so the only changes are the schedule and the horizon.
set -euo pipefail
R=/home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
cd "$R"
GAMEWM_ROOT=$R/data/mix_l15 PYTHONPATH=/tmp/gw-edm96/src "$R/scripts/detach.sh" /tmp/edm96_mirror2.log \
  "$R/.venv/bin/python" -m gamewm.train.edm96_train \
  --steps 150000 \
  --lr 2.5e-4 --lr-warmup-steps 500 --lr-min-frac 0.1 \
  --gen-frac 0 --feedback-frac 1.0 --history-corrupt-prob 0.375 \
  --pair-frac 0.45 --stratified-sample --strata-weights 0.30,0.20,0.30,0.20 \
  --ckpt-every 10000 --val-every 2500 --media-every 2000 --media-contexts 5 \
  --out "$R/data/ckpt/edm96_mirror2"
