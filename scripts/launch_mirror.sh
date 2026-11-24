#!/usr/bin/env bash
# Launch the stage AFTER edm96_world, using what the world-coverage measurements established.
#
# Decisions and the evidence behind them:
#  * mix_l13, not mix_l9 and not mix_l11. Reasons, all measured:
#      - mix_l11's reversal data dilutes sprint-reversal conditioning (+5.69 dB at baseline -> +2.26),
#        so it is out;
#      - mix_l9 already showed NO held-out capability gain from 8.8 % coverage draws, so repeating it
#        answers nothing;
#      - mix_l13 adds a MIRRORED copy of every coverage run (frames flipped, LEFT/RIGHT ids swapped,
#        verified exact: dx +0.022 -> -0.022 on the same frame pair). Mirroring converts rightward
#        dynamics, which the camera renders at ~1.5 px/frame, into leftward ones of identical
#        statistics - which normal play never produces (leftward pan is ~0.8 px/frame and the corpus
#        is R/L 5.7). That is the one untested lever with a measured rationale.
#  * scheduled rate, because 2e-4 with no schedule cost -0.11 dB in 2.5k steps this stage.
#  * same pair_frac/strata as the live run so the only changes are the schedule and the horizon.
set -euo pipefail
R=/home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
cd "$R"
GAMEWM_ROOT=$R/data/mix_l13 PYTHONPATH=/tmp/gw-edm96/src "$R/scripts/detach.sh" /tmp/edm96_mirror.log \
  "$R/.venv/bin/python" -m gamewm.train.edm96_train \
  --steps 150000 \
  --lr 2.5e-4 --lr-warmup-steps 500 --lr-min-frac 0.1 \
  --gen-frac 0 --feedback-frac 1.0 --history-corrupt-prob 0.375 \
  --pair-frac 0.45 --stratified-sample --strata-weights 0.30,0.20,0.30,0.20 \
  --ckpt-every 10000 --val-every 2500 --media-every 2000 --media-contexts 5 \
  --out "$R/data/ckpt/edm96_mirror"
