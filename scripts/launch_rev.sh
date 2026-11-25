#!/usr/bin/env bash
# Launch the stage AFTER edm96_world, using what the world-coverage measurements established.
#
# Decisions and the evidence behind them:
#  * mix_l16 + --mirror-prob 0.5. Reasons, all measured:
#      - mix_l11's reversal data dilutes sprint-reversal conditioning (+5.69 dB at baseline -> +2.26),
#        so it is out;
#      - mix_l9 already showed NO held-out capability gain from 8.8 % coverage draws, so repeating it
#        answers nothing;
#      - a per-behaviour camera-pan measurement showed the LEFT behaviours are the most parked in the
#        whole coverape set: left_long 0.12, left_jump 0.23, stand_left 0.25 px/frame, against
#        stand_right 1.24. 65 % of cov_v1 is below 0.6 px/frame, so the sampler spent a third of every
#        batch on the least-moving data in the corpus;
#      - a mirrored copy of the corpus is the right idea but does not fit: the corpus is 18 GB and only
#        13 GB is free, and mirroring 30 coverage runs (mix_l15) adds just +5.7 % left frames measured;
#      - mirroring is done in the sampler: with probability 0.5 a window is flipped and its LEFT/RIGHT
#        ids swapped, balancing the corpus against itself at zero disk cost. Coverage training already
#        moved RIGHT separation from +0.08 to -0.76 and KEPT it (-0.52 at 40k), so the mechanism works
#        for the direction the data supports;
#      - decomposition at 40k showed the failure is specifically LEFT from a right-facing sprint
#        (opposite-branch pan +0.27 at 30k -> -0.07 at 40k) while LEFT from a standstill stays at +0.73.
#        That is a REVERSAL, and the corpus has 1.3 per 1000 frames, so mix_l16 adds 56 runs of
#        oscillate/reverse - the only behaviours that both contain reversals and pan meaningfully
#        (0.65-0.68 px/frame).
#  * warm start from edm96_pairs/last.pt - the SAME checkpoint the edm96_world run started from, so the
#    data change and the schedule are the only differences and the comparison isolates them (an earlier
#    version of this file omitted --init-from entirely and would have trained from random init).
#  * scheduled rate, because 2e-4 with no schedule cost -0.11 dB in 2.5k steps this stage.
#  * same pair_frac/strata as the live run so the only changes are the schedule and the horizon.
set -euo pipefail
R=/home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
cd "$R"
# The edm96_world watchdog matches '--steps 150000' and would happily resume THIS run with the OLD
# configuration. Stop the previous run's protection before starting a new one.
pkill -f edm96_world_supervisor.sh 2>/dev/null || true
pkill -f world_supervisor.sh 2>/dev/null || true
pkill -f world_watchdog.sh 2>/dev/null || true
pkill -f edm96_world_watchdog.sh 2>/dev/null || true
sleep 2
if pgrep -f "edm96_world_watchdog.sh" > /dev/null; then
  echo "ERROR: edm96_world watchdog still running; refusing to launch" >&2
  exit 1
fi
# The old trainer itself must be stopped by the operator; this script only starts the new one.
if pgrep -f "[e]dm96_train --steps 150000 --lr 1.5e-4" > /dev/null; then
  echo "ERROR: edm96_world trainer still running; stop it first" >&2
  exit 1
fi
GAMEWM_ROOT=$R/data/mix_l16 PYTHONPATH=/tmp/gw-edm96/src "$R/scripts/detach.sh" /tmp/edm96_rev.log \
  "$R/.venv/bin/python" -m gamewm.train.edm96_train \
  --steps 150000 \
  --lr 2.5e-4 --lr-warmup-steps 500 --lr-min-frac 0.1 \
  --gen-frac 0 --feedback-frac 1.0 --history-corrupt-prob 0.375 \
  --pair-frac 0.45 --stratified-sample --strata-weights 0.30,0.20,0.30,0.20 \
  --mirror-prob 0.5 \
  --init-from "$R/data/ckpt/edm96_pairs/last.pt" \
  --ckpt-every 10000 --val-every 2500 --media-every 2000 --media-contexts 5 \
  --out "$R/data/ckpt/edm96_rev"
