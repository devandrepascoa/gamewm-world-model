# Handover — world-coverage stage (2026-11-24, ~21:00)

Written so a fresh session can pick this up without re-deriving anything. Everything here is backed by
a measurement recorded in `docs/WORLD_COVERAGE.md` or `docs/STATUS.md`.

## What is running
`edm96_world`: 24 h budget, 150,000 steps, from `edm96_pairs/last.pt`, on `data/mix_l9`, `lr 1.5e-4`,
`pair_frac 0.45`, feedback 1.0, gen 0, corruption 0.375, stratified `0.30/0.20/0.30/0.20`.
Checkpoints every 10k in `data/ckpt/edm96_world/`; log `/tmp/edm96_world.log`.
Protection: `/tmp/edm96_world_watchdog.sh` (5-min, resume-only) and `/tmp/world_supervisor.sh`
(relaunches the watchdog). The resume path has been tested by actually running it.

## How to check it in one command
    ssh laptop 'tail -1 .../edm96_world/log.csv; tail -1 /tmp/edm96_world_watch.log; nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader'

## Result so far (30k checkpoint, largest samples available)
| metric | baseline 60k | 30k | verdict |
|---|---|---|---|
| rollout margin, NOOP excluded, n=54 | +3.01 dB | +2.96 dB | unchanged |
| rank1 among motion branches | 1.00 | 1.00 | unchanged |
| NOOP self-PSNR (static prior) | 40.87 dB | 40.88 dB | unchanged |
| val (8-window protocol) | 34.405 | 34.296 | −0.11 dB, inside tolerance |
| LEFT from a standstill, **held-out** | +0.90 dB | +0.90 dB | unchanged |

**Appearance metrics: null result.** Doubling leftward sampling to 29 % of draws moved none of them.

**But motion was NOT null, and appearance metrics cannot see it.** Command-minus-opposite camera pan on
held-out runs, 32 steps, three independent noise seeds:

| branch | baseline | coverage 30k | verdict |
|---|---|---|---|
| stand_right | +0.08 / −0.14 / +0.19 (≈ 0) | **−0.80 / −0.77 / −0.72** | **fixed**: from no directional motion to 0.76 px/frame in the commanded direction (~45 % of GT) |
| stand_left | mean 0.73 | mean 0.73 | unchanged |

That asymmetry is exactly what the pan data predicts: the coverage runs that move are the rightward
ones, the leftward ones are parked. Measure motion with
`python supertux_bot/cf_pan_eval.py --data data/holdout_cov --ckpt <ckpt> --steps 32 --limit 12
--noise-seed <seed>` and vary the seed - a single draw is not enough.

## Why (measured, not hypothesised)
Camera pan, by phase correlation: `stand_right` **1.24** px/frame, `stand_left` **0.25**,
`left_long` **0.12**. 65 % of `cov_v1` is below 0.6 px/frame. In real play it is 1.5 (right) vs 0.8
(left). Leftward windows carry 4–5x less motion, so more of them is more of the same weak signal.

## The one untested fix (final configuration)
`scripts/launch_rev.sh` — `data/mix_l16` + `--mirror-prob 0.5` + warmup/cosine, writing to
`data/ckpt/edm96_rev`. Smoke-tested end to end (10 steps, checkpoint written).

Why this shape, all measured:
- the 40k decomposition localised the failure to **LEFT from a right-facing sprint** (the opposite
  branch's pan fell +0.27 → −0.07 while LEFT from a standstill held at +0.73 and RIGHT held at −0.52);
- that case is a **reversal**, supplied by the corpus only 1.3 times per 1000 frames, so `mix_l16` adds
  56 runs of `oscillate`/`reverse` — the only behaviours that both contain reversals and pan
  meaningfully (0.65–0.68 px/frame). Sampler-verified at 5.8 % of draws;
- **mirroring** supplies the full-quality leftward motion the game cannot (it pans left at 0.25–0.8
  px/frame against 1.2–1.5 right), balancing batches to R/L 1.03 at zero disk cost;
- **warmup + cosine**, because an unscheduled 2.5e-4 cost −0.11 dB in 2.5k steps in the current run.

**Judge it on `data/holdout_cov`** (16 runs, never in any mix). `stage_report.py` now defaults to it, and
use `cf_pan_eval --noise-seed` with at least two seeds — PSNR-style metrics are blind to motion and a
single draw hid the RIGHT effect once already.

## Mistakes already made — do not repeat
1. Evaluating on runs that are in the training mix (produced a retracted +1.5…+3.02 dB claim).
2. Reporting a metric from n=2 or n=40 as if it were precise (produced a retracted +2.84 dB claim and a
   false "static data" alarm). At n=40 the noise is ±0.3–0.5 dB; use n=54 for the rollout matrix.
3. Mean pixel difference is not a motion measure in a low-texture scene — use `mean_pan()`.

## Useful commands
    python supertux_bot/stage_report.py --ckpt <ckpt> --run edm96_world
    python supertux_bot/cf_rollout_eval.py --pairs data/supertux_l1_96_pairs_v13 --ckpt <ckpt> --groups 54 --steps 8
    python supertux_bot/cf_stand_eval.py --data data/holdout_cov --ckpt <ckpt> --steps 48 --limit 10
    python supertux_bot/psnr_probe.py --data data/mix_l9 --ckpt <ckpt> --batch 32
