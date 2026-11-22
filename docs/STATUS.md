# GameWM Status

Action-conditioned world model for SuperTux level 1 (`welcome_antarctica`), 48×36 RGB @ 20 fps,
6-bit action masks (LEFT/RIGHT/JUMP/ACTION/DOWN/UP), pixel-space x0-flow DiT.

## Goal (acceptance)

1. **Render properly** — coherent frames, no checkerboard/patch seams, no blurry mean-collapse.
2. **Action-conditioned** — engine same-state bank: LEFT/RIGHT ≥ 80 %, JUMP/NOOP ≥ 80 %,
   ≥50 eligible states, ≥ half the engine's camera-corrected displacement.
3. **Stable 3–5 s rollouts** — 3 s free MSE ≤ 0.088, 5 s ≥ 20 % better than GT-context
   control, drift ≤ 1.5×, no catastrophic meltdown.

## Current run

`l1_clean60k` — from scratch, 60k steps, batch 8, 64-frame windows, depth-11 generated-context
curriculum (start 2 500, ramp 2 000), mirror 0.5, edge loss 0.10, action dropout 0.10, t=1 25 %,
lr 2e-4 cosine, eval every 2 500.

| step | val dB | test dB | roll5 h4 | roll5 h20 |
|---|---|---|---|---|
| 2 500 | 16.20 | 16.27 | 17.74 | 15.67 |
| 5 000 | 16.40 | 16.80 | 18.65 | 15.63 |
| 7 500 | 16.79 | 17.07 | 19.47 | 15.73 |
| 10 000 | 18.48 | 18.71 | 20.84 | 15.86 |
| 12 500 | 19.62 | 20.54 | 21.60 | 16.05 |
| 15 000 | 20.31 | 21.26 | 22.09 | 16.15 |
| 17 500 | 22.07 | 21.78 | 22.36 | 16.27 |
| 20 000 | 21.21 | 22.14 | 22.69 | 16.38 |

## Fixed-evaluator reference (12 fixed clips, 5.8 s span)

Evaluator fixes (unit-range PSNR, LPIPS on [-1,1], shared free/reset noise) — older numbers
are not comparable.

| checkpoint | h1–4 PSNR | SSIM | LPIPS | grad-ratio | moving-edge | 1 s free | 3 s free | 5 s free |
|---|---|---|---|---|---|---|---|---|
| `l1_sharp10` (warm-started reference) | 28.48 | 0.942 | 0.014 | 0.940 | 0.066 | 20.27 | 17.44 | 16.35 |
| clean 17k | 23.91 | 0.888 | 0.068 | 0.653 | 0.117 | 19.5 | 18.6 | 17.4 |
| clean 20k | 25.25 | 0.873 | 0.046 | 0.732 | 0.103 | 19.64 | 18.33 | 17.58 |

## Control gate (cached engine bank, 58 states)

| checkpoint | LEFT/RIGHT | JUMP/NOOP | model dx RIGHT (expected 29.1 px) |
|---|---|---|---|
| clean 8k | 0.0 % | 3.8 % | +0.48 |
| clean 20k | 0.0 % | 36.5 % | +2.89 |
| `l1_sharp10` | 0.0 % | 86.5 % | — |

## Armed pipelines (laptop, detached)

1. `keep30k` watcher — pins the 30k checkpoint before rotation.
2. `pipeline_after_60k.sh` — waits for 60k exit, verifies pinned steps, runs fixed-evaluator
   quality + engine bank + 15-chunk drift on 30k and 60k, then seam A/B (post-conv vs
   no-conv, 15k each, warm start 30k EMA) and evaluates both.
3. `pipeline3_action.sh` — after seams: action-data A/B (bank-mined balanced windows,
   2 bank slots per batch of 8, aux on 6 base slots) with held-out states ≥ 48, 15k each.
4. `pipeline2_b16.sh` — after action: batch-16 exposure-matched branch (30k, lr 2e-4) plus
   evals and throughput report.

## M5 Pro (48 GB) offline pilot

See [M5_PRO_PLAN.md](M5_PRO_PLAN.md) — codex-approved manual 1-hour capacity/patch pilot,
GPU-only (MPS refused CPU fallback), portable validation, partial/final result commits.

## Artifacts

- checkpoints: `data/ckpt/l1_clean60k/` (pinned 30k in `data/ckpt/l1_clean60k_keep30k/`)
- evals: `reports/` (quality JSON/MD, engine bank, rollout drift)
- engine bank: `data/engine_bank/l1_branch_bank.npz` (58 states × 4 branches, real footage)
