# GameWM Status

Action-conditioned world model for SuperTux level 1 (`welcome_antarctica`), 48×36 RGB @ 20 fps,
6-bit action masks (LEFT/RIGHT/JUMP/ACTION/DOWN/UP), pixel-space x0-flow DiT.

## Goal (acceptance)

1. **Render properly** — coherent frames, no checkerboard/patch seams, no blurry mean-collapse.
2. **Action-conditioned** — engine same-state bank: LEFT/RIGHT ≥ 80 %, JUMP/NOOP ≥ 80 %,
   ≥50 eligible distinct states, ≥ half the engine's camera-corrected displacement.
3. **Stable 3–5 s rollouts** — 3 s free MSE ≤ 0.088, 5 s ≥ 20 % better than GT-context
   control, drift ≤ 1.5×, no catastrophic meltdown.

## Current run

`l1_clean60k` — from scratch, 60k steps, batch 8, 64-frame windows, depth-11 generated-context
curriculum (start 2 500, ramp 2 000), mirror 0.5, edge loss 0.10, action dropout 0.10, t=1 25 %,
lr 2e-4 cosine, eval every 2 500. **Pinned 30k EMA at `data/ckpt/l1_clean60k_keep30k/`**
(`ckpt_0030000.pt`, `ema_030000.pt`). Run was interrupted once by a host-level kill at
~28–29k and resumed from `last.pt` (not bit-exact; same recipe/optimizer).

| step | val dB | test dB | roll5 h4 | roll5 h20 |
|---|---|---|---|---|
| 2 500 | 16.20 | 16.27 | 17.74 | 15.67 |
| 7 500 | 16.79 | 17.07 | 19.47 | 15.73 |
| 15 000 | 20.31 | 21.26 | 22.09 | 16.15 |
| 22 500 | 21.91 | 22.51 | 22.97 | 16.44 |
| 25 000 | — | — | — | — |
| 27 500 | 21.75 | 22.78 | 23.42 | 16.46 |
| **30 000** | **22.54** | **22.84** | **23.59** | 16.57 |

Run continues toward 60k; the 30k checkpoint is the pinned decision point.

### Latest trajectory (clean60k)

| step | val dB | test dB | roll5 h4 | h20 |
|---|---|---|---|---|
| 40 000 | 24.10 | 23.46 | 24.35 | 16.69 |
| 42 500 | 24.32 | 23.49 | 24.35 | 16.63 |
| 45 000 | 24.45 | 23.60 | 24.49 | 16.68 |
| 47 500 | 24.43 | 23.53 | 24.52 | 16.65 |
| 50 000 | — | — | — | — |
| 52 500 | 24.84 | 23.66 | 24.52 | 16.58 |

- render ~40k: PSNR 26.92, SSIM 0.916, LPIPS 0.030, grad 0.868
- control ~42k: JUMP **84.6%** ✅, LEFT/RIGHT **0.0%**, dx R +2.27 (exp 29.1)
- drift ~43k: late free **0.0951** (target 0.0875), free/reset **5.99×** (target 1.5), gain CI > 0

## Fixed-evaluator render reference (12 fixed clips, 5.8 s span)

Evaluator: unit-range PSNR, LPIPS on [-1,1], shared free/reset noise, CPU-generated fixed noise,
finite-LPIPS enforcement. Older numbers are not comparable.

| checkpoint | h1–4 PSNR | SSIM | LPIPS | grad-ratio | moving-edge | 1 s free | 3 s free | 5 s free |
|---|---|---|---|---|---|---|---|---|
| `l1_sharp10` (warm-started reference) | 28.48 | 0.942 | 0.014 | 0.940 | 0.066 | 20.27 | 17.44 | 16.35 |
| clean 20k | 25.25 | 0.873 | 0.046 | 0.732 | 0.103 | 19.64 | 18.33 | 17.58 |
| clean 24.5k | 25.71 | 0.887 | 0.042 | 0.794 | 0.091 | 19.78 | 18.04 | 17.83 |

## 15-chunk drift (frozen 234 val clips)

| ckpt | late free MSE | reset MSE | free/reset | late gain CI |
|---|---|---|---|---|
| 30k | 0.0919 | 0.0237 | 3.88 | [+0.0286, +0.0373] |
| 60k | 0.0953 | 0.0136 | 7.02 | [+0.0247, +0.0345] |

Prediction gates pass at both; the drift ratio worsens because GT-reset improves while
free-running stays ~0.095. This is the gap the long-horizon (116-frame/depth-24) branch targets.

## 60k final results (run complete, fixed evaluator)

- **render**: h1-h4 PSNR **27.23**, SSIM **0.922**, LPIPS **0.027**, grad-ratio 0.873, moving-edge 0.0747
- **stability**: 1 s free 20.09 dB, 3 s free 17.96 dB, 5 s free 17.52 dB; free/reset 2.17 / 8.93 / 2.48
- **control (cached 58-state bank)**: JUMP/NOOP **98.1%** (95% CI 0.94-1.00, gate PASS), LEFT/RIGHT **0.0%**
- 30k pinned checkpoint: JUMP 28.8%, render PSNR 26.37 / LPIPS 0.035
- 60k run: val ~24.8 / test ~23.6 routine (8-step sampler); final.pt step 60000

## 5 s-objective chain (armed after 60k, all from this run's checkpoints)

- 116-frame windows (5.0 s after seed), depth-24 generated-context curriculum, dose p=0.25/w=0.5
- seam A/B (post-conv vs no-conv) from pinned 30k EMA
- action+5 s A/B from pinned 30k EMA using v10 diverse banks (fresh-bank gate requires >=50 distinct)
- long-horizon continuation from the 60k EMA (15k decision pilot @5e-5; extend only if 5 s free MSE improves without render/control regression)
- evaluations: quality/LPIPS/edge, engine control (trained+fresh), free-run MSE and drift at 3 s and 5 s incl. late-5 s band h80-h100
- 116-frame smoke verified: 678,837 valid windows, aux depth 24, 0.118 s/step, 799 MB

## Drift / 3–5 s gate at clean ~37k (15-chunk, 234 frozen val clips)

- prediction gates: **pass**
- late free MSE **0.0933** (target ≤ 0.0875 — close, not passed)
- reset MSE 0.0197 → free/reset **4.73×** (target ≤ 1.5)
- late free-vs-reset gain CI **[+0.0268, +0.0364]** > 0 (improving; was ~12× earlier)

## Dashboard & repo hygiene

  so temp shows thermal pressure instead of °C); extra history charts for mem/power.
- dashboard galleries capped and uniformly sampled (first/middle/last included):
  **10 long-rollout videos, 10 step-preview videos, 20 timeline photos**; helper moved above `main()`.
  0755 dir / 0644 sample, status live/stale/missing/error, stale samples clear the value and are
  single-command supervisor (one sudo prompt, auto-picks a free local port, Ctrl-C stops both).
- `.gitignore` bare `data/` was hiding `src/gamewm/data/` — anchored to `/data/`; the whole
  `gamewm.data` subpackage (`__init__`, `action_bank`, `dataset`, `download`, `preprocess`)
  is now tracked and verified importable from a clean clone (commit `c500b1f`).
- known caveat (pre-existing): `vendor/supertux` is a gitlink without `.gitmodules`, so a fresh
  clone has an empty `vendor/supertux/` (irrelevant for training/evals; only needed to rebuild
  the engine/data).

## Control gate (cached engine bank)

| checkpoint | LEFT/RIGHT | JUMP/NOOP | model dx RIGHT (expected 29.1 px) |
|---|---|---|---|
| clean 8k | 0.0 % | 3.8 % | +0.48 |
| clean 20k | 0.0 % | 36.5 % | +2.89 |
| clean 24.5k | 0.0 % | 46.2 % | +4.6 |
| `l1_sharp10` | 0.0 % | 86.5 % | — |

**Bank coverage issue found:** the original bank's 58 step-2 prefixes are only ~19 visually
distinct states (`bank_audit`). Versioned `v10` banks use prefix-step 10, store settled engine
state (`state_x/y/on_ground/vel_x`), and are audited for duplicates/overlap before use. The
action pilots train on `l1_branch_bank_v10_distinct` (states < 48) and are confirmed on a
**fresh disjoint bank** (prefix-start 60, step 10), requiring ≥50 distinct eligible states.

## Armed pipeline (laptop, detached)

1. `keep30k` — pinned 30k checkpoint (done; `KEPT`).
2. `pipeline_after_60k.sh` — waits for 60k exit, verifies pinned 30k/60k steps, runs fixed
   quality + engine bank + 15-chunk drift on both, then seam A/B (post-conv vs no-conv, 15k
   each, warm start 30k EMA) and evaluates both.
3. `pipeline3_action.sh` — builds/audits the diverse v10 banks, trains action gen/ctl (bank
   windows: 2 slots per batch of 8, aux on 6 base slots, held-out states), scores both on the
   trained and fresh banks, runs quality/drift.
4. `pipeline2_b16.sh` — batch-16 exposure-matched branch (30k, lr 2e-4) + evals + throughput.


Private bucket `gamewm-mac`; public access disabled. Files are shared via **presigned URLs in
chat only** (never committed). Compact pilot bundle `gamewm_mac_bundle.tar` (~101 MiB: 8 train
+ 4 test runs, engine bank, frozen clip manifest) is uploaded; full dataset and

## Artifacts

- checkpoints: `data/ckpt/l1_clean60k/` (rotation), pinned `data/ckpt/l1_clean60k_keep30k/`
- evals: `reports/` (quality JSON/MD, engine bank, rollout drift)
- engine banks: `data/engine_bank/l1_branch_bank.npz` (legacy), `*_v10*.npz` (diverse)
- audit: `bank_audit` script + `reports/` bank stats

---

# Current state (2026-11-24, native 96×64 EDM pipeline)

The sections above describe the earlier 48×36 DiT pipeline. Everything below is the current one.

## Pipeline
- **Model**: 5.72 M-parameter EDM U-Net, native **96×64 @ 16 Hz**, 4-frame history, 5 action slots
  (12-id space), residual AdaGroupNorm conditioning.
- **Capture**: vendored SuperTux with `botbridge` writes one frame every **4 engine ticks** and logs
  `<engine_frame> <applied_mask>` per frame, so the action that produced each frame is observed, not
  inferred. This removed an entire class of clock/lag bugs.
- **Data**: real corpus (1,009 runs) + **54 audited counterfactual groups** (`pairs_v13`: four
  branches per group, masks verified 216/216 windows) + **84 coverage runs** (`cov_v1`) + an exact
  mirror of them (`cov_mirror`, frames flipped and LEFT/RIGHT ids swapped).
- **Mixes** (each a separate versioned root, never rebuilt in place): `mix_l9` (live), `mix_l13`
  (coverage + mirror, 13.8 % of sampled windows).

## Live run `edm96_world`
24 h budget, warm-started from `edm96_pairs/last.pt` (val 34.405 / test 33.605), `mix_l9`,
`lr 1.5e-4` (cut from 2e-4 after it measurably bled render), `pair_frac 0.45`, feedback 1.0, gen 0,
history corruption 0.375, stratified sampler `0.30/0.20/0.30/0.20`.
Log `/tmp/edm96_world.log`, watchdog + supervisor running, checkpoints every 10k.

## Measured outcome at step 20–25k
| criterion | baseline | now | verdict |
|---|---|---|---|
| rollout margin, NOOP excluded, n=54 | +3.01 dB | +3.00 … +2.86 dB | no gain |
| `rank1` among motion branches | 1.00 | 1.00 | unchanged |
| NOOP self-PSNR (static guard) | 40.87 dB | 41.92 dB | inside guard, rising |
| val | 34.405 | 34.350 | −0.055 dB, recovering |
| **LEFT from a standstill, held-out** | **+0.90 dB** | **+0.65 dB** | **no gain (retracted claim)** |

## Claims retracted this session (all recorded in `docs/WORLD_COVERAGE.md`)
1. A "+2.84 dB dose-response" for pairing — measured with a two-sample metric, gone at n=16.
2. "Coverage fixes LEFT from a standstill (+1.5…+2.1 dB)" — measured on training runs; on 16 held-out
   runs the margin is +0.65 vs the baseline's +0.90.
3. "Coverage data is 57 % static" — mean pixel difference is a bad static proxy in low-texture snow;
   coverage pans at 1.5–2 px/frame, comparable to real play.

## Findings that survived scrutiny
- The engine's camera pans **~1.5 px/frame rightward and ~0.8 leftward** (phase correlation), so
  leftward camera motion barely exists in play. That, not a model defect, is why LEFT "walks off
  screen" in the demo.
- Sprint-reversal conditioning was **already strong** at baseline (+5.69 dB) and coverage reversal
  data **diluted** it (+2.26), so reversal data is excluded from the next run.
- Render cost of the coverage mix is **≈0.11 dB**, stable across 8- and 32-window protocols.

## Next
`scripts/launch_mirror.sh`: `mix_l13` (mirrored coverage, the one untested lever with a measured
mechanism) + `--lr-warmup-steps 500 --lr-min-frac 0.1`. Judge it on the **held-out** set
`data/holdout_cov` (16 runs never trained on), not on coverage runs that are in the mix.
