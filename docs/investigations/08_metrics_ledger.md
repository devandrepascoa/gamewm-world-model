# 08 — Metrics ledger (with evaluator provenance)

Only cite a number with its evaluator/protocol. If the protocol is not listed, treat it as unknown.

## Checkpoints of the lineage

| name | init | steps | recipe | notes |
|---|---|---|---|---|
| `l1_clean60k` | scratch | 60,000 | 64-frame windows, depth-11 gen-context, lr 2e-4 cosine, batch 8 | pinned 30k EMA; final.pt = 60k |
| `l1_seam_postconv` | 30k EMA | 15,000 | 116f/depth-24, post_conv | seam A/B arm |
| `l1_seam_noconv` | 30k EMA | 15,000 | 116f/depth-24, no post_conv | seam A/B arm |
| `l1_long5s60k` | 60k final | 15,000 | 116f/depth-24, 2 bank slots, lr 5e-5 | current best short-horizon base; h20 flat |

All from this run's lineage only. Old chained warm starts are forbidden.

## clean60k (routine trainer metrics, 8-step sampler for val/test; fixed-clip 1-step for quality)

- Final val PSNR 24.8, test 23.6 (8-step sampler, arbitrary windows).
- Quality (fixed 12-clip cohort, 1-step): PSNR 27.23, SSIM 0.922, LPIPS 0.027, moving-edge
  0.0747. Cohort caveat: all `enemies_*`; old cohort.
- Action (invalid scorer, withdrawn): JUMP 98.1%, LEFT/RIGHT 0%.
- Drift (15-chunk): free 0.0953, reset 0.0136, ratio 7.02; absolute free MSE worsened vs 30k
  (0.0919 → 0.0953, +0.00335, CI [0.00198, 0.00505]).

## Seam A/B (corrected evaluator, representative 12-clip manifest)

| metric | postconv | noconv |
|---|---|---|
| 1-step PSNR | 25.90 | 25.85 |
| SSIM | 0.8778 | 0.8763 |
| LPIPS | 0.0467 | 0.0477 |
| h1–h4 edge-L1 | 0.0288 | 0.0290 |
| moving grad-ratio | 0.6385 | 0.6413 |
| 3 s free MSE (free/reset ratio) | 0.0897 (7.82) | 0.0898 (8.08) |
| 5 s free MSE (ratio) | 0.0640 (3.55) | 0.0625 (3.46) |

Decision: drop post-conv (differences within noise).

## long5s60k pilot (routine trainer metrics)

- Final (15k): val 24.51, test 23.68; h1–h4 27.23/25.38/23.95/22.73.
- roll5 PSNR: h4 24.62, h8 21.28, h12 19.57, h16 17.99, h20 16.53 (60k baseline h20 16.56).

## Action probes (legacy bank, 12 states, shared noise; diagnostic only)

| ckpt | steps | jump |dy| vs noop | LR contrast (right−left bg dx) | first-chunk dx |
|---|---|---|---|---|---|
| 60k | 1 | 3.39 vs 0.27 (+3.12) | −2.71 (wrong sign) | ~+0.03/−0.08 |
| 60k | 4 | 0.14 vs 0.36 (−0.21) | +4.75 (drift) | — |
| long5s | 1 | 3.08 vs 0.46 (+2.62) | −3.95 | — |
| long5s | 4 | 0.21 vs 0.15 (+0.06) | +1.72 | — |

Real engine (legacy bank): left ~−0.33 px (broken footage), right +13.66 px.

## Bank data

- Legacy: 58 states, ~19 visually distinct, all branches sliced at LEFT onset → unusable for
  certification.
- v10 aligned banks (train/fresh): built with fork-pause onsets, per-branch slicing, audited
  `audit_group`, ≥50 distinct target; used by the action pilot and certified gate.

## Gate/evaluator provenance rules

- Every number must name: ckpt, split, protocol (sampler steps, chunk/horizon bands, clip manifest),
  noise/seed, cohort, and evaluator version.
- No accuracy claim without `action_gate_v2` EVALUATED (real PC PASS, ≥50 measurable groups,
  per-direction ≥0.5 displacement floors) and a frozen manifest.
- Render numbers must come from `quality_eval` with `--render-clips-file reports/clips_short_12.json`
  and paired repeat-last delta CI.
- Stability numbers must include absolute free MSE + gain CI + late-band (h80–h100) values.


## EDM U-Net sharp-turn pilot (`data/ckpt/edm_unet_pilot`, native 48x36, 4-frame history)

| step | one-step PSNR | free-roll h4 | h8 | h12 | h16 | h20 |
|---|---|---|---|---|---|---|
| 3k | 26.12 | 21.63 | — | — | — | 15.48 |
| 6k | 28.20 | 23.12 | — | — | — | 17.97 |
| 9k | 29.79 | 24.35 | 22.12 | 20.95 | 20.07 | 18.96 |
| 12k | 30.40 | 25.10 | 22.38 | 21.52 | 20.32 | 18.98 |
| 15k | 30.75 | 25.72 | 22.98 | 22.15 | 20.50 | 19.09 |
| 18k | 31.01 | 26.06 | 23.35 | 22.20 | 20.55 | 19.08 |
| 24k | 31.68 (probe) | 26.06 | — | — | — | 19.08 |

Action @24k (5 held-out bank contexts, 1 s, 3 Euler steps): LEFT bg +2.57 px (5/5 sign),
RIGHT −13.79 px (5/5), NOOP ~0, contrast −16.36 px; 2-step contrast −15.85 px.
Latency batch 1: 2 steps p50 15.5/p95 16.1 ms; 3 steps p50 23.1/p95 23.2 ms.
Artifacts: `samples/` (1 s clips, `long_*` 3 s rollouts, PNG grids), `action_diff.json`,
`metrics.csv` rows, H.264 videos.

## 2026-11-29 — latent96, goal v7

The native eligibility audit found 310,150 train and 13,545 held-out five-frame windows. The new tokenizer has 183,668 trainable parameters and the world model has 2,874,368. The local attempt failed at CUDA initialization. See [protocol and status](../latent96_design.md).

At roughly 7,000 updates the user reported 0.058 s/update, 59 °C, 200 MiB peak reservation and 57 MiB allocated from the laptop run's runtime.json, with microbatch 4 × accumulation 2 and 480 tokens per window. The checked-in writer uses current allocation for mem_used_mb and the most recent update for s_per_step. The user reported 39.2 dB reconstruction and up to +3.9 excess kurtosis for the learned codec. The exact checkpoint and clip manifest for those measurements were not supplied.

## 2026-11-29 — residual world model, goal v8

The design has 31,287,280 parameters and 12,288 target tokens/update. Forecasts are 4.5–5.0 GiB peak reservation, 0.52 active and 0.64 wall s/update, and roughly 264k–400k updates in 48–72 h. V8 laptop throughput, memory and quality are pending measurement. Match the prior U-Net against the same pixel denoise protocol (35.13 dB) and free-rollout frames 1–5 (34.5, 33.5, 31.7, 25.2, 23.1 dB). See [goal v8](../goals/2026-11-29_08_residual-world.md).

## 2026-11-29 — VAE latent world model, goal v9

The architecture has 932,524 codec parameters, 67,281,376 dynamics parameters and 96 tokens per prediction. A synthetic CPU CLI run completed two updates, with finite h1–h4 metrics, 48-frame rollouts, three on-disk dashboard artifacts and a step-2 checkpoint. Its timing, quality and zero VRAM figures are fixture outputs. Native codec qualification and GPU throughput, memory, latency and quality are pending. See the [run note](../vae96_design.md).

The codec run finished at 25,000 updates with 31.35 dB on train-run validation windows, its best logged score. The selected `data/ckpt/vae96/codec.pt` scored 29.80 dB pooled, 29.77 dB at frame five and 24.94 dB on edges over 128 seeded held-out windows and their mirrors. Per-channel excess kurtosis was 0.35, 2.67, -0.35, 1.84, -0.24, 1.61, 1.45, 1.21. The codec missed the 35 dB production gate. The matching manifest listed 1,032,809 raw frames across 958 runs, with 791,273 codec-eligible train-only frames.

## 2026-11-29 — accepted codec and v10 admission

The non-smoke step-128,000 export measured 32.10 dB pooled, 32.07 dB at frame five and 27.26 dB on edges across 1,280 clean RGB8 round trips. The user reported 34.97 dB mean per-frame PSNR on 2,400 unmirrored `valid_val` frames. The GPU smoke profile reports 0.313 s/update including reporting, 2,620 MiB peak reserved, 75 °C max sampled, and 153.2 ms batch-one p95 against a 62.5 ms budget.

A paired BF16 RGB8 rescore of this checkpoint gave 32.11 dB pooled and 32.98 dB mean per-frame on the fixed test originals. Their mirrors scored 32.08 and 32.95 dB. A seeded 2,400-frame train/valid_val sample gave 34.11 dB pooled and 35.19 dB mean per-frame. The split and PSNR reduction explain the observed gap. Mirroring changed the pooled export result by about 0.01 dB.

## 2026-11-29 — production stage-timing baseline

The 500 production rows ending at step 2,974 showed 0.114 s active and 0.136 s wall medians, with 0.117 s active and 0.290 s wall means. The observed active fraction was 40.4%, before report time. These rows precede the prefetch and timing changes. GPU speedup and post-change thermal behavior are unmeasured.

## 2026-11-29 — evaluation protocol v11

The pre-change reports contain raw RGB metrics only. A new report includes per-clip codec ceiling, codec-relative dynamics PSNR, headroom and the normalized gate flags. The measured codec reference cited for the change was roughly 32 dB on pooled held-out test frames and 35.08 dB on the train-split comparison. The exact new ceilings are computed on the actual evaluated windows. The first resumed GPU report under this protocol is pending.

## 2026-11-29 — pre-restart baseline for v12

The existing paced v11 production run averaged 0.11178 s active and 0.27390 s wall per update on steps 10,001–10,500. The step-10,500 report took 6.618 s. With clock speed and report cost held fixed, removing the waits projects about 0.125 s/update including reports for this early-phase mix, versus the measured paced 0.287 s/update including reports. This is an estimate from the live run, pending the first unpaced GPU report. Removing only the former 85% duty delay implies 15% less update wall time or 17.6% more updates per second when cooldown is absent.

## 2026-11-29 — five-context dashboard parity

The scratch VAE renderer matched all 38 filenames from `edm96_bal` step 2,000, including the current manifest and legacy aliases. Preview and train GT run/start pairs matched the legacy manifest. FFprobe verified every MP4 at 16 Hz, with 48 frames for full clips and 12 for shorts. CPU data loading and writing with stub predictions took 5.0 s. Full GPU report cost remains unmeasured. See [the media protocol](../vae96_design.md#five-context-dashboard-media).

## 2026-11-29 — v13 pre-migration baseline

Logged branch counts (log rows rather than individual updates) are all feedback for `edm96_world` (2,457) and `edm96_bal` (2,400). `edm96_long` logged 991 feedback, 3,024 ordinary and 120 generated rows. The balanced run reached 35.126 dB one-step validation PSNR. Five complete VAE production reports through step 40,500 had median 0.170 s/update including reporting, with 0.036 s forward, 0.067 s backward and 20.96 s/report. Adding one backward and forward plus about 0.005 s in codec work projects 0.278 s/update. The earlier rollout-calibrated Gaussian replacement was withdrawn as a training recipe. The two-target forecast and long-horizon benefit await GPU measurement.

## 2026-11-29 — v14 VAE player on RTX 3060 Laptop

Step-88,000 EMA, frozen test run `runs_l1_fixed_dirjump_5750_1` start 644, seed 1234, 48 fixed RGB8 replay frames per schedule, GPU shared with the v13 trainer. Snapshot-to-headless-present p50/p95 in ms, unpaced presented FPS and fraction over 62.5 ms were 41.7/50.9, 23.4, 0% at one evaluation, 60.3/73.2, 16.2, 18.8% at two, 81.7/96.3, 11.7, 100% at three, and 164.0/194.5, 6.0, 100% at seven. Full clip raw RGB PSNR was 26.70, 26.81, 26.79 and 20.18 dB. At h48 one evaluation preserved the road and igloo, and the seven-call run visibly drifted. Each setting's first frame matched the evaluator byte-for-byte. The separate paced scripted-input test produced 48 H.264 frames at 16 Hz with 6 late presentations, 15.75 presented FPS and 64.2 ms p95. The GPU control probe from the same right-moving seed measured opposite late pan signs (LEFT +0.093 and RIGHT −0.599 screen px/frame over the last eight frames). See [the demo note](../vae96_design.md#playable-vae96-demo).

## 2026-11-29 — v15 sampler diagnosis and matched replay

On the 48-target frozen clip at step 88,000, teacher-forced latent PSNR (unit peak) from the Heun path versus direct clean-plus-noise inputs was 27.15/27.58 at σ=5, 27.64/28.13 at 1.291684, 25.97/30.63 at 0.200739 and 20.37/41.81 at 0.01. Heun's own Euler predictors at the last three positive nodes scored 27.75, 27.96 and 25.60 dB. The solver and terminal step were left intact. The step-88,000 closed-loop PSNR reproduced 26.70, 26.81, 26.79 and 20.18 dB for 1/2/3/7 evaluations. At step 94,500 the same clip scored 26.59, 26.91, 26.90 and 21.38 dB, with concurrent p95 times 34.9, 46.1, 174.3 and 413.3 ms. GPU latency varied across schedules because the training process remained active.

The matched panel covered eight Native96 test runs and 384 predicted frames per model. All runs were also test-split in the archived U-Net dataset manifest. Pooled raw / codec-relative PSNR was 18.17 / 18.34 dB for step-94,500 VAE96 one-shot, 20.70 / 20.70 for step-60,000 `edm96_bal`, and 17.99 / 18.03 for step-60,000 `edm96_world`. Pooled codec ceiling was 32.55 dB. The scratch evaluator wrote 38 media artifacts. Its frozen single-clip deployment rollout gate passed while the historical Heun gate and one-step matched denoise gate failed. The eight-clip comparison is a separate instrument; it does not change the frozen release gate.

[Measured results, checkpoint hashes and clip starts](artifacts/v15_vae96_rollout_audit.json)
