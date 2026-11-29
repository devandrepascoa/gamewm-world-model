# Goal v9 VAE and dynamics run note

A 932,524-parameter convolutional VAE compresses 96×64 RGB into 8×16×24, a 6× scalar reduction. Its overlapping filters and subpixel decoder can share one-pixel outline detectors across tile and sprite positions. Attention can help with distant structure. At this resolution the quality gap could be small, and the convolution recommendation rests on its local prior and estimated training cost. The 67,281,376-parameter dynamics model sees 96 tokens in either design at fixed geometry.

| At 96×64, same latent shape | V9 conv | Estimated ViT, four blocks per side, width 96 |
|---|---:|---:|
| Parameters | 0.933M | 0.907M |
| BF16 layer-output footprint at batch 32 | 42 MiB | 168 MiB |
| 25k updates at 85% duty and 1–2 effective TFLOP/s, excluding reporting | 0.33–0.65 h | 0.45–0.90 h |
| Batch-one decoder arithmetic | 0.53 GFLOP | 0.57 GFLOP |

These are architecture calculations. Activation estimates exclude workspace and other saved tensors. Decoder arithmetic gives about 0.53 vs. 0.57 ms at 1 effective TFLOP/s before launch and transfer overhead. Neither decoder p95 nor thin-edge PSNR has been measured on the laptop. LoopVAE reports 32.54 vs. 31.43 dB for CNN vs. ViT at the same latent shape on ImageNet-256. Oasis selected ViT+DiT for scaling and its Transformer ASIC. ViTok reports efficient attention-based reconstruction on 128p video. Those results are from different data and operating points. The deciding SuperTux comparison is paired RGB8 PSNR on held-out one-pixel outlines over free-rollout frames 1–5, with the same latent shape, DiT, rollout seeds, and total laptop wall time. [LoopVAE](https://arxiv.org/html/2609.11516v1) · [Oasis](https://oasis-model.github.io/) · [ViTok](https://proceedings.mlr.press/v267/hansen-estruch25a.html)

## Run sequence

Run on the laptop with code from `/tmp/gw-edm96` and data, outputs, and the venv in the main gamewm checkout. Use the selected step-128,000 codec in `data/ckpt/vae96/codec.pt`. It scored 32.10 dB pooled, 32.07 dB at frame five and 27.26 dB on edges on the mirrored Native96 test/valid export self-test. The v10 production gate requires at least 30.0 dB on both pooled and fifth-frame scores. `latest.pt` contains resumable codec training state.

The 20-update dynamics smoke includes two minutes of steady-load warmup below, plus pool construction, measurement, media and checkpoint writes. Allow several minutes and watch the log.

```bash
cd /tmp/gw-edm96
export PYTHONPATH=src
gamewm_root="$HOME/Documents/deepseek-harness/default-workspace/gamewm"
codec="$gamewm_root/data/ckpt/vae96/codec.pt"
smoke_dir="$gamewm_root/data/ckpt/vae96_smoke"
test -s "$codec" && scripts/detach.sh /tmp/vae96-smoke.log "$gamewm_root/.venv/bin/python" -m gamewm.train.vae96_train --root "$gamewm_root" --out "$smoke_dir" --codec "$codec" --smoke --profile-seconds 120
```

The first successful profiling JSON reports `active_s_per_update` and `peak_reserved_mib`, with early and late timings. The final `profile.json` includes `wall_s_per_update_with_reporting`, peak sampled device use, max sampled temperature and batch-one p95. Check the 5-, 6- and 7-frame pool audit, step-20 metrics, both 48-frame H.264 videos and the PNG grid before production.

Use 44 h of dynamics for the two-day plan or 68 h for the three-day plan, allowing up to four hours for the codec. For production, set `codec` to the qualified export and use `smoke_dir` from a smoke with that codec. The formula reserves an hour and allows 5% headroom against measured wall time. Production preflight runs again at actual batch 32 and can refuse the deadline if the chosen count no longer fits. A failed preflight requires a fresh run directory if it left files. An interrupted production run resumes by keeping the same root and output arguments and passing `--resume` in place of the codec, hours and steps arguments. It preserves the checkpoint's deadline, step budget, codec and optimizer state.

```bash
campaign_hours=44
campaign_steps=$("$gamewm_root/.venv/bin/python" -c 'import json,sys; t=json.load(open(sys.argv[1]))["wall_s_per_update_with_reporting"]; print(int(0.95 * (float(sys.argv[2])-1) * 3600 / t))' "$smoke_dir/profile.json" "$campaign_hours") &&
scripts/detach.sh /tmp/vae96-production.log "$gamewm_root/.venv/bin/python" -m gamewm.train.vae96_train --root "$gamewm_root" --out "$gamewm_root/data/ckpt/vae96_production" --codec "$codec" --hours "$campaign_hours" --steps "$campaign_steps"
```

## Verification status

The CPU CLI test runs the production entry point with synthetic data, a tiny model and codec, two optimizer updates, real metrics, on-disk checkpoints and all three dashboard media files. It substitutes CUDA admission, telemetry and latency. Prior CPU checks covered full-size batch-one model backward, codec math and calibration, action alignment and mirroring, sampler feedback and tiny optimizer resume. The real native data preflight, CUDA BF16 and fused attention, batch-32 memory, thermal duty, measured throughput and full CUDA resume remain unverified. Compare against the U-Net and run the action and stability gates in [goal v10](goals/2026-11-29_10_vae-codec-admission.md) before a playability claim. The certified action runner is absent from this checkout.

## Resuming with stage timings and prefetch

The VAE detach path gives the trainer the process-log filename. The trainer checks the run directory before opening a log and checks again under its run lock. Launch rejection goes to stderr. Admitted launches append to the process log. Resume reconciles CSV and sample rows to the last checkpoint. Save a copy of the current logs before stopping a run if you want to retain the uncheckpointed tail for diagnosis.

After the old trainer exits, resume with the same run directory, deadline, codec, optimizer and update budget. `--skip-preflight` skips timing admission and keeps deadline and step-budget enforcement. `--force` only affects throughput admission when preflight runs.

```bash
cd /tmp/gw-edm96 && env PYTHONPATH=src scripts/detach.sh /tmp/vae96-world-v12-resume.log \
  "$HOME/Documents/deepseek-harness/default-workspace/gamewm/.venv/bin/python" \
  -m gamewm.train.vae96_train \
  --root "$HOME/Documents/deepseek-harness/default-workspace/gamewm" \
  --out "$HOME/Documents/deepseek-harness/default-workspace/gamewm/data/ckpt/vae96_world" \
  --resume --skip-preflight --force
```

`log.csv` keeps its original six columns. At each 500-update or final report, appended columns show the mean per-update time in staging, codec encode and corruption, self-forcing, denoiser forward and backward, gradient clipping and optimizer step, and EMA. Staging includes exposed CPU wait and H2D stream time. GPU stages use CUDA event elapsed time and can include idle gaps within a stage. `host_gap_s_per_update` is remaining active wall time outside the measured stages. This is a residual and does not measure all CPU launch overhead. `report_wall_s` covers evaluation, media, metrics, checkpoint and runtime writes. `timing_updates` counts new updates since the last timed report, so the first row after a restart can summarize a partial interval. Use `wall_with_reporting_s_per_update` from a full timed window to size a new run. This measures elapsed wall time through report and checkpoint serialization. The old CSV wait columns remain and read zero on new rows.

One CPU worker fills the other pinned slab while the current batch runs, preserving the sampler and recording NumPy RNG only through consumed batches. It adds about 4.9 MiB of pinned host memory. Expect up to roughly 10 ms saved per active update if the old staging wait was at least that long. Under the previous 85% duty policy that would have saved about 12 ms of wall time before cooldown and reporting. The GPU savings remain unmeasured.

[Goal v12](goals/2026-11-29_12_passive-gpu-monitoring.md) observes GPU temperature and memory through NVML. The driver and firmware own hardware protection because they directly control clocks and emergency thresholds. The trainer has no temperature abort, cooldown waits, duty-cycle sleeps or thermal tuning flags. Warnings use the driver’s thermal clock reasons, with a host-specific 87 °C warning reference if those reasons are unavailable. Missing NVML telemetry is logged and training continues. Resume ignores temperature-pacing settings in older checkpoints.

## Codec-relative step reports

[Goal v11](goals/2026-11-29_11_codec-relative-evaluation.md) makes a clean RGB8 round trip through the frozen codec the reference for dynamics fidelity. The evaluator keeps all raw scores and uses the same 48 generated frames and existing GT | model media. Historical metrics rows retain their values, with blank cells for the new columns until the first evaluation after resume.

- Matched and native one-step scores share `val_codec_ceiling_psnr`. The new metrics are `val_dynamics_psnr`, `val_dynamics_h1`–`val_dynamics_h4`, `val_headroom_db`, `native_dynamics_psnr`, `native_dynamics_h1`–`native_dynamics_h4`, and `native_headroom_db`.
- Rollout metrics are `rollout_codec_ceiling_psnr`, `rollout_dynamics_psnr`, and `rollout_headroom_db`. At horizons 1, 2, 3, 4, 5, 16, 32 and 48 the corresponding names are `rollout_codec_ceiling_hN_psnr`, `rollout_dynamics_hN_psnr`, and `rollout_headroom_hN_db`.
- `val_dynamics_gate_pass` requires 35.13 dB averaged over the four matched noise probes. `rollout_dynamics_gate_pass` requires 34.5, 33.5, 31.7, 25.2, and 23.1 dB at free-rollout frames 1–5. Both flags use PSNR against codec-reconstructed GT and are reported as 0 or 1. They do not stop training.
- The ceiling is PSNR of codec GT against raw GT. Headroom is `10 log10(1 + dynamics MSE / max(codec MSE, 1e-12))`. Lower is better, with 0 dB for a perfect codec-target prediction and about 3.01 dB when dynamics and codec MSE are equal. PSNR caps zero error at a finite 126.02 dB.
- Raw scores support an end-to-end RGB comparison. A direct comparison of codec-relative scores requires rescoring the U-Net predictions against the same codec GT on the same inputs. The published U-Net PSNR cannot be converted by subtracting a ceiling in dB.

## Five-context dashboard media

The VAE world trainer writes the full EDM preview set every 500 updates. Media uses the same selector as `edm96_bal`: take the first five usable runs from the reserved test preview cohort in cohort order, or sorted test names when the cohort is absent. Pick the earliest in-range start with mixed slots allowed. The training GT clips use the first five usable sorted training runs. The scored VAE rollout keeps its own existing window, sampler seed, and metrics.

Each preview context writes a labelled `compare_stepNNNNNNN_ctxK_3s.mp4`, test `gt_NNNNNNN_ctxK_3s.mp4`, model `long_NNNNNNN_ctxK_3s.mp4`, `short_NNNNNNN_ctxK_12f.mp4`, `short_model_NNNNNNN_ctxK_12f.mp4`, `stepNNNNNNN_ctxK_3s_grid.png`, and the separate `train_gt_NNNNNNN_ctxK_3s.mp4`. Context 0 supplies `step_NNNNNNN_s0.mp4` and `.png` aliases. The latest `media_manifest.json` records run and action-window provenance. A scratch render matched all 38 filenames from `edm96_bal` step 2,000 and selected the same ten run/start pairs.

The renderer batches the five preview contexts at each of the 48 rollout steps. Both shorts are cut from existing frames, and the GT-only files require no model calls. CPU reading and encoding of the full set with stub predictions took 5.0 s. A conservative planning estimate for the full trainer report is about 39 s, based on the previous 11 s report plus 5 s writing and five serial 48-frame rollouts at the recorded 94.5 ms batch-one p95. Real batched GPU cost is pending the next restarted report.

## V13 two-target feedback

[Goal v13](goals/2026-11-29_13_two-target-feedback.md) supersedes the earlier history schedules in this note. Resume the production checkpoint with the usual `--resume --skip-preflight --force` invocation. The first resumed report records feedback fraction 1 and updates the pool audit to length six. The existing deadline and 400,000-update cap carry over.

For the feedback ablation, preserve a copy of the same **pre-migration** checkpoint in a separate control run directory. Resume that copy with the same arguments plus `--feedback-frac 0`. Keep the control directory and process log distinct. Match elapsed training GPU time from the fork point using the active plus reporting wall times in the two logs. Save paired checkpoints near 2,000 and 5,000 feedback updates. Both branches use 37.5% corruption and the same native six-frame window pool. The one-target branch uses its first GT target only. The already migrated checkpoint records the fraction and rejects changing it on a later resume.

Use the paired VAE-only rollout check with paths to those two checkpoints. The JSON includes fixed test run names and starts, both step counts, the h1 delta, free and GT-reset MSE, and the rollout screen. Apply the existing certified action checks separately before the retain/drop decision.

```bash
env PYTHONPATH=src scripts/detach.sh "$PAIR_LOG" "$PYTHON" -m gamewm.scripts.vae96_feedback_check --root "$REPO" --feedback "$FEEDBACK_CKPT" --control "$CONTROL_CKPT" --out "$PAIR_JSON"
```

## Playable VAE96 demo

The developer player opens from the laptop's graphical session. Use ←/→ to move, Space to jump and A for action. Up/down latch for the overlay; the 12-ID model does not consume those bits. R resets the seed context and noise, and Q/Escape exits. `--keep-seed-actions` preserves the seed frames' producing actions. Keep batch one and use `--fps 8` for a short concurrent demo. The model then advances at up to eight frames per wall second. Omit the cap for 16 Hz.

```bash
cd /tmp/gw-edm96
REPO="$HOME/Documents/deepseek-harness/default-workspace/gamewm"
env PYTHONPATH=src "$REPO/.venv/bin/python" -m gamewm.scripts.vae96_play --root "$REPO" --ckpt "$REPO/data/ckpt/vae96_world/latest.pt" --keep-seed-actions --fps 8
```

The loader checks the checkpoint against the native manifest and compares its frozen codec tensor hash with the sibling `vae96/codec.pt`. Use `--codec` for an export elsewhere. For a pinned checkpoint supply `--checkpoint-sha256` or a trusted `<ckpt>.sha256` sidecar. Legacy exports do not carry their own whole-file checksum. With a moving `latest.pt` and no trusted expected checksum, the player reports the digest of the exact inode it loaded.

To compare schedules on identical actions and noise, use headless evaluator replay. All four outputs contain 48 frames with no timing-dependent action skips. The miss share is the proportion of frames whose snapshot-to-encoder latency exceeded 62.5 ms. The headless path uses rendering plus MP4 submission in place of a physical display flip.

```bash
env PYTHONPATH=src scripts/detach.sh /tmp/vae96-player-measure.log "$REPO/.venv/bin/python" -m gamewm.scripts.vae96_play --root "$REPO" --ckpt "$REPO/data/ckpt/vae96_world/latest.pt" --steps all --headless --measure --seconds 3 --out /tmp/vae96-replay.mp4 --report-json /tmp/vae96-replay.json
```

One evaluation retained the sprite, ground and igloo through the tested rollout with 26.70 dB pooled raw PSNR and 24.80 dB over the last second. Two and three evaluations were within 0.12 dB overall and missed the time budget more often. Canonical v13 dashboard and gate measurements still use Heun. Select `--steps 7` to compare with them and `--eval-clip` to replay the frozen clip with any single setting.

## Deployment-aligned rollout evaluation

V15 supersedes the earlier seven-call primary reporting convention in this note. The one-shot conditional generator uses the EDM-trained network at σ = 5 and passes its output through the frozen RGB8 codec. The archived seven-call integration is unchanged. Euler mixes `D(x,σ)` and `x` with weights `1−σ_next/σ` and `σ_next/σ`. Heun averages slopes at the old state and the Euler predictor. At the terminal step, Euler to zero returns the last denoised estimate up to floating-point roundoff. Low-sigma model inputs can still contain errors accumulated along the deterministic sampler trajectory.

Under teacher forcing on the 48-frame step-88,000 frozen clip, pooled latent PSNR (unit peak convention) from the accepted Heun trajectory was 27.15, 27.64, 25.97 and 20.37 dB at σ = 5, 1.291684, 0.200739 and 0.01. Direct denoising of clean-plus-noise targets with the paired Gaussian epsilon gave 27.58, 28.13, 30.63 and 41.81 dB. Training draws clean-plus-noise target states, including a 10% point mass at σ = 5. At σ = 0.01, the input skip coefficient is 0.9996 and the network output coefficient is about 0.01. Errors in that state largely survive the terminal denoise. This experiment measures reconstruction under shared context and noise and does not establish that the learned conditional distribution is deterministic.

The step report adds `rollout_deploy_psnr`, `rollout_deploy_dynamics_psnr`, `rollout_deploy_headroom_db`, their horizon variants, the call count and the deployment gate. New `rollout_heun_*` fields label the previous sampler explicitly. Existing unprefixed rollout fields and gate remain Heun aliases. Keep the same deployment score definition throughout an ablation and compare historic Heun only to Heun. The shared codec-reference PSNR stays in the existing ceiling fields. The dashboard labels its two raw PSNR traces separately. The current process picks up the new report after a normal resume, with no checkpoint conversion.

One-shot and both archived U-Nets use actual closed-loop RGB8 rollout on the same test clips and destination actions. For each model, pool squared errors across runs and pixels before converting to PSNR. Codec-relative PSNR uses the same decoded VAE reconstruction of each GT frame as the reference for all three models. The common seed integers are the same per clip and horizon. Each model draws noise in its own representation.

Run the diagnostic and the paired comparison as separate detached inference jobs. Use a stable checkpoint copy and separate output paths. The frozen latency replay still uses `vae96_play --steps all --headless --measure`.

```bash
env PYTHONPATH=src scripts/detach.sh "$AUDIT_LOG" "$PYTHON" -m gamewm.scripts.vae96_sampler_audit --root "$REPO" --ckpt "$VAE_CHECKPOINT" --codec "$REPO/data/ckpt/vae96/codec.pt" --out "$AUDIT_JSON"
env PYTHONPATH=src scripts/detach.sh "$PAIR_LOG" "$PYTHON" -m gamewm.scripts.vae96_matched_rollout --root "$REPO" --ckpt "$VAE_CHECKPOINT" --codec "$REPO/data/ckpt/vae96/codec.pt" --unet "$REPO/data/ckpt/edm96_bal/last.pt" --unet "$REPO/data/ckpt/edm96_world/last.pt" --out "$PAIR_JSON"
```
