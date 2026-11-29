# 09 — Decision record (ADR-style)

D1. **Pixel-space x0-flow DiT, 1-step sampler** (not diffusion UNet/EDM). Reason: real-time
    (~18 ms/chunk) on a 6 GB 3060; direct clean-frame prediction; chunked rollout. DIAMOND's UNet/
    upsampler/RL heads are tuned to big-compute, display-resolution, RL-agent settings.
D2. **Chunked 16-context/4-target windows, 48×36 @20 fps, 6-bit masks.** Matches the game and the
    latency budget; playable action updates every 0.2 s.
D3. **116-frame windows + generated-context curriculum to depth 24** for the 3–5 s objective.
    Generated history is detached; loss on the endpoint chunk. Reason: long-horizon training
    without full backprop cost.
D4. **Post-conv seam fix rejected** after a matched 15k A/B showed no material difference. Simpler
    architecture kept.
D5. **Legacy action gate invalid → all action numbers withdrawn.** New design: same-observable
    camera-compensated player tracker; real positive control; shuffled/inverted negatives;
    ≥50 distinct measurable groups; per-direction displacement floors; frozen manifests;
    counterfactual mask swaps.
D6. **Bank production rebuilt**: scripted NOOP fork pause; per-branch own onsets; full-window mask/
    telemetry validation; group-aware splits; audit to a distinct bank. Reason: old bank
    misaligned/duplicated/unaudited.
D7. **Matched-pair action loader** (same fork state/offset/draws; LEFT/RIGHT pairs; JUMP/NOOP
    allocation; group-aware; fail closed). Reason: paired contrastive signal under a single MSE
    loss, no new architecture required.
D8. **Certification and pilot training decoupled**: pilot training needs the rebuilt bank + loader;
    only the mandatory long run is gated on certified action + visible demo.
D9. **Action base = `l1_long5s60k/final.pt`** (better short-horizon render than 60k, same lineage,
    116f/depth-24 recipe already in the weights). Action configs `l1_act5s_{gen,ctl}_v2`.
D10. **Sampler steps matter**: certify/demo at deployed steps; 4+ steps loses JUMP in current
     checkpoints. Prefer 1 step for action fidelity until a multi-step-aware recipe exists.
D11. **Do not tune the long-horizon objective before action works** (user instruction). The 6–10 h
     run will tune it inside the run; the launch is gated on jump+walking visibly working.
D12. **CSV durability: minimal append-only design.** No rewrite/trim/rotation/schema migration;
     dashboard skips unparseable rows. Reason: heuristics caused data loss; crash-edge perfection
     is not goal-critical.
D13. **Checkpoint/eval policy**: EMA at fixed steps; deterministic frozen eval noise; test split
     final-only by default; explicit ckpt rotation; step-verified checkpoint names.
D14. **Review routing**: sol-medium for reviews (current user instruction); astra-medium was used
     for the adversarial review and some fix rounds. Resets via `codex-reset`.
D15. **3060-only**: ignore Mac/M5 pilot in plans/decisions (user instruction). All runs/evaluations
     here are CUDA on the laptop.
D16. **Demo input**: latch/hold semantics, jump momentary, no toggling. Reason: OpenCV has no
     key-up; toggling made controls feel automatic/dead.
D17. **Run only from this lineage's checkpoints**; no old chained warm starts.
D18. **No gate claim without frozen evidence** (bank/ckpt sha, sampler steps, seed, cohort, PC
     verdict); stale manifests must be replaced on every exit path.
D19. **Runs are detached and resumable** (`scripts/detach.sh`, `last.pt` resume; auto-resume
     watchdog for multi-hour runs); dashboard and thermal config (firmware fans, 90 W, gaming
     profile) are part of long-run readiness.
D20. **Document investigations here** (docs/investigations/) as experiments/decisions happen;
     keep this folder current (AGENTS.md rule).

D21. **Sharp turn to a pixel EDM U-Net (DIAMOND-style) after the DiT action failure.** The
     user-directed pilot at native 48×36 with 4-frame history and 6-bit action IDs beat the DiT on
     one-step PSNR (31.0 vs ~27), 5 s rollout PSNR (19.1 vs 16.5), action differential (LEFT/RIGHT
     both sign-correct, LR contrast −16.4 px vs −4.0) and latency (p95 16 ms at 2 steps). Decision:
     continue the EDM architecture (longer run + generated-history phase) and make it the candidate
     for the mandatory 6–10 h run; the DiT lineage remains the fallback and comparison baseline.
     Details: `docs/investigations/12_sharp_turn_edm.md`.

## 2026-11-29 — latent96 and mirroring

Goal v7 uses a 2× spatial reduction and eight latent channels to protect thin pixel-art detail while fitting 96 tokens per frame. A direct comparison against native shard arrays found that the shared augmentation reversed height while remapping LEFT/RIGHT. Both new trainers use width mirroring after native sampling and verify the remap against independently derived destination IDs. The shared loader was left in its existing state.

## 2026-11-29 — residual prediction and target-only denoising

The v8 proposal keeps RGB8 information in an invertible last-frame residual transform and moves capacity into a 384-token target denoiser. A fitted second-moment basis and scale can reduce component correlations and make changes easier to model than a fixed Haar basis. Its rollout advantage is an empirical question. Generated RGB8 history addresses feedback errors, while the target-only loss puts each supervised window on the inference task. See [goal v8](../goals/2026-11-29_08_residual-world.md).

## 2026-11-29 — convolutional VAE first

Goal v9 uses a frozen 8×16×24 convolutional VAE. The earlier codec's 1.5× reduction saved little capacity relative to its reconstruction cost. At fixed v9 geometry, a small ViT would keep dynamics arithmetic unchanged but use more estimated codec training activations. The local outline prior and lower cost favor a convolutional first trial. Held-out edge PSNR and subsequent rollout fidelity will decide whether to revisit attention. See the [comparison](../vae96_design.md).

## 2026-11-29 — codec production floor by export protocol

The funder accepted the codec after inspecting worst-case reconstructions. Use 30.0 dB as a pooled and fifth-frame floor on the original mirrored Native96 test/valid export protocol. This retains a hard check on test runs and avoids converting a mean per-frame PSNR on validation into a threshold on pooled MSE. Downstream quality and latency targets carry forward. See [goal v10](../goals/2026-11-29_10_vae-codec-admission.md).

## 2026-11-29 — v10 production instrumentation and staging

The current trainer's active interval combined CPU mmap staging, VAE, EMA generation and training, so the existing utilisation samples could not identify launch overhead. Add stream timers and a bounded CPU worker with two pinned slabs to overlap mmap copying. Keep the history mixture, optimizer and thermal defaults. Defer kernel fusion and graph capture until the new per-stage evidence warrants them. See [resuming with stage timings and prefetch](../vae96_design.md#resuming-with-stage-timings-and-prefetch).

## 2026-11-29 — codec-relative short-horizon gates

The old raw RGB short-horizon thresholds could reject a perfect latent prediction because test reconstruction is around 32 dB. Keep the same numerical error budgets against reconstructed GT for the VAE dynamics, expose the reconstruction reference and relative MSE, and retain raw RGB scores for the end-to-end comparison. Rescore the U-Net against the same reference for a direct comparison of the new numbers. See [goal v11](../goals/2026-11-29_11_codec-relative-evaluation.md).

## 2026-11-29 — passive GPU telemetry

The operator removed process-side temperature aborts and all thermal pacing. The NVIDIA driver and firmware own hardware protection because they directly control clocks and emergency thresholds. The trainer observes GPU temperature and memory, warns on driver-reported thermal clock slowdown, and never changes the training schedule on that basis. See [goal v12](../goals/2026-11-29_12_passive-gpu-monitoring.md).

## 2026-11-29 — two-target VAE feedback

Port the six-frame feedback update shared by the two stronger EDM baselines. Reuse the first supervised denoise through RGB8 and the frozen VAE for the second target. Keep real-context noise on 37.5% of windows with per-slot sigma labels. Retire the VAE 80k generated-history switch and the proposed drift-only corruption. The feedback comparison isolates the second target by using the same six-frame pool and noise distribution in the one-target control. See [goal v13](../goals/2026-11-29_13_two-target-feedback.md).

## 2026-11-29 — score the deployed rollout sampler

At σ = 0.01 the step-88,000 Heun path produced 20.37 dB latent PSNR versus 41.81 dB on clean-plus-noise inputs with the same context and Gaussian noise seed. The Euler ratio and Heun derivatives were correct, and the final step to zero returns the estimate at σ = 0.01. Those inputs differ from what the denoiser sees during training. Keep one-shot generation at σ = 5 and log Heun separately under [goal v15](../goals/2026-11-29_15_deployment-rollout-eval.md).
