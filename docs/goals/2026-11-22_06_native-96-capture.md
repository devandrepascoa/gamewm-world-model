# Goal v6 — ACTIVE: native 96×64/16 Hz dataset (no upscale) + DIAMOND EDM track (2026-11-22)

**Status: ACTIVE** (newest file in `docs/goals/`; supersedes `05_edm-architecture.md`).
Change vs v5: the user rejected the upscaled existing dataset; data is being regenerated natively at
96×64 / 16 Hz with the engine-synchronous 4-tick capture hook (450 runs × 128 frames = 57,600 frames
= 1 simulated hour pilot). Plan doc is `docs/plans/2026-11-22_edm96_16hz_plan_v8.md` (v8 §11 supersedes
the upscale path; v6/v7 kept for history). Code on branch `feat/edm96`.

## Binding objective (condensed)

1. RENDER: coherent frames, no checkerboard/patch seams/mean-collapse; sharpness/edge/LPIPS close to GT
   on h1–h4 and 3 s rollouts.
2. ACTION: certified engine same-state gates — real telemetry positive control, ≥50 measurable held-out
   groups after exclusion, bootstrap, tracking failures counted, ≥80% joint LEFT/RIGHT and JUMP/NOOP,
   each direction ≥0.5× engine displacement, jump excursion ≥0.5×, visible walk-left/right/jump demo.
3. STABILITY: late 3 s free MSE ≤0.088; late 5 s free MSE ≤0.80× matched GT-context-trained control;
   free/reset ≤1.5; no meltdown; report on the model's actual 16 Hz bands with paired deltas.
4. ARCHITECTURE: DIAMOND-style pixel EDM U-Net ~5.66M (vendored upstream 5bcd159: blocks/inner_model/
   denoiser/diffusion_sampler) + five-slot action adapter, 96×64 RGB, 4-frame history, 16 Hz (4 ticks),
   12 action IDs, 3 Euler baseline / 2 alternative, σ-offset noise 0.3, history corruption σ∈[0,0.06]
   conditioned, generated-history final 20%, original DIAMOND contract for quantization/feedback.
   From-scratch lineage allowed; DiT lineage remains baseline/fallback with the old checkpoint lineage rule.
5. DATA: NATIVE 96×64/16 Hz capture only (no upscaling). Engine capture every 4th tick (patched
   SUPERTUX_CAPTURE_EVERY=4, rebuilt), turbo 256 (4× wall speed), 12 action IDs held exactly 4 ticks,
   40/40/20 traversal/branch/exploration, 80/10/10 split by run, engine-synchronous alignment via
   SUPERTUX_CAPTURE_TICKS log. Pilot = 1 hour = 57,600 frames; extend to 4–8 h only if justified and
   user-approved. Dataset audit is launch-blocking (inventory/content hashes, tick deltas = 4, 12-ID
   coverage, jump/reversal eligible transitions per 5/6/7-frame clip ≥5k, horizon support).
6. MANDATORY LONG RUN: ≥6–10 h continuous on the best validated recipe after certified action + demo;
   periodic gates, pinned checkpoints, resume safety, dashboard/thermal monitoring. 80–120k updates is
   the pilot, not the long run.
7. PROCESS: gpt-6.2-sol medium reviews only (fresh sessions). Plan v8 must be approved by sol AND the
   user before training; code+dataset must pass sol review; then capture verification + hashed audit +
   VRAM/latency probes before a detached pilot. Native data generation is authorized (not training).
   Keep docs/goals/ newest-file-current and docs/investigations/ updated with every experiment,
   correction, decision, metric; withdrawn claims stay withdrawn until remeasured.
8. SCOPE: Mac/M5 pilot does not exist; 3060-only decisions; lid-close suspend disabled; detached jobs;
   dashboard up; no gate claims without held-out numbers + evaluator/manifest version.
