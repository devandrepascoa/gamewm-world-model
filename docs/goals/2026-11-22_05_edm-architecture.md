# Goal v5 — ACTIVE: EDM architecture track + sol/user approval gates (2026-11-22)

**Status: ACTIVE** (latest file in `docs/goals/`; supersedes `04_action-first-gating.md`)
**Change vs v4:** switched the active architecture to the user-directed sharp-turn track
(DIAMOND-style pixel EDM U-Net) on the EXISTING dataset adapted to 96×64 / 16 Hz / 12 action IDs;
added explicit sol+user approval gates and withdrew pilot numbers from code with known defects.

## What changed and why

- The 48×36 EDM U-Net pilot looked much better than the DiT (one-step PSNR ~31, 5 s horizon
  stronger, LEFT/RIGHT sign-correct, p95 16 ms at 2 Euler steps), so the user directed a sharp
  turn to a faithful 96×64 / 16 Hz / 12-action / ~5.66M-param DIAMOND-style EDM U-Net.
- The user clarified the dataset should be the SAME data already built, only adapted: no new
  capture campaign; reuse `data/supertux_l1_48` runs/splits/validity with 48×36→96×64 resizing and
  20→16 Hz index resampling and 6-bit→12-ID actions.
- A sol review found real defects in the pilot implementation (attention tensor shape, Euler
  update sign/missing terminal zero, "h20" metric actually ~1 s) → those claims are WITHDRAWN
  until remeasured with corrected code.
- Review routing is now gpt-6.2-sol medium (fresh sessions); no astra sessions.
- Plan and code+dataset must pass sol review, and the user must approve the plan, before any
  training launch; then dataset audit + VRAM/latency probes.

## Full goal text (binding)

1. **RENDER**: coherent frames, no checkerboard/patch-seam artifacts, no blurry mean-collapse;
   sharpness/edge/LPIPS close to GT on h1–h4 and 3 s rollouts, on the corrected evaluator and
   representative frozen manifest.
2. **ACTION**: certified engine same-state gates — real positive control vs telemetry, ≥50 distinct
   measurable held-out groups per probe after overlap exclusion, group bootstrap, tracking failures
   counted as failures, LEFT/RIGHT ≥80% joint **and** each direction's median displacement ≥0.5×
   the matched engine observable, JUMP/NOOP ≥80% with ≥0.5× engine jump excursion, plus a demo that
   visibly walks left, walks right and jumps at the deployed settings. UNEVALUATED if unreliable.
3. **STABILITY**: 3–5 s free rollouts coherent; late 3 s free MSE ≤0.088; late 5 s free MSE ≤0.80×
   the matched GT-context-trained control; free/reset ≤1.5×; no meltdown; report absolute MSE and
   paired deltas on time bands appropriate to the model's control rate (16 Hz for the EDM track).
4. **ACTIVE ARCHITECTURE TRACK**: DIAMOND-style pixel EDM U-Net (~5.66M params: channels
   [32,64,96,128], depths [1,1,2,2], cond 192, attention in middle blocks), 96×64 RGB, 4-frame
   history, 16 Hz control (4 SuperTux logical ticks), 12 action IDs {none,left,right}×{jump held,
   released}×{action held,released}, 3 Euler steps baseline vs 2 alternative, EDM defaults with
   sigma_offset_noise 0.3, history corruption (50% clean / σ~U[0,0.06] conditioned), generated-
   history final ~20%. New from-scratch architecture lineage: it may start from its own
   checkpoints; the DiT lineage (clean60k/long5s) is the baseline/fallback and its continuation
   runs must still start from this run's checkpoints.
5. **EXISTING DATASET ONLY**: reuse `data/supertux_l1_48` (same runs, splits, validity masks) with a
   deterministic adaptation: tick-based 20→16 Hz mapping `i(k)=floor((4k+1)/3)`, nearest-neighbour
   48×36→96×64 with a pinned pixel-center convention (audit vs bilinear on sprites/edges/enemies),
   6-bit masks → 12 IDs with documented aliasing, AND validity over the full source span, action-
   constancy audit (supervise constant intervals, report mixed), lazy mmap, fail closed on missing/
   mismatched files. No new capture unless explicitly approved.
6. **MANDATORY LONG RUN**: ≥6–10 h continuous run (multi-day if slope positive) on the best
   validated architecture/recipe, after certified action + live demo; periodic gates, pinned
   checkpoints, resume safety, dashboard/thermal monitoring. 80k–120k updates is a pilot, not the
   long run.
7. **PROCESS**: all code/config/dataset/plan reviews via gpt-6.2-sol medium (fresh sessions).
   Order: plan v3 (this goal) → sol approval → **user approval** → code+dataset adaptation → sol
   review → frozen dataset audit (timing/action-constancy/resize/ID-map/split accounting) →
   VRAM/latency probes → detached pilot. Keep docs/goals/ current (newest file = active) and
   docs/investigations/ updated with every experiment, correction, decision, metric; withdrawn
   claims stay withdrawn until remeasured; report exact metrics/artifacts and never claim a gate
   without held-out numbers + evaluator/manifest version.
8. **SCOPE**: Mac/M5 pilot does not exist; 3060-only decisions (or rented CUDA if ever needed);
   lid-close suspend disabled; training detached; dashboard up.
