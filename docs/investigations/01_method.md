# 01 — Measurement philosophy, gates, and review process

## Why measurement dominated the project

Early on, the model "passed" JUMP at 98% and "failed" LEFT/RIGHT at 0%. An adversarial review
applied the same scorer to **real engine footage** and the real footage scored 7/52 JUMP and 0/50
LEFT/RIGHT. The scorer was comparing *different observables* for real and model rollouts:

- bank states were selected by the player's peak world-y excursion over 30 frames,
- but JUMP was graded by **net whole-image vertical shift** vs NOOP (the camera does not follow
  vertically),
- LEFT/RIGHT was graded by background scroll vs `0.5 * player_world_dx * 0.15 px/unit` (camera
  scroll and player displacement are different quantities; dead zones/clamps exist).

Therefore every historical action number was **withdrawn**. This is the single most important
lesson of the project: *a gate must be valid on real data before it can grade a model.*

## The certified gate (`action_gate_v2`)

Design requirements accumulated through review rounds:

1. **Same observable, real vs model**: a camera-compensated player-motion tracker is applied
   identically to real engine branch frames and to generated rollouts. Camera shift is a
   diagnostic only, never proof of control. Player position is recovered as
   `world = image − camera_content_shift`.
2. **Real positive control**: the tracker must reproduce engine telemetry on the real branch
   footage (direction, amplitude, timing) before the model is scored. Shuffled-label and
   inverted-footage controls must fail.
3. **JUMP observable**: peak upward excursion measured in the telemetry-anchored 0..30 frame
   window from the branch onset, independent of when tracking acquires; a genuine interior apex
   followed by a tracked descent is required (rise-then-plateau and still-rising-at-window-end are
   invalid); amplitude two-sided bounds; NaN can never pass or bypass.
4. **Eligibility and groups**: `audit_group` is required (duplicate/near-identical states grouped);
   ≥50 distinct **measurable** held-out groups per probe after train-overlap exclusion; group
   bootstrap, not row bootstrap.
5. **Displacement floors**: joint accuracy ≥80% **and** each direction's median displacement ratio
   ≥0.5 vs the matched engine observable (LEFT, RIGHT, JUMP separately). Accuracy and magnitude
   are reported separately; tracking failures count as failures.
6. **Frozen evidence**: every gate run writes JSON+MD+manifest with bank sha256, ckpt sha256,
   sampler steps, noise seed, cohort groups, overlap groups, PC verdict, timestamp. Early-return
   (UNEVALUATED) paths must replace/remove stale manifests.
7. **Deployed sampler**: the gate records and can use the sampler step count used in the demo
   (this mattered: at 4 steps the 60k model loses JUMP and drifts; at 1 step JUMP works).
8. **Counterfactual diagnostic**: fixed noise, same GT context **and** same generated context,
   real mask vs swapped LEFT↔RIGHT vs zero mask; RGB MSE and background deltas per probe. Branch
   GT histories already reveal the action, so generated-context swapping is the key check.

## Other evaluators

- **Render**: `quality_eval` with a representative frozen short manifest (`reports/clips_short_12.json`),
  1-step sampler, unit-range PSNR (uncapped), LPIPS on [-1,1], SSIM, moving-region grad-ratio,
  moving edge-L1, paired per-clip delta vs repeat-last with a bootstrap CI.
- **Stability**: `rollout_eval` bands h4–h20, h40–h60, h80–h100; absolute free/GT-reset MSE,
  free/reset ratio, gain CI. `drift_5s` is the late-5 s band. Report absolute MSE and paired
  deltas, **not only ratios** (the ratio improves when the GT-reset denominator improves).
- **Routine trainer metrics**: per-horizon `val_h1..h4`/`test_h1..h4`, `eval_steps` recorded,
  deterministic frozen eval noise (loss uses `eval_seed+101` generator), test split final-only by
  default, checkpoint rotation with explicit eviction.

## Review process (as practised)

- All code/config changes were reviewed by Codex on the laptop before launch.
- Model routing changed during the session: early astra-medium for adversarial/fix reviews, then
  **gpt-6.2-sol medium** for all reviews (user instruction; AGENTS.md records this).
- `codex-reset` can redeem banked usage resets (`codex-reset list`, `codex-reset reset 1 --yes`);
  quota resets are sometimes the only way to continue a review loop.
- Reviews are adversarial by design: repeatedly they reproduced counterexamples (NaN bypass,
  49-group bypass, row-id mismatch, builder skew, stale manifests, pair-cycle reset) that unit
  tests alone missed. Treat review output as evidence, not as a stamp.

## Known measurement pitfalls (do not repeat)

- Comparing a model metric against a *different* metric of the engine.
- Ratio-only drift reporting; cohort bias (e.g. all `enemies_*` clips); PSNR caps.
- Using `--limit 12` default cohort instead of the representative manifest.
- Forgetting the deployed sampler step count when certifying.
- Trusting a bank that was never audited (`audit_group`) or whose builder accepted skewed onsets.
