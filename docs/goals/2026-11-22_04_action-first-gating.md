# Goal v4 — ACTION FIRST: jump + walking must work before the long run (2026-11-22)

**Status: ACTIVE** (latest file in `docs/goals/`).
**Change vs v3:** the mandatory long run stays required, but is **hard-gated** on visible action
control. Added the certified action gate definition, per-direction displacement floors, and the
live-demo requirement.

## What changed and why

User observed in the live demo: JUMP "works" but LEFT/RIGHT does nothing — and clarified this must
be fixed first: "we need at least jump and walking working before moving up." So the long
run/scaling is gated on visible action control, not merely on recipe evidence. The demo's
sampler steps and input handling were also found to matter (4+ steps loses JUMP; play.py toggled
bits), so deployment conditions are part of the goal.

## Full goal text (binding)

1. **RENDER**: coherent frames, no checkerboard/patch-seam artifacts, no blurry mean-collapse;
   sharpness/edge/LPIPS close to GT on h1–h4 and in 3 s rollouts, measured on the representative
   frozen render manifest with the corrected evaluator.
2. **ACTION** (certified): `action_gate_v2` EVALUATED with real positive control PASS on the
   held-out cohort; **LEFT/RIGHT joint accuracy ≥80% AND each direction's median displacement
   ratio ≥0.5** vs the matched engine observable; **JUMP/NOOP ≥80% with ≥50% of the engine jump
   excursion**; ≥50 distinct measurable held-out groups per probe after train-overlap exclusion;
   group bootstrap CIs; tracking failures count as failures; frozen manifests (bank/ckpt sha,
   sampler steps, noise seed, cohort).
   **Plus a demo that visibly walks left, walks right and jumps** in the live game (latch input,
   deployed sampler steps recorded). "Visible" means the user can see directional world/player
   motion, not a 1 px nudge.
3. **STABILITY**: coherent 3–5 s free rollouts; late 3 s free MSE ≤0.088; late 5 s free MSE
   ≤0.80× the matched GT-context-trained control; free/reset drift ≤1.5× in late bands
   (h4–h20, h40–h60, h80–h100); no meltdown; degradation beyond 5 s acceptable.
4. **MANDATORY LONG RUN (required, but hard-gated):** at least one continuous 6–10 h training run
   (multi-day if slope positive). **It must not start until jump and walking visibly work and the
   certified action gate passes** (no "best available recipe" fallback). Periodic gates at pinned
   checkpoints, resume safety, dashboard/thermal monitoring.
5. **Scope:** assume the Mac/M5 pilot does not exist; all training/experiments/scaling decisions are
   3060-only (or a rented CUDA GPU if ever needed).
6. **Lineage:** new runs only from this run's checkpoints (pinned 30k EMA / 60k final / later
   this-run checkpoints); never warm-start from old chained runs; every run trains/evaluates the
   3–5 s objective.
7. **Process:** review every code/config change before launch (current routing: gpt-6.2-sol
   medium); detached jobs; dashboard up; no gate claim without certified measurement and exact
   numbers/artifacts; withdrawn claims stay withdrawn until re-measured.
8. **Long-horizon objective tuning** happens inside the mandatory long run itself; do not
   pre-constrain/over-tune it before action works (user instruction).

## Success criteria summary

- A checkpoint + sampler that passes both certified action probes and visibly walks/steers/jumps.
- Render and 3 s/5 s stability metrics within the thresholds above on representative held-out
  cohorts.
- A completed 6–10 h run (and preferably the resulting checkpoint) meeting those gates, with
  reports/artifacts committed.
