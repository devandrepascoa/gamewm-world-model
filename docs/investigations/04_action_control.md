# 04 — The LEFT/RIGHT failure: evidence, hypotheses, plan

## Symptom

In the live demo JUMP visibly works (mostly) but LEFT/RIGHT does nothing. Moving is the primary
thing the user wants; "jump works" is not enough.

## Evidence gathered (60k checkpoint, cached legacy bank, 12–20 states)

| branch | real engine dx | model dx (1 step) | model first-chunk dx |
|---|---|---|---|
| LEFT | −0.33 px (old-bank left footage is broken/misaligned) | +0.35 px | +0.03 |
| RIGHT | +13.66 px | −2.46 px (wrong sign) | −0.08 |
| JUMP | −1.06 px | −0.18 px | +0.10 |
| NOOP | −1.17 px | −0.65 px | +0.01 |
| right−left contrast | — | −2.81 px | — |

Interpretation: the model produces essentially **zero horizontal motion even in the first
chunk** — not an autoregressive-collapse problem, a supervision/conditioning problem.

### Sampler-step discovery (important)

| ckpt | steps | JUMP |dy| vs NOOP | LR contrast |
|---|---|---|---|
| 60k | 1 | +3.12 px | −2.71 (wrong sign) |
| 60k | 4 | −0.21 (jump gone) | +4.75 (both drift right) |
| long5s | 1 | +2.62 | −3.95 |
| long5s | 4 | +0.06 (jump gone) | +1.72 |

At 4+ steps the model loses JUMP and produces action-agnostic drift. The live demo defaulted to
4–6 steps → "it jumps automatically / arrows dead". **Certify and demo at 1 step** (or whatever
is deployed and reported explicitly).

### Demo input bug

`play.py` toggled action bits per key event (`mask ^= bit`). OpenCV has no key-up events, so
repeated keydowns flip bits, taps stick on, holds flicker. This alone makes jump look automatic
and arrows unresponsive. Fixed in `fix/play-input` (latch semantics: movement held while key
repeats, jump momentary, overlay shows mask).

## Hypotheses and status

| # | Hypothesis | Status |
|---|---|---|
| H1 | Gate invalid (cross-observable) → numbers unusable | **Confirmed** (real footage failed its own gate) |
| H2 | Bank data misaligned/duplicated → no usable LR supervision | **Confirmed** (all branches sliced at LEFT onset; ~19 distinct states; LEFT footage ~0 dx) |
| H3 | Chunk-level action conditioning too weak (one mask per chunk) | Not yet tested (deferred; model already sees 4 ordered masks per chunk) |
| H4 | Pixel MSE averages weak motion toward still | Plausible; motivation for displacement loss |
| H5 | Sampler step count hides action response | **Confirmed** (JUMP at 1 step, gone at 4) |
| H6 | Demo input toggling makes controls feel dead/automatic | **Confirmed** (play.py bug) |
| H7 | Long-horizon fine-tune degraded action response | Not confirmed: long5s at 1 step still shows JUMP contrast +2.62 |

## Plan v3 (sol-approved) — action first, long run gated

See `docs/ACTION_PLAN.md` for the authoritative version. Summary:

### Step 0 — certified measurement + diagnostics (no retraining)
- Bank round-9 fixes (gate manifests on every exit, ratio CI, EVALUATED semantics, loader sidecar +
  pair cycle, builder strict fork state) → sol approval → merge.
- Rebuild/audit aligned v10 banks; run `action_gate_v2` on the pinned 60k at the deployed sampler
  steps; report LEFT/RIGHT separately with displacement ratios and coverage.
- Counterfactual diagnostic (fixed noise): real vs swapped vs zero mask on the SAME GT context and
  the SAME generated context; per-chunk pulse offsets; 4 seeds. Flat response = weak action use.
- Path ablations: action channels vs action MLP; 1 vs 4 steps; guidance w=0/1/2/4 as
  extrapolation from NOOP (stopgap only if it produces real motion without artifacts).

### Step 1 — aligned-bank pilot (the actual training fix)
- Matched L/R pairs from the same fork state, same noise/timestep/offset, 2 bank slots per batch
  (fixed JUMP/NOOP allocation across calls); group-aware splits; fail-closed on unaudited banks.
- 0 vs 2 bank rows from the same starting checkpoint (`l1_long5s60k/final.pt`), matched LR/steps/
  generated-context; gen vs ctl arms.
- Advance only if signed LEFT/RIGHT displacement improves on paired held-out groups and each
  direction's median reaches ≥50% of the matched engine observable; drop if train-only or render/
  stability regress.

### Step 2 — supervision/conditioning only if masks change output but pixels stay still
- Small bank-only **output-space displacement loss** at t=1 (signed terrain dx on textured regions /
  calibrated player displacement), NOT an action-prediction head and NOT whole-frame phase
  correlation.
- If path ablation shows masks barely influence output: zero-mask-centered embedding gain first,
  then a small target-local residual/FiLM with equivalent init.
- Per-frame action conditioning/finer temporal patches only if a pulse test demonstrates an
  offset-specific failure. Drop any variant whose gain disappears in free RGB rollouts.

### Step 3 — mandatory 6–10 h run (hard-gated)
Launch only after certified action pass (both probes, both directions, ≥50 groups, frozen
manifests) **and** visible walking/jumping in the demo, plus render/edge/LPIPS tolerances and no
stability regression. Then 6–10 h with the best recipe from this run's checkpoints; extend to
multi-day if the slope is positive.

## What not to repeat

- Do not retrain on the legacy bank; do not certify with the legacy scorer.
- Do not judge LEFT/RIGHT with a background-scroll-only metric (parallax/dead zone/clamp).
- Do not conclude "action works" from JUMP alone.
- Do not accept EVALUATED with a sub-floor direction or <50 measurable groups.
