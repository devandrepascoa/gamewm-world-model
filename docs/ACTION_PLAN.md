# LEFT/RIGHT action-control fix plan (v2, sol-reviewed constraints)

## User goal (hard requirements)

1. RENDER: coherent frames, no seams/checkerboard/blur; sharpness/edge/LPIPS close to GT on h1-h4
   and 3 s rollouts.
2. ACTION: certified engine same-state gates must pass - **LEFT/RIGHT >=80%** and
   **JUMP/NOOP >=80%** over >=50 distinct measurable held-out state groups with >= half the
   engine's displacement, plus a demo that visibly obeys actions.
3. STABILITY: coherent 3-5 s free rollouts (late 3 s free MSE <=0.088; late 5 s >=20% better than
   GT-context control; drift <=1.5x; degradation beyond 5 s acceptable).
4. **MANDATORY LONG RUN**: at least one continuous 6-10 h training run is a required deliverable
   (extend to multi-day if the slope is positive) - but only AFTER jump and walking visibly work.
5. Assume the Mac/M5 pilot does not exist (3060-only decisions); new runs start only from this
   run's checkpoints; no gate claim without the certified measurement.

## Sequencing rule

**Action first, long run second.** We need JUMP and LEFT/RIGHT working (certified + demo) before
"moving up" to the mandatory long run / scaling. The long run remains a required deliverable, but
it is gated behind the action gates, not merely the action recipe evidence.

## Diagnosis (honest state)

- JUMP works reliably in the live demo; LEFT/RIGHT does not.
- Old measurements are withdrawn: the cached-bank scorer compared non-matching observables (real
  engine footage failed its own gate) and the bank had ~19 visually distinct states with all
  branches sliced at the LEFT onset.
- The model already receives four ordered action masks per chunk (6 channels per target frame plus
  a flattened action embedding into every DiT block), while the demo/gate often repeat one mask
  per chunk - conditioning capacity exists, but the training signal may not force motion.
- "~5% background-shift magnitude" mixes camera dead zone/delay/bounds/parallax with player
  displacement; a 1-step MSE sampler can also average weak motion toward still.
- The pinned 60k config had no action-bank mix; the old bank's role in the 60k failure is
  unsubstantiated. Bank data only enters the action recipes (e.g. l1_act5s_*).

## Plan (revised order; every code/config change reviewed before launch)

### Step 0 - certified measurement + cheap inference diagnostic (no retraining)
- Finish bank round-7 (NaN-bypass fix), sol approval, merge.
- Rebuild/audit the v10 banks with the fixed builder (shared pre-fork context, per-branch own
  onsets, full-window mask validation, group-aware split, frozen manifest; verify one-frame
  pulse alignment a[f] -> f+1).
- Run `action_gate_v2` on the **pinned 60k EMA**: honest JUMP/LEFT/RIGHT baseline.
- Paired inference diagnostic on a small development cohort with identical contexts/noise:
  LEFT, RIGHT, zero-action, swapped masks; report signed player-world displacement, screen-space
  player motion and terrain scroll SEPARATELY; first chunk vs GT-reset chunks vs free rollout;
  onset lag; sampler steps 1 vs 4; action-channel vs action-MLP ablation (zero each path);
  inference guidance sweep w=0/1/2/4 on the SAME noisy input (x0_uncond + w*(x0_cond-x0_uncond)).
- Decision: if matched-context action differences are near zero -> data/supervision problem; if
  first chunk moves but free rollout collapses -> autoregressive feedback; if 4 steps alone fix it
  -> sampler; keep guidance only as a stopgap if both directions gain real motion on unseen states
  without ghosting/excess scroll/JUMP or 5 s drift regressions (and latency fits).

### Step 1 - aligned bank pilot (data fix, hours)
- Build a small aligned pilot bank: ~120 train / 80 fresh state budgets but only a small subset for
  the pilot; constant-action branches with verified shared pre-fork context (do not default to
  LEFT's context), persisted actual transition masks, one-frame pulse checks at all chunk offsets.
- `ActionBankDataset`/loader: matched group/window sampling so LEFT/RIGHT/JUMP/NOOP of the SAME
  state land in the same batch (paired MSE under the existing objective).
- Compare **0 vs 2 bank rows** from the same pinned EMA with matched LR/steps/generated-context.
  Test 4/8 slots only if 2 help and render/stability hold.
- Advance if signed LEFT and RIGHT displacement improve on paired held-out groups and median
  direction reaches >=50% of the matched engine observable; drop if gains only on train states or
  render/stability regress.

### Step 2 - supervision/conditioning change only if Step 0/1 show masks change output but motion
### stays weak
- Small bank-only output-space displacement loss at t=1 (signed terrain dx on reliable textured
  regions / calibrated player displacement) - NOT an action-prediction head.
- If mask interventions barely change outputs: zero-mask-centered embedding gain first, then a
  small target-local residual/FiLM ablation with equivalent init.
- Extra action tokens / finer temporal patches only on a demonstrated within-chunk failure.
- Drop any variant whose gain disappears in free RGB rollouts.

### Step 3 - MANDATORY 6-10 h long run (required deliverable; after action gates work)
- Best validated recipe (action working + long-horizon objective strengthened: higher
  generated-context probability/weight, full-depth draws, optionally 136-156-frame windows for a
  7-8 s reach), 6-10 h from this run's checkpoints only.
- Periodic gates at pinned checkpoints (render, certified action, absolute free MSE/drift at 3 s
  and 5 s incl. h80-h100); dashboard + thermal monitoring; resume safety.
- Extend to multi-day only if final slope is positive and the long-run gates hold.

### Fallbacks
- More real leftward/reversal/left-jump footage; higher action-bank fraction; per-frame action
  conditioning; capacity only if an ablation justifies it.
- If action gates still cannot pass, keep the mandatory long run scheduled with the best available
  recipe (it is a separate deliverable) but do not claim action success.

## Measurement rules
- No claim without `action_gate_v2` gate_status=EVALUATED, real positive control PASS on the
  held-out cohort, >=50 distinct measurable groups per probe after exclusions, group bootstrap,
  model tracking failures counted as failures, frozen bank/noise manifests, and a preregistered
  magnitude criterion reported separately from accuracy.
- Withdrawn numbers stay withdrawn; report paired deltas on dev cohort, final claim on untouched
  confirmation; re-run demo evidence after each step.
