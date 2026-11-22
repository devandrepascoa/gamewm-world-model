# LEFT/RIGHT action-control fix plan (v3, sol-approved with required edits)

## User goal (hard requirements)

1. RENDER: coherent frames, no seams/checkerboard/blur; sharpness/edge/LPIPS close to GT on h1-h4
   and 3 s rollouts.
2. ACTION: certified engine same-state gates pass - **LEFT/RIGHT >=80%** (joint) with **each**
   direction reaching >=50% of its own engine displacement, and **JUMP/NOOP >=80%** with >=50% of
   the engine jump excursion, over >=50 distinct measurable held-out groups per probe, plus a demo
   that **visibly** walks left, walks right and jumps (same-seed reset + left/right reversal +
   applied masks recorded).
3. STABILITY: coherent 3-5 s free rollouts; late 3 s free MSE <=0.088; late 5 s free MSE <=0.80x
   the matched GT-context-trained control's free-outcome MSE; free/reset drift <=1.5x in late
   bands; no meltdown; degradation beyond 5 s acceptable.
4. **MANDATORY LONG RUN**: at least one continuous 6-10 h run is a required deliverable (multi-day
   extension if slope positive). **It is a hard-gated launch: it does not start until one pinned
   EMA + sampler passes both certified action probes AND visibly walks/steers/jumps in the live
   demo.** No "best available recipe" fallback.
5. Assume the Mac pilot does not exist (3060-only decisions); new runs only from this run's
   checkpoints; no claim without certified measurement.

## Diagnosis (honest state)

JUMP works reliably in the demo; LEFT/RIGHT does not visibly move. Prior measurements are
withdrawn (the cached-bank scorer compared non-matching observables; real engine footage failed
its own gate; the bank had ~19 visually distinct states with all branches sliced at the LEFT
onset). The model already receives four ordered masks per chunk (6 channels per target frame plus a
flattened action embedding into every DiT block), but the demo/gate often repeat one mask per
chunk - conditioning capacity exists, yet the training signal may not force motion. "~5%
background-shift magnitude" conflates camera dead zone/delay/bounds/parallax with player
displacement, and 1-step MSE sampling can average weak motion toward still. The pinned 60k config
had no action-bank mix; the old bank's role in the 60k failure is unsubstantiated.

## Plan (sol-approved order; every change reviewed before launch)

### Step 0 - certified measurement + cheap inference diagnostics (no retraining)
- Bank round-7: fix NaN bypass (finite upward excursion independent of apex), 50% per-direction
  displacement floors, deployed-sampler step count (`--steps`, demo uses 4), tracking failures
  counted as failures, frozen gate manifest (bank/ckpt sha, steps, noise seed, cohort groups),
  explicit train-overlap exclusion, counterfactual mode.
- Sol approval -> merge -> rebuild/audit v10 banks with the fixed builder (shared pre-fork context,
  per-branch own onset, full-window mask validation, group-aware split, frozen manifest, pulse
  checks for a[f] -> f+1 at all chunk offsets).
- Run `action_gate_v2` on the pinned 60k EMA at BOTH 1 and the deployed sampler steps; report
  LEFT and RIGHT separately, per-direction displacement ratios, coverage and tracking failures.
  This is the honest baseline; no training needed.
- Counterfactual diagnostic (fixed noise): per selected chunk, evaluate (a) real mask, (b) swapped
  LEFT<->RIGHT mask, (c) zero mask on the SAME GT context and the SAME generated context; report
  RGB MSE deltas and background dx/dy, 4 fixed seeds, pulse offsets. Branch GT histories already
  reveal the action, so generated-context swapping is the key check. Flat response = weak action
  use.
- Sampler/path ablations: 1 vs 4 steps; zero the action-channel path vs zero the action-MLP path;
  guidance sweep w=0/1/2/4 as extrapolation from NOOP on the same noisy input. Guidance keeps a
  stopgap only if both directions gain real motion on unseen states with no ghosting/excess
  scroll/JUMP or drift regression and acceptable latency. If 4 steps alone pass certification and
  the live demo at usable latency, skip training pilots.

### Step 1 - aligned-bank pilot (data fix, hours)
- Small aligned pilot bank (capture budget ~120 train/80 fresh; pilot uses a subset): constant
  LEFT/RIGHT/JUMP/NOOP branches with VERIFIED shared pre-fork context (not LEFT's prefix by
  default), finite state at fork, NOOP anchored to the verified fork tick, persisted actual
  transition masks (round-trip through the loader), pulse alignment at all four chunk offsets.
- Loader: matched pair sampling - one matched LEFT/RIGHT pair per draw plus fixed JUMP/NOOP
  allocation; shared fork context, noise, timestep and augmentation within a pair; fail closed on
  manifest membership (no empty-split fallback; no invented masks).
- Compare **0 vs 2 aligned-bank rows** from the same pinned EMA with matched optimizer updates and
  matched generated-context exposure (bank rows reduce context-loss rows; compensate). Test 4/8
  only if 2 help and render/stability hold. Advance only if signed LEFT and RIGHT displacement
  improve on paired held-out groups and each direction's median reaches >=50% of the matched
  engine observable; drop if gains are train-only or render/stability regress.

### Step 2 - supervision/conditioning only if masks change output but motion stays weak
- Small differentiable player/terrain displacement loss at t=1, calibrated against the same engine
  observable (not whole-frame phase correlation). No action-prediction head.
- If path ablation shows mask barely influences output: zero-mask-centered embedding gain first,
  then a small target-local residual/FiLM with equivalent init.
- Per-frame action conditioning / finer temporal patches only if the pulse test shows an
  offset-specific failure. Drop any variant whose gain disappears in free RGB rollouts.

### Step 3 - MANDATORY 6-10 h run (hard-gated launch)
- Launch only after: certified action pass (both probes, both directions, >=50 groups, frozen
  manifests) AND visible demo walking/steering/jumping; plus coherent h1-h4 and 3 s renders with
  preregistered sharpness/moving-edge/LPIPS tolerances, no seams/mean collapse, and no stability
  regression on frozen 3 s/5 s clips. Verify the strengthened long-horizon objective in a short
  continuation first.
- Best validated recipe (action winner + strengthened generated-context: higher probability/
  weight, full-depth draws, optionally 136-156-frame windows for 7-8 s reach), 6-10 h from this
  run's checkpoints only. Periodic gates at pinned checkpoints (render, certified action, absolute
  free MSE/drift at 3 s and 5 s incl. h80-h100); dashboard + thermal monitoring; resume safety.
- Final acceptance: late-3 s free MSE <=0.088; late-5 s free MSE <=0.80x matched GT-context-
  trained control; free/reset drift <=1.5x in late bands; pinned control checkpoint; development
  cohorts for periodic checks, confirmation untouched. Extend to multi-day only if slope positive
  and gates hold.

### Fallbacks
- More real leftward/reversal/left-jump footage; higher action-bank fraction; per-frame action
  conditioning; capacity only if an ablation justifies it.
- If action gates cannot pass, the mandatory long run stays UNSCHEDULED (it is gated), and we keep
  iterating the action fix; no action claim is made.

## Measurement rules
- `action_gate_v2` EVALUATED + real positive control PASS on the held-out cohort + >=50 distinct
  measurable groups per probe after exclusions + group bootstrap + model tracking failures counted
  as failures + frozen manifests + preregistered magnitude criterion (reported separately from
  accuracy) + LEFT/RIGHT reported separately + deployed sampler step count.
- Withdrawn numbers stay withdrawn; dev cohorts for tuning, untouched confirmation for final
  claims; re-run demo evidence after each step.
