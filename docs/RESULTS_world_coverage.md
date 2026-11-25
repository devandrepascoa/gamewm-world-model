# World-coverage stage — results report

Run `edm96_world`, 2026-11-24. Warm-started from `edm96_pairs/last.pt` (val 34.405 / test 33.605),
24 h budget, `lr 1.5e-4` (cut from 2e-4, see below), `pair_frac 0.45`, feedback 1.0, gen 0, history
corruption 0.375, stratified sampler `0.30/0.20/0.30/0.20`, on `data/mix_l9`.
Reported at the 30,000-step checkpoint (20 % of the budget); val was flat from 25k.

## The question
Does a world model learn to obey LEFT when the training corpus barely contains it? Measured on the real
corpus: **R/L 4.2–6.4** by action count, **1.3 sharp reversals per 1,000 frames**, and the camera pans
left at **0.25–0.8 px/frame** against **1.2–1.5** rightward (phase correlation, the instrument validated
against play). LEFT windows are therefore both rare *and* weak.

## What was built
- **84 coverage runs** over seven scripted behaviours (`left_long`, `left_jump`, `stand_left`,
  `stand_right`, `oscillate`, `reverse`, `osc_jump`), recorded at the native cadence (one frame per
  4 engine ticks) with engine-logged action masks.
- **`mix_l9`** = real corpus + 54 audited counterfactual groups (`pairs_v13`, 216/216 windows verified)
  + those 84 runs → 1,258 levels.
- **Sampler rebalanced** and verified by drawing: `left` went from 5.6 % of eligible windows to
  **29.2 %** of draws.
- Later: an exact mirror augmentation (`--mirror-prob`), which balances a batch to R/L 1.03 at 0.5 while
  the run continued.

## Results

### UPDATED AT 40k (the 30k readings below were mid-training transients)

| measurement | baseline | 30k | **40k** |
|---|---|---|---|
| val (8-window) | 34.405 | 34.334 | **34.456** (+0.051) |
| test (32-window) | 34.680 | 34.567 | **34.771** (+0.091) |
| RIGHT motion separation | +0.08 | −0.78 | **−0.44** |
| LEFT motion separation | +0.73 | ~+0.8 | ~+0.7 |
| held-out stand_left (PSNR) | +0.90 | +0.90 | +0.83 |

Two corrections the 40k checkpoint forced:

1. **There is no render cost.** The −0.11 dB seen at 30k on both protocols was the tail of the lr 2e-4
   excursion, not a property of the coverage data. At 40k the model is **better** than the checkpoint it
   started from on both val (+0.051) and test (+0.091).
2. **The motion gain is transient - and the decay is specifically in the LEFT branch.** Separation on
   `stand_right` halved between 30k and 40k (−0.78 → −0.44, two seeds each). Decomposing it:

   | rollout | 30k | 40k |
   |---|---|---|
   | commanded RIGHT | −0.53 | −0.52 (stable) |
   | opposite LEFT | **+0.27** | **−0.07 (decayed to nothing)** |

   So the RIGHT capability did not fade; the LEFT command, issued from a right-facing context, stopped
   producing leftward camera motion at all. That is the reversal case, and it is the one that decays -
   consistent with the corpus containing almost no full-quality leftward pan (0.25-0.8 px/frame) to
   sustain it.

That transience is the strongest argument for the sampler-side mirroring in the next run: it applies to
every step rather than 8.8 % of draws, so its effect should be sustained, and that is directly testable
(does LEFT separation rise *and hold* through 30–40k?).

### Appearance metrics at 30k (before the lr transient cleared)
| metric (largest sample) | baseline | 30k |
|---|---|---|
| rollout margin, NOOP excluded, n=54 | +3.01 dB | +2.96 dB |
| `rank1` among motion branches | 1.00 | 1.00 |
| NOOP self-PSNR (static prior) | 40.87 dB | 40.88 dB |
| val (8-window protocol) | 34.439 | 34.334 |
| test (32-window protocol) | 34.680 | 34.567 |

Nothing moved except render, which cost **−0.11 dB on both splits**. At n=40 the 20k/30k readings looked
like a decline (2.86, 2.82; static 41.92) — those were sampling noise and are not used.

### Motion: RIGHT was broken and got fixed, LEFT was not
Command-minus-opposite camera pan on **held-out** runs (`data/holdout_cov`, never trained on), 32 steps,
three independent noise seeds:

| branch | baseline | 30k | verdict |
|---|---|---|---|
| stand_right | +0.08 / −0.14 / +0.19 | **−0.80 / −0.77 / −0.72** | **fixed** — from no directional motion to 0.76 px/frame in the commanded direction (~45 % of GT rate) |
| stand_left | mean 0.73 | mean 0.73 | unchanged |

This is why appearance metrics said "null": they measure whether the picture looks right, not whether it
moves. The trainer's own landmark tracker cannot answer it either — it reports 0.0 when its lock fails.

### Why the asymmetry
The coverage runs that actually move are the rightward ones (`stand_right` 1.24 px/frame); the leftward
ones are parked (`left_long` 0.12, `left_jump` 0.23, `stand_left` 0.25). 65 % of the coverage set is
below 0.6 px/frame. The dataset had rightward motion to teach and none for LEFT.

## Claims retracted during this stage
1. **"+2.84 dB dose response"** for paired data — measured with a two-sample metric, gone at n=16.
2. **"Coverage fixes LEFT from a standstill (+1.5…+3.02 dB)"** — measured on runs that were *in* the
   training mix. On held-out data LEFT is +0.90 vs the baseline's +0.90.
3. **"Coverage data is 57 % static"** — mean pixel difference is not a motion measure in a low-texture
   snow scene; a 1–2 px pan reads as static. The pan metric replaced it.
4. **"The render cost healed"** — the *LR transient* healed; the −0.11 dB from the data remains,
   confirmed on both val and test.

## What this means, and the next test
The bottleneck is not *how often* the model sees leftward windows — the sampler already balanced those
and nothing changed. It is that the leftward windows available carry 4–5× less motion.

**`--mirror-prob 0.5`** flips a training window and swaps LEFT/RIGHT ids, producing leftward windows at
rightward quality with no extra disk (a mirrored corpus copy would need 18 GB against 13 GB free).
Implemented, unit-checked (exact flip, exact id swap), and verified to balance batches to R/L 1.03.

**Pre-registered prediction:** coverage training moved RIGHT separation from +0.08 to −0.76. If mirroring
works by the same mechanism, **LEFT separation should rise from 0.73 toward ~0.76** on `cf_pan_eval`.
If it does not move, the constraint is not the leftward data, and the next lever is architectural.

Judge it on `data/holdout_cov`, with `cf_pan_eval --noise-seed` varied (a single draw hid this effect
once already), and do not use PSNR-style metrics — they are blind to the phenomenon of interest.

---

## 50k: the conditioning INVERTED (supersedes the sections above)

Command-minus-opposite camera pan on held-out runs, two independent noise seeds:

| checkpoint | stand_left (LEFT cmd) | stand_right (RIGHT cmd) |
|---|---|---|
| baseline | +0.73 | +0.08 (no directional motion) |
| 30k | ~+0.8 | -0.78 |
| 40k | ~+0.7 | -0.44 |
| **50k** | **+1.66 / +2.03** | **-0.28 / -0.30** |

Components at 50k:

    stand_left   GT +1.63   commanded LEFT +1.66 / +1.94   opposite RIGHT -0.00 / -0.09
    stand_right  GT -1.17   commanded RIGHT -0.36 / -0.39  opposite LEFT  -0.08 / -0.09

**LEFT is now the well-conditioned direction**: commanded leftward pan matches ground truth (1.66-1.94
against 1.63) while the opposite command produces nothing. RIGHT has decayed to a quarter of its rate
(-0.78 -> -0.44 -> -0.30).

So the stage did NOT produce a null result, and it did not simply fix RIGHT either. Over 50k steps on a
mix that weights LEFT at 30 % of draws and whose added data is left-heavy, the model's directional
conditioning **tilted toward LEFT and away from RIGHT**. The failure moved rather than disappeared.

That also explains criterion B improving at 50k (+1.41 vs baseline +0.90): the same effect through a
PSNR instrument.

The remedy for *both* directions is `--mirror-prob 0.5`, which balances every batch to R/L 1.03 instead
of over-weighting one - already implemented, verified, and staged in launch_rev.sh.

### What the four criteria say at 50k

    A rollout      +2.94 dB vs +2.93 base, rank1 1.00    PASS (no change)
    B stand-start  +1.41 dB vs +0.90 held-out base       PASS (first time above baseline)
    C render       34.530 vs 34.405 start (val)          PASS (+0.125)
                   34.802 vs 34.680 start (test, 32-win) PASS (+0.122)
                   both protocols agree, so the render gain is real rather than protocol-specific
    D static guard 42.31 vs 42.6 limit                   PASS (but rising: 40.87 -> 41.85 -> 42.31)
