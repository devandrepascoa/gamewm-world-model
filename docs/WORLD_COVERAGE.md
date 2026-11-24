# World-coverage training: what changed and what it bought

> **TL;DR (read this before the rest).** This document is a chronological record, so the early
> sections contain claims that were later withdrawn. The current state is:
>
> | question | answer (at step 30k of `edm96_world`) |
> |---|---|
> | render cost of the coverage mix | **−0.11 dB, and it is the coverage data, not the LR**: val shows −0.109 and the test split measured independently shows −0.113 (32 windows, same protocol). The lr 2e-4 transient healed; this residual cost did not. |
> | action discrimination (`rank1`, motion branches) | **1.00, unchanged** |
> | rollout margin (n=54) | **+2.96 dB vs +3.01 baseline** — no gain, no loss |
> | LEFT from a standstill, held-out | **+0.90 dB, exactly the baseline** — no gain |
> | static prior, NOOP self-PSNR (n=54) | **40.88 vs 40.87 baseline** — unchanged |
>
> Measured on APPEARANCE metrics the coverage mix changed nothing (margin, rank1, static prior, held-out
> LEFT PSNR), and the 20k/30k readings of 2.86/2.82 and 41.92 were sampling noise at n=40.
>
> **But it changed MOTION, which those metrics cannot see.** Rolling out held-out runs and measuring the
> generated camera pan (phase correlation, validated against real play), command-minus-opposite
> separation in px/frame, three independent noise draws:
>
> | branch | baseline | coverage 30k | verdict |
> |---|---|---|---|
> | stand_right | **+0.08 / −0.14 / +0.19** (≈ 0) | **−0.80 / −0.77 / −0.72** | **fixed**: from no directional motion to 0.76 px/frame in the commanded direction (~45 % of GT rate) |
> | stand_left | +0.71 / +0.92 / +0.57 (mean 0.73) | +0.89 / +0.76 / +0.54 (mean 0.73) | **unchanged** |
>
> This is coherent with the pan data: the coverage runs that actually move are the RIGHTWARD ones
> (`stand_right` 1.24 px/frame), the leftward ones are parked (0.25). So the dataset taught RIGHT how to
> move and had nothing to teach about LEFT - and mirroring (`mix_l15`) is exactly the fix that follows.
> | root cause of the LEFT problem | the game's camera pans left at **0.25–0.8 px/frame** vs **1.2–1.5** right, so leftward training data is intrinsically 4–5× weaker; 65 % of `cov_v1` is below 0.6 px/frame |
> | the fix implied | mirror rightward runs (`mix_l15`: 11 % of draws at 1.21 px/frame), built and smoke-tested, **not yet trained** |
>
> Withdrawn claims, each with its correction in place: the "+2.84 dB dose response" (two-sample metric),
> "coverage fixes LEFT from a standstill" (measured on training runs), and "coverage data is 57 %
> static" (mean pixel difference is not a motion measure).


Run: `edm96_world` — 24 h, warm-started from `edm96_pairs/last.pt` (val 34.405 / test 33.605),
lr 2e-4 → 1.5e-4, pair_frac 0.45, feedback 1.0, gen 0, corrupt 0.375, stratified sampler.

## Why the dataset changed
The corpus is recordings of a bot that mostly runs right. Measured on the real data:

| property | real corpus |
|---|---|
| RIGHT vs LEFT action slots | 73,382 vs 11,538 → **R/L 5.7–6.4** |
| sharp reversals (`Δvx < −300 px/s`) | **1.3 per 1,000 frames** |
| static frames (`|vx| < 20 px/s`) | 21.5 % |

A world model trained on that learns "the world scrolls right". Pressing LEFT in the demo therefore
failed within 2–3 s, while RIGHT survived 10–20 s. That is a data property, not a bug in the model.

## What was added
`make_coverage_runs.py` scripts seven behaviours from the same standing seed pool and records them at
the native cadence (stride 4, engine-logged masks): `left_long`, `left_jump`, `stand_left`,
`stand_right`, `oscillate`, `reverse`, `osc_jump` — **84 runs**.

The coverage set measures **R/L 0.5** (64,129 left vs 34,666 right slots) and contains the transitions
normal play almost never shows: standing starts and reversals from full speed.

`mix_l9` = real corpus + 54 audited counterfactual groups + 84 coverage runs = 1,258 levels.
Sampler weights `jump 0.30 / noop 0.20 / left 0.30 / right 0.20` move left from **5.6 %** of eligible
windows to **29.2 %** of draws (verified by drawing 30 batches).

## What it bought (ground-truth tests, 6 runs per behaviour)

**RETRACTED (2026-11-24, 18:00): the reverse and oscillate rows below are invalid.**
The reversal detector matched the mask pattern "RIGHT then LEFT" but never checked that the character
was moving. In the recorded reverse runs the first RIGHT phase lasted only 1.5 s, which is not enough
to reach speed from a standstill spawn, so the change point landed on a standstill and the test
silently measured standstarts twice. After requiring `|vx| >= 150 px/s` before the flip, only 1 run
qualifies and the corrected numbers *reverse* the conclusion (baseline beat coverage on both). Those
numbers are not used anywhere.

What survives is the **stand_left** result, which uses a different code path (the `stand_*`
behaviours) and is unaffected:

| behaviour | baseline 60k | coverage 10k | Δ margin |
|---|---|---|---|
| stand_left (standstill → LEFT) | −0.35 dB (23.53 dB abs) | **+2.12 dB** (26.05 dB) | **+2.47** |
| stand_right (control) | +0.40 dB (16.60 dB) | −0.19 dB (16.66 dB) | −0.59 |

Reading:
- **LEFT from a standstill went from ignored to used** (+2.47 dB of margin, +2.5 dB absolute).
- RIGHT did not improve and sits inside noise: the coverage data is left-specific, so the gain is
  asymmetric.
- The coverage data was only **7.0 %** of sampled windows at the time.

Data-side fix: `reverse` and `oscillate` now hold RIGHT for 2.5 s before flipping, and the recapture
(`cov_v2`) yields **14 of 18** runs with a genuine sprint reversal, against 1 before. That case is in
`mix_l11` at 3.0 % of draws and has not yet been measured.

## Render cost and the learning rate
`lr 2e-4` cost render quality immediately and monotonically; `lr 1.5e-4` stopped it and started
recovery:

| step | lr | val |
|---|---|---|
| 2,500 | 2e-4 | 34.300 |
| 5,000 | 2e-4 | 34.187 |
| 7,500 | 1.5e-4 | 34.242 |
| 10,000 | 1.5e-4 | 34.262 |

The trainer has no warmup or schedule, so a large rate warm-starting a converged model bleeds quality
for thousands of steps. Any future "aggressive" stage needs a schedule, not just a number.

## What the numbers can and cannot support
- Sample sizes of 20–40 groups carry ±0.5–1.0 dB of noise, so effects below ~0.5 dB are not
  measurable. `rank1` and the standing-start margin are above that; the rollout margin and the NOOP
  guard are not, and are reported as "no detectable change".
- Test PSNR is not comparable across runs once the test split changes; val windows are stable (they
  exclude coverage runs because those carry all-zero `valid_val` masks), which was verified by
  scoring the same checkpoint on both mixes: 34.439 both times.

## Next, justified by these measurements
`mix_l10` doubles the coverage share (**7.0 % → 13.0 %** of draws, ready, costs only symlinks). If
7 % moved LEFT that far, up-weighting is the cheapest remaining lever. A second lever is an LR
schedule, which the current trainer lacks.

## Status at step 20,000 (run still in progress, ~13 %)

| criterion | baseline 60k | 20k | verdict |
|---|---|---|---|
| **B** stand_left cmd−opp @3 s | −0.35 dB | **+1.54 dB** | **PASS**, third consecutive checkpoint (+0.8…+2.0 at 5.2k, +1.84 at 10k) |
| **A** rollout margin, n=54 | +3.01 dB | +2.86 dB | no improvement; a small consistent deficit (2.98 → 2.88 → 2.86) |
| **D** NOOP self-PSNR | 40.87 dB | 41.92 dB | inside the 42.6 guard; static bias rising as predicted (coverage is 33 % static vs 21.5 %) |
| **C** val | 34.405 | **34.317** | recovering (34.187 → 34.242 → 34.262 → 34.269 → 34.317), 0.08 dB short |
| rank1 (motion branches) | 1.00 | 1.00 | unchanged: direction is still perfectly discriminated |

An earlier claim in this document that C would miss by 0.13 dB was premature: at 20k it is 0.08 dB
short and still rising.

### Reading
Coverage data bought exactly one regime — **LEFT from a standstill** — and it cost a little static
bias and a small amount of general action invariance. It did not move the rollout margin, which sits
at its ceiling for this architecture and dose.

### The sprint-reversal correction, restated
The original `reverse` capture never reached speed (1.5 s of RIGHT from a standstill spawn), so the
case was absent from the data. Recaptured with 2.5 s of acceleration (`cov_v2`): 14 of 18 runs now
contain a genuine reversal. Measuring it showed the baseline already handled it well (+5.69 dB) and
that coverage data **diluted** that margin to +2.26 dB while adding +0.8 dB of absolute fidelity.
Reversal data is therefore deliberately excluded from the next run (`launch_wsched.sh` uses `mix_l9`).

## RETRACTION (2026-11-24, 19:35): criterion B was measured on training data

The standing-start result reported above (+1.54 … +2.12 dB) is **invalid**. Two defects:

1. The evaluator ran on the SAME coverage runs that are in the training mix - 11 of 11 `stand_left`
   runs in `mix_l9` are training data. The margin was memorisation.
2. It also matched the LEFT action id 4 while the coverage behaviours hold the action key, so a
   leftward press is id 5 (LEFT+ACT); the detector now matches direction bits.

Re-measured on a purpose-built held-out set (16 runs, seed offset 5000, never in any mix):

| metric | baseline 60000 | coverage 20000 |
|---|---|---|
| stand_left cmd-opp @3 s | **+0.90 dB** | **+0.65 dB** |
| stand_right cmd-opp @3 s | +0.36 dB | +0.91 dB |
| stand_left absolute @3 s | 14.83 dB | **15.92 dB** |

So on unseen data the coverage run **does not improve LEFT-from-standstill**; it renders those
regimes better in absolute terms (+1.1 dB) but the command margin is slightly worse. Criterion B is
retracted and the stage's capability claim does not survive held-out evaluation.

### Why leftward coverage is hard to capture here (measured)
Holding LEFT at full 325 px/s still produces a **static camera**: 76 % of consecutive frame pairs are
near-identical, versus 6 % in the real corpus and 5-12 % for RIGHTward coverage runs. Tux runs off
the left edge and the camera does not follow, so the frames are a parked view. Three attempts failed
to change this: adding the action key, seeding from corpus states that were already moving left, and
running right for 4 s before reversing. The real corpus DOES scroll left (14.2 mean pixel change per
frame while holding LEFT), so this is a harness limitation, not a game rule - the likely fix is to
replay recorded action sequences through the engine instead of spawning and pushing.

## Resolved: the camera is effectively one-way (2026-11-24, 19:45)

Measuring scene shift by phase correlation inside real corpus runs while the bot holds LEFT:

    image shift dx = +0.77 px/frame (n=24 segments), 38 % of segments shift the other way

The sign convention is that a camera panning left shifts the scene right, so a leftward pan of
about 0.8 px/frame - against roughly 20 px/frame for rightward running at 325 px/s. In other words
**the camera barely follows leftward motion**: Tux walks left across a nearly static view and leaves
the left edge within a couple of seconds.

This means:
- the coverage captures that produced 76 % near-identical frames were NOT broken - they reproduce the
  game's own behaviour, and the 1.5-2 px/frame drift they show is close to the 0.8 measured in play;
- "pressing LEFT makes the character disappear after 2-3 s" is a property of the game's camera, not a
  model failure. The model is trained on data that shows exactly that;
- the earlier "real corpus scrolls left at 14.2 mean pixel change" reading was wrong: that figure
  measures total pixel change (snow, enemies, parallax), not camera pan;
- it also explains why leftward coverage data cannot teach a left-panning camera: the game does not
  produce one.

## SECOND CORRECTION (2026-11-24, 20:00): "static coverage data" was a bad metric

Measuring camera pan by phase correlation on both sides:

    real corpus holding RIGHT   dx = -1.45 px/frame   (n=30 segments)
    real corpus holding LEFT    dx = +0.77 px/frame   (n=24 segments)
    coverage stand_right        dx =  0.0 .. 0.1 px/frame at frames 40/80/160

Two things follow:

1. The camera pans about **1.5 px/frame rightward and 0.8 px/frame leftward** - roughly 2x slower
   to the left, NOT one-way as the previous section concluded. That claim is corrected.
2. Mean pixel difference per frame is a poor proxy for "static" in a low-texture snow scene: a 1-2 px
   pan over a mostly uniform background yields a mean difference well under 0.5, which is what my
   "57 % near-identical frames" alarm was actually detecting. The coverage runs' pan (1.5-2 px/frame)
   is comparable to real play (0.8-1.5), so the "static-heavy data" conclusion is **withdrawn**.

What survives: the corpus is still R/L 5.7-6.4 by action count, and mirroring remains a sound way to
double the number of leftward-panning examples (it yields statistically rightward-quality runs with
LEFT actions), but the motivation is action balance, not a broken camera.
