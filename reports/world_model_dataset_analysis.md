# World-model dataset analysis — level 1 (welcome_antarctica)

Dataset: `data/supertux_l1_48` — 910 runs (810 train / 100 test), 1,404,705 frames
(48×36, 20 fps), 97.1% valid, 6.9 GB.

Framing follows the world-model evaluation literature: separate **perception**
(render quality), **controllability** (actions causally affect futures), and
**dynamics/coverage** (does the data contain the transitions we want to learn?).
See WorldArena (<https://www.sciencedirect.com/science/article/pii/S2666651026000136>),
the 3D/4D world-modeling survey (<https://arxiv.org/html/2509.07996v3>), the
action-relevance/IDM-probe work (<https://arxiv.org/html/2606.07687v2>), GameVerse
(<https://export.arxiv.org/pdf/2610.37257>) and SIMPLER-style video-world-model
policy evaluation (<https://export.arxiv.org/pdf/2511.11520>).

## 1. Action statistics and controllability

- H(action) = **3.58 / 6 bits**; conditional H(action|state) ≈ 2.86 bits,
  **MI(a;state) ≈ 0.86 bits** → the policy is not a deterministic function of state.
- Inverse-dynamics probe (CNN on frame pairs, spatially held-out test):

| key | test acc | majority baseline | verdict |
|---|---|---|---|
| RIGHT | 0.853 | 0.639 | strong (+21 pts) |
| JUMP | 0.802 | 0.503 | strong (+30 pts) |
| LEFT | 0.931 | 0.918 | weak (+1.3 pts; rare class, subtle) |
| ACTION | 0.776 | 0.776 | no single-frame signal |
| DOWN | 0.889 | 0.889 | no single-frame signal |
| UP | 0.971 | 0.971 | no signal |

Expected per level-1 mechanics: move/jump are visible; ACTION only matters with
the fire flower (shooting), DOWN only for big Tux, UP is unused.

### Action-effect is state-dependent (saturation matters)

Δvx over 3 ticks, grounded, no jump:

| state | n | mean Δvx | median |
|---|---|---|---|
| RIGHT, speed < 100 | 3,562 | +66.9 | +104.5 |
| RIGHT, speed > 100 | 64,050 | +21.1 | +1.5 |
| LEFT, speed < 100 | 782 | −193.7 | −231.5 |
| LEFT, speed > 100 | 15,749 | −65.3 | −40.5 |

RIGHT at speed looks "weak" only because Tux is at the run-speed cap
(320 px/s) — the model must learn saturation, not a missing action.

## 2. Coverage (where does the data come from?)

Frames and action entropy per 500-px region:

| x range | frames | H(action) |
|---|---|---|
| 0–500 | 183k | 3.15 |
| 500–1000 | 241k | 3.72 |
| 1000–1500 | 223k | 2.77 |
| 1500–3500 | 58k–76k | 3.7–3.8 |
| 4000–5000 | 23k/36k | 3.5–3.6 |
| 6500–7000 | 89k/18k | 2.13/3.33 |
| 8000–9500 | 13k–19k | 1.5–2.8 |

Under-covered: **x ≈ 4000–5000**, **x > 8000** (right end, low entropy — the bot
mostly walks right there). Over-sampled: spawn areas x≈500–1000.

## 3. Baselines (what a model must beat)

Next-frame MSE (0–65025 scale), copy-last vs linear extrapolation:

| horizon | copy-last | linear | motion energy |
|---|---|---|---|
| 1 | 244 | 636 | 299 |
| 2 | 476 | 1,910 | 299 |
| 4 | 826 | 6,214 | 299 |
| 8 | 1,258 | 21,716 | 299 |

Copy-last is a strong trivial baseline for 1 frame; linear extrapolation is
worse (as expected). Report both, plus per-horizon curves, for any trained model.

## 4. Duplicates and effective size

dHash over a 2,507-frame sample: **74.7% unique**, 25.3% near-duplicate share.
Idle/standing frames and repeated spawn views dominate duplicates; a dedup-aware
sampler would raise effective diversity.

## 5. Leakage / split validity

- Fixed: 7 runs had been duplicated in both train and test; removed.
- Remaining **state-space leakage is 100%** for (x-tile, on_ground): the test
  spawn band (x∈[4200,6000)) still shares states with training trajectories that
  pass through it. For honest *dynamics* evaluation, mask the held-out band out
  of the training `valid` mask (frame-level region holdout) or evaluate only on
  test runs' frames inside the band.

## 6. Long tail (mechanic coverage)

| event | total | runs |
|---|---|---|
| death | 1161 | 423 |
| block_hit | 644 | 182 |
| coin | 526 | 96 |
| stomp (all enemies) | 220 + class-tagged | 65+ |
| damage | 56 | 56 |
| transform 1→0 (shrink) | 48 | 48 |
| transform 0→1 (**small→big**) | 25 | 25 |
| transform 2→1 (fire→big) | 29 | 20 |
| transform 1→2 (**big→fire**) | 15 | 15 |
| transform 0→2 | 10 | 10 |
| stalactite | 9 | 4 |

Power-up transitions and damage are the rarest classes — exactly the mechanics
most likely to be under-learned. Recommend transition-weighted sampling.

## 7. Recommendations

1. **Honest split:** frame-level region holdout (x∈[4200,6000)) for dynamics eval;
   keep all visuals for perception training.
2. **Weighted sampling:** upweight `transform_*`, `damage`, `stomp`, `block_hit`
   windows (rare but causally important).
3. **Dedup sampler:** skip near-duplicate windows (dHash) to raise effective data.
4. **Coverage top-up:** capture more runs around x≈4000–5000 and x>8000, where
   both frame count and action entropy are low.
5. **Evaluate controllability per key** with the inverse-dynamics probe and the
   true-vs-shuffled action gap; expect RIGHT/JUMP to pass, ACTION/DOWN/UP weaker.
6. **Report baselines** (copy-last, linear) alongside model losses at horizons 1/2/4/8.

## 8. Action–video alignment (verified and fixed)

- Every run stores `actions` (int64, 6-bit mask), `states` (x,y,vx,vy,on_ground) and
  `valid` at the **same frame index** as the RGB shard: 910/910 runs, 0 length
  mismatches.
- Engine hook check (`SUPERTUX_CAPTURE_TICKS` sidecar): capture writes a frame when
  `g_frame % 3 == 0`, and the first captured frame is the **next multiple of 3 after
  READY** — verified 206→207, 34→36, 3→6. The converter had used `tick0 = READY`,
  i.e. every run's labels were off by 1–3 game ticks. Fixed to
  `tick0 = 3 * (READY // 3 + 1)` and all 910 runs were realigned (actions/states/
  valid rebuilt, no video re-encode).
- Frame ordering is exact by construction: in `end_frame`, `++g_frame` → state
  packet send → screenshot at the same tick, so the frame shows the result of the
  action applied during that tick.
- Optical-flow vs velocity correlation peaks at the frame-aligned offset
  (0.68 vs ≤0.65 at ±1 frame), consistent with exact alignment.
- Dataset after realign + frame-level region holdout (x∈[4200,6000)):
  910 runs (810 train / 100 test), 1,404,705 frames, **1,174,199 valid (83.6%)**,
  leakage 5.4% of test (x-tile, ground) cells (residual from 64-px tile boundary
  overlap at the held-out band edge).

## 9. Top-up capture results (coverage long-tail)

Added 50 runs targeting the gaps above (region sweep + rare enemies + damage):

- Region sweep at x≈3750–4000, 6000–6250 and 8000–9500 (11 grounded spawns).
- Rare enemies engaged: **jumpy 4 interactions** (was 0), flyingsnowball 9,
  mrbomb 15, stalactite 10.
- Damage-focused passive runs: +16 damage events, +16 shrink transitions.

Final dataset after top-up + realignment + holdout:

- **960 runs** (851 train / 109 test), **1,469,609 frames**,
  **1,220,190 valid (83.0%)**, 130 level clears, 0 degenerate runs.
- Mechanics: death 1209, block_hit 670, coin 534, stomp 237, damage 72,
  shrink 64, **small→big 31**, fire→big 29, **big→fire 15**, powerup pickups 18.
- Remaining known gaps: ACTION/fireball shooting (optional), checkpoint tagging,
  and training-side dedup/transition weighting.
