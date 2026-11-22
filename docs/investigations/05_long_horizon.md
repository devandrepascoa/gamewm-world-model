# 05 — Long-horizon / 3–5 s stability investigations

## Objective

Free-running rollouts must stay coherent through 3–5 s: late 3 s free MSE ≤0.088; late 5 s free
MSE ≤0.80× matched GT-context-trained control; free/reset drift ≤1.5× in late bands (h4–h20,
h40–h60, h80–h100); degradation beyond 5 s acceptable.

## Recipe evolution

1. **64-frame windows, depth-11 generated-context** (`window_extra: 44`, `max_prev_chunks: 11`,
   start 2500, ramp 2000, `p_max 0.25`, weight 0.5): the clean60k lineage. Good short-horizon
   render; 5 s weak (roll5 h20 16.56 at 60k).
2. **116-frame windows, depth-24 generated-context** (`window_extra: 96`, `max_prev_chunks: 24`):
   target ends 5 s after the seed; full depth available from step 0 in continuation runs.
   Details: `p_max 0.25`, `weight 0.5`, ramp 2000, half-at-cap/half-uniform depth, clean seed,
   generated chunks under `no_grad` (detached history), loss on the endpoint chunk (fresh noise,
   t=1). Context noise/stale augmentation and edge loss kept.
3. Mirrors/edge/action-dropout kept.

## Seam pilot (15k from pinned 30k EMA)

postconv vs noconv (corrected evaluator): no material difference (25.90 vs 25.85 PSNR, 0.0467 vs
0.0477 LPIPS, 0.0288 vs 0.0290 edge-L1; 3 s 0.0897 vs 0.0898; 5 s 0.0640 vs 0.0625). Post-conv
dropped.

## Long5s pilot (`l1_long5s60k`, 15k from 60k final)

| step | val PSNR | h1 | h4 | h8 | h12 | h16 | h20 |
|---|---|---|---|---|---|---|---|
| 1,500 | 24.28 | 26.85 | 22.56 (h4 22.56) | 21.22 | 19.56 | 18.01 | 16.56 |
| 3,000 | 24.08 | 26.67 | 22.35 | 21.20 | 19.54 | 17.99 | 16.55 |
| 6,000 | 23.99 | 26.65 | 22.24 | 21.21 | 19.56 | 18.01 | 16.55 |
| 9,000 | 24.40 | 27.12 | 22.62 | 21.26 | 19.57 | 18.00 | 16.54 |
| 10,500 | 24.40 | 27.14 | 22.61 | 21.28 | 19.58 | 18.01 | **16.54** |
| 12,000 | 24.46 | 27.19 | 22.67 | 21.30 | 19.58 | 18.00 | 16.53 |
| 13,500 | 24.50 | 27.23 | 22.71 | 21.28 | 19.57 | 17.99 | 16.52 |
| 15,000 | **24.51** | **27.23** | **22.73** | 21.28 | 19.57 | 17.99 | **16.53** |

Conclusion: short horizons improve (h1 ~+0.9 dB vs the 60k run) while **h20 is flat** (16.56→16.53).
The 116f/depth-24 continuation as configured does not move 5 s. The mandatory long run will tune the
long-horizon objective inside the run (higher generated-context probability/weight, full-depth
draws, possibly longer windows for 7–8 s), rather than pre-constraining it.

## Rollout-eval notes

- Always report absolute free MSE and the paired gain CI, not only free/reset ratios (ratios move
  when the GT-reset denominator changes; the 60k drift ratio increase was mostly denominator).
- Bands must include h80–h100 for late 5 s; `report_summary.lookup_band` takes `drift_5s` /
  `h80_h100` from the `"agg"` subtree.
- The evaluator’s per-chunk GT reset supplies the drift denominator; freeze the control checkpoint
  and use development cohorts for periodic checks, confirmation untouched.
