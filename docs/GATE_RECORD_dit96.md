## Gate record — v6 attempt 1 (8x8 patches) STOPPED at 47,050 updates

Pre-registered 45 k gate: *stop if PSNR < 33 dB AND 30k→45k gain < 0.3 dB.* Both conditions met, and the
motion metric was degrading, so the run was stopped rather than carried to 1 M.

| step | denoise (parent protocol) | sample (deployment) | copy baseline | probe MSE (copy 1371) | seams |
|---|---|---|---|---|---|
| 10 k | 25.67 | 18.08 | 16.92 | 1399 | 1.22 |
| 20 k | 26.63 | 18.39 | 16.92 | 1433 | 1.11 |
| 30 k | 26.98 | 18.55 | 16.92 | 1461 | 1.21 |
| 40 k | **27.22** | 18.66 | 16.92 | **1520** | **1.24** |

Parent (EDM U-Net) on the identical protocol: **35.13 dB**.

Reading: render plateaued **7.9 dB below the parent** with a decelerating slope (+0.96, +0.35, +0.24 per
10 k), while the motion probe's MSE against ground truth *worsened monotonically* (1399 → 1520) and ended
below the trivial last-frame-copy baseline; patch-boundary seam excess rose 1.11 → 1.24 and success rate
never left 0.00. The model learned to produce a plausible average frame, not to simulate the scene.

Diagnosed cause: **token granularity, not depth or width.** At 8×8 patches each token must emit
8*8*3 = 192 pixel values, and 96 tokens cover a 96×64 frame. Sprite edges and the sub-pixel camera motion
we score live exactly at the scale a 192-value token cannot express. This is the failure mode the review
predicted first for this architecture ("loss of sprite edges and patch-boundary continuity during
feedback"), and the seam metric confirms it independently.

Fix for attempt 2: **4×4 patches** → 16×24 = 384 tokens/frame, 1920 per window, 48 values per token.
Measured cost: 3.654 M params, **0.0814 s/update** (vs 0.0674 at 8×8), 750 MiB peak — so a 500 k-update
run costs 11.3 h and the five-day budget is untouched. Everything else stays frozen: same losses, same
per-frame sigma mixture, same actions, same sampler, same gates.

If 4×4 also plateaus below ~33 dB the conclusion is that pixel-space patch transformers are the wrong
renderer at this resolution and the next step is latent tokens (VAE) rather than finer patches.
