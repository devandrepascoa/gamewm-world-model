# 06 — Render quality, evaluator fixes, and the seam question

## Render target

Coherent frames, no checkerboard/patch seams, no blurry mean-collapse; sharpness/edge/LPIPS close
to GT on h1–h4 and in 3 s rollouts.

## The 60k render result (and its caveats)

- Fixed-clip 1-step protocol (`quality_eval`, old cohort): **PSNR 27.23 / SSIM 0.922 /
  LPIPS 0.027**, moving-edge 0.0747.
- Caveats found in review: the old evaluator capped per-frame unit-range PSNR at 30 dB, and its 12
  clips were all `enemies_*` runs (cohort bias). The corrected evaluator removes the cap and uses
  a representative frozen 12-family manifest (`reports/clips_short_12.json`). Numbers from the old
  cohort are therefore *not* directly comparable to the representative cohort (the 60k model
  scores ~26.8–27 on conservative cohorts; seam arms score ~25.9 on the representative 12-clip
  manifest).

## Evaluator bugs fixed (see fix/trainer-eval history)

- `quality_eval` repeat-last broadcasting bug (`[1,3,1,H,W]` vs `[1,3,H,W]` → shape `[1,3,3,H,W]`);
  now uses 4-D last frame with strict shape assertion; identical frames → ~0 MSE.
  Re-appeared once in a rewrite and was caught again — always test identical-frame repeat MSE.
- PSNR cap removed; per-horizon h1..h4 reported.
- Paired per-clip delta vs repeat-last with bootstrap CI (`one_chunk_vs_repeat`) — the headline
  render metric now, not a single pooled PSNR.
- Render vs stability clip cohorts separated; explicit manifest flag
  `--render-clips-file reports/clips_short_12.json` wired into pipeline scripts.
- Manifest validation: need/split metadata, path resolution, in-bounds start, C+T mask and action
  span; fail closed.
- `evaluate.py` repeat baseline shapes fixed; deterministic per-window/chunk noise; GT-action PSNR.
- Routine trainer eval: deterministic frozen noise (val loss uses a device generator seeded
  `eval_seed+101`; sampler noise seeded `eval_seed`), per-horizon metrics, final-only test.

## Seam investigation

Hypothesis: the patchified DiT produces checkerboard/patch seams; a zero-init 3×3 residual conv
after unpatchify (`post_conv`) might smooth them.

Method: two matched arms trained 15k from the pinned 30k EMA with identical configs except
`post_conv` (116-frame/depth-24 recipe). Evaluated with the corrected evaluator on the
representative 12-clip manifest plus 3 s/5 s rollout bands.

| metric | postconv | noconv |
|---|---|---|
| 1-step PSNR | 25.90 | 25.85 |
| LPIPS | 0.0467 | 0.0477 |
| SSIM | 0.8778 | 0.8763 |
| h1–h4 edge-L1 | 0.0288 | 0.0290 |
| moving grad-ratio | 0.6385 | 0.6413 |
| 3 s free MSE (ratio) | 0.0897 (7.82) | 0.0898 (8.08) |
| 5 s free MSE (ratio) | 0.0640 (3.55) | 0.0625 (3.46) |

Conclusion: differences are within noise; post-conv adds parameters without a material seam
benefit. **Decision: drop post-conv, keep the simpler noconv architecture.** If seams ever become
the dominant artifact, re-open with a properly powered A/B (more states, paired CIs, per-run
family analysis) — not a 15k single-seed pilot.

## What "seams" look like numerically

The moving-region grad-ratio (model/GT gradient magnitude in moving regions) and moving edge-L1
are the seam/blur diagnostics; 1.0 is ideal for grad-ratio. Current values ~0.64 and ~0.14 on the
representative cohort's moving regions, so there is still room, but the seam conv did not change
them.
