# 12 — Sharp turn: DIAMOND-style pixel EDM U-Net pilot (2026-11-22)

## Why

The DiT lineage's LEFT/RIGHT control was effectively absent (near-static first chunk), and the
user asked for a quick architecture test: a DIAMOND-style pixel-space EDM U-Net (per the user's
prompt: 5.7M params, 96×64, 4 frames history, 16 Hz, 3 Euler steps baseline / 2 alternative).
Sol-medium turned that into a minimal, adapted pilot on native data.

## Pilot as executed (deviations from the prompt, deliberate)

- Native **48×36 @20 fps** data (existing shards) instead of 96×64/16 Hz recapture; height padded
  to 40 internally for the U-Net, outputs cropped back.
- 4-frame history, **6-bit masks as IDs 0–63** (not 12 hand-designed IDs); ordered embedding +
  sigma conditioning.
- U-Net: channels [32,64,96,128], depths [1,1,2,2], cond 192, mid attention, EDM preconditioning,
  sigma_data 0.5, logσ~N(−0.4,1.2²), history corruption (50% clean, 50% σ∈[0,0.06]).
- Batch: microbatch 32 × 1 accumulation (effective 32) — measured fastest (0.037–0.04 s/opt-step).
- Action supervision: per effective batch 24 ordinary windows + 8 aliased-bank windows (3 LEFT/RIGHT
  pairs + 1 JUMP/NOOP pair) sharing fork/offset/noise within pairs (25-state audited bank).
- Training: AdamW 1e-4, wd 1e-2, clip 1.0, EMA 0.999, FP16 autocast; 24k steps in ~16 min.
- Sampler: Euler 2 and 3 steps, sigma_min 0.002, sigma_max 5, rho 7, churn 0, fixed noise per frame.
- Artifacts every checkpoint: 1 s clips + 3 s `long_*` rollouts + PNG grids per action,
  `metrics.csv` rows (one-step PSNR + free-rollout PSNR h4..h20), `action_diff.json`.
- Videos are H.264 (ffmpeg pipe) so the dashboard/browser can play them.

## Results @24k vs the DiT lineage

| metric | DiT (clean60k/long5s) | EDM U-Net @24k |
|---|---|---|
| one-step PSNR (frozen render cohort) | ~26–27 dB (h1–h4 protocol) | **31.0–31.7 dB** |
| free-rollout PSNR h4 | 24.6 | **26.1** |
| free-rollout PSNR h20 (5 s) | **16.5** | **19.1** |
| LEFT background shift 1 s | ~+0.9 (wrong-sign drift −4 with right) | **+2.6 px (sign-correct 5/5)** |
| RIGHT background shift 1 s | −3.1 px (wrong sign) | **−13.8 px (5/5)** |
| LR contrast (right−left) | −4.0 px | **−16.4 px** |
| 3 s clip content | static/blurred | visibly scrolls; jump arcs Tux above the ground line then lands; NOOP stays grounded |
| sampler latency batch 1 | ~18 ms/chunk (1-step) | **p50 15.5/p95 16.1 ms (2 steps), 23.1/23.2 ms (3 steps)** |

Progression during the pilot (one-step PSNR / roll h20): 3k 26.1/15.5 → 6k 28.2/18.0 →
9k 29.8/19.0 → 12k 30.4/19.0 → 18k 31.0/19.1 → 24k **31.7/19.1**. Walking visible from ~18k.

## Verdict

**Continue the pixel EDM architecture.** It beats the DiT on render PSNR, on 5 s rollout PSNR,
on action differential (LEFT and RIGHT both sign-correct, much larger magnitudes), and it meets
the real-time latency budget at both 2 and 3 Euler steps. The remaining gaps vs the active goal are
the certified gate (tracker/positive control), the live playable demo adapter, and the mandatory
6–10 h run.

## Next steps

1. Continue training from 24k to 144k (~80 min) with the same recipe; re-run the action/latency/
   PSNR probe at 48k/96k/144k.
2. Add the generated-history phase (self-generated context in the final ~20% of training) to
   improve 3–5 s stability, then compare free-rollout drift at 3 s/5 s.
3. Build the EDM playable demo adapter (or an EDM `--ckpt` mode in `play.py`): 2-vs-3 Euler choice,
   hold-to-act input latching (branch `fix/play-input`), live smoke test.
4. Wire the certified `action_gate_v2` sampler adapter for EDM and run the certified gates on the
   best EDM checkpoint (diagnostic cohort first; real positive control still needs a fixed tracker).
5. When walking + JUMP + certified gates hold, launch the mandatory 6–10 h EDM run from the best
   EDM checkpoint (this replaces the DiT long-run plan).

## Caveats

- The action magnitudes are measured by background/camera shift and visual inspection on 5
  contexts; the certified player-displacement metric is still blocked by the negative control.
- LEFT magnitude is small in absolute terms because the bank contexts are near the level-start
  camera clamp; a deeper fork bank is still the right long-term data fix.
- One-step/rollout PSNR protocols differ from the DiT evaluator (single-frame vs 4-frame chunk),
  so the ~3 dB gap should be re-measured with a shared protocol before formal claims.
