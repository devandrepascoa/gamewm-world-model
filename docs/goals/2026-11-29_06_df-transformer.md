# Goal v6 — ACTIVE: pixel diffusion-forcing transformer track (2026-11-29)

**Status: ACTIVE** (latest file in `docs/goals/`; supersedes `2026-11-22_05_edm-architecture.md`)
**Change vs v5:** the active architecture becomes a ~3.7 M pixel-space diffusion-forcing transformer,
trained from scratch in ONE run of 3-5 days. The DIAMOND-style EDM U-Net is retired as the *candidate*
but kept as the *render baseline* every gate is measured against.

## What changed and why (all measured)

- The EDM U-Net converges on appearance and stays broken on dynamics: 35.13 dB val (best of the
  project), +0.5 dB over the last 60 k steps, while sprint RIGHT → hold LEFT still collapses.
- Its attention is smaller than assumed: self-attention exists **only** in two mid blocks at 12×8
  (132.6 k params = 2.3 % of the model) and there is **no temporal attention** anywhere; the four
  encoder/decoder `attn_depths` are zero.
- Measured with the **corrected** action queue (`c6574ef`): sprint→LEFT pan **+0.10 px/frame** with
  the scene destroyed (PSNR 11.3 vs start); one clip pans **+2.97** with the scene at 11.3 dB —
  motion without content. Standing LEFT is fine (1.77 vs GT 1.63); RIGHT is 0.43-0.72 vs 1.17.
- Data-side interventions are exhausted: coverage (84 runs), reversal capture (56 runs), sampler
  rebalancing (29 % left), and exact sampler-side mirroring moved appearance metrics by ≈0 and moved
  directional conditioning only by trading one direction for the other.

## Architecture (frozen; external review agreed 2026-11-29)

| component | decision |
|---|---|
| window | 5 consecutive RGB frames at 96×64/16 Hz; non-overlapping **8×8 patches** → 96 tokens/frame, **480/window**; fixed 2-D spatial + 1-D temporal sin-cos positions |
| transformer | width **192**, depth **8**, **6 heads × 32**, MLP **768**, pre-LN, GELU, no dropout; **alternating S,T,S,T,S,T,S,T** — S = within-frame over 96 patches, T = same patch coordinate across frames, causal |
| params | **~3.7 M**, shared conditioning (no per-block AdaLN MLP); log the instantiated count |
| actions | 5 IDs `a[s-1..s+3]`; shared **192-D** embedding added to all 96 tokens of the **destination** frame; mirroring 0.5 swaps LEFT/RIGHT in **all five** |
| per-frame σ | half the windows: 5 independent `log-normal(-0.4, 1.2)`; other half: target `log-normal`, each context σ = 0 w.p. 0.5 else `U[0, 0.06]` |
| conditioning | `Fourier(log(max(σ, 0.002))/4)` + clean indicator through one shared 192-wide MLP added per frame; EDM σ_data 0.5 |
| loss | full-noise windows: EDM loss averaged over all 5 frames; near-deployment windows: **frame 5 only** |
| deploy | 4 clean frames, **3 Euler steps**, σ_max 5 / σ_min 0.002 / ρ 7, quantised feedback |
| budget | **500 k updates**, micro 4 × accum 2, AdamW (0.9,0.999) wd 0.01, clip 1.0, EMA 0.999, 5 k warmup → **2e-4**, cosine → **2e-5** |

## Gates (binding)

| checkpoint | continue only if |
|---|---|
| **15 k** | continue **by default**; stop for render only if PSNR **< 30 dB** AND 10k→15k gain **< 0.3 dB**, with persistent blur/patch seams; a wiring-invariant failure halts immediately at any step |
| **45 k** | stop if **< 33 dB** AND 30k→45k gain **< 0.3 dB** (paired interval); 33.5→34.1 dB is carry-forward-able |
| **50 k (10 %)** | release the rest only after the certified action gates and live demo pass, AND the fixed sprint→LEFT probe shows a **content-preserving** reversal improvement vs the corrected parent — pan error vs matched GT **and** late-scene fidelity scored on the same trials; a destroyed scene fails even when pan is correct |
| **final** | **≥ 34.93 dB** on the matched render statistic, plus edge/sharpness/LPIPS, certified action, 3-5 s stability, no meltdown/patch seams, and a paired parent-gap interval |

**Throughput constraint before committing:** 500 k × 0.6 s = 83.3 h, so five days needs **≤ 0.864 s per
optimizer update all-in**, including amortised dashboard media. Time the real forward/backward, both
accumulation passes, optimizer, EMA and a 500-step media cycle on the 3060; log peak reserved VRAM and
projected finish.

## Instrumentation that must exist before update 1 (three silent failures)

1. **Command transport.** Assert the five IDs arriving at the embedding against an independently indexed
   sequence, through the real loader, the mirroring loader, the evaluators **and** `edm_play`, including
   after two queue shifts. Every 500 updates fork the same state and noise, change **only ID five**, and
   log output RMS delta plus signed player displacement (LEFT/RIGHT) and jump excursion (JUMP/NOOP).
2. **σ / causality.** Log the five actual σ values, per-slot clean fractions, inter-slot σ correlations by
   mixture branch, realised corruption RMS, and loss by slot/σ bin. Every 500 updates perturb a **future**
   frame/action/σ and assert earlier outputs are unchanged; perturb a **past** frame and assert the fifth
   output changes. The two directions catch a reversed mask and a disconnected temporal path.
3. **Copy-vs-motion.** Every 500 updates run fixed-seed standing-RIGHT and sprint→LEFT clips through
   deployment feedback; log signed pan error, tracked player displacement, matched-GT free/reset MSE,
   gradient excess at 8-pixel patch boundaries vs interiors, and a last-frame-copy baseline; record joint
   motion-and-content success per clip so two failing clips cannot supply the two halves of a pass.

## Carried forward from v5 (unchanged)

Certified engine same-state action gates: real positive control, ≥50 distinct measurable held-out groups
per probe after overlap exclusion, group bootstrap, tracking failures counted as failures, LEFT/RIGHT
≥80 % joint and each direction's median displacement ≥0.5× GT, JUMP/NOOP likewise; stability (late 3 s
free MSE ≤0.088, late 5 s ≤0.80× matched GT-context control, free/reset ≤1.5×); media + dashboard
conventions; one run only with a resume-only watchdog; code/config changes reviewed before launch.

## What is NOT changed

The data layer (`native96`, strata, mirroring), `mix_l9`/`mix_l16`, the held-out sets, `stage_report`,
`cf_pan_eval`, `cf_stand_eval`, `cf_reversal_eval`, `psnr_probe --split test`, the watchdog/supervisor
pattern and the dashboard conventions. Only the model changes.
