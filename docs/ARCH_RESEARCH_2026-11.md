# Architecture research — moving past the 96×64 U-Net (2026-11-29)

Written after the world-coverage stage concluded. The data work is done and its ceiling is measured;
this document is about changing the model.

## 1. Where the current model actually stands (all measured this session)

`FiveSlotDenoiser`: 5.72 M params, EDM continuous-σ diffusion, 4-stage conv U-Net, **no attention at
all**, channels 32/64/96/128, 4-frame history + 5-slot action adapter, 3-step Euler sampler.

| property | measured value |
|---|---|
| render (val / test, 8- and 32-window protocols) | 34.601 → **35.126** after the balanced fine-tune |
| appearance convergence | flat from ~30 k steps; +0.5 dB from 60 k more steps of fine-tuning |
| LEFT from a standstill | pan separation **1.77** vs GT 1.63 — works |
| RIGHT | **0.43–0.72** vs GT 1.17 — partial |
| **sprint RIGHT → hold LEFT (the demo failure)** | **pan 0.01 px/frame, scene gone by 3 s (PSNR 9.8)** |
| static prior (NOOP self-PSNR) | 40.87 → **42.64**, monotone rise, guard breached |
| rollout margin | +3.01 → **+2.97**, at its ceiling across every configuration |
| inference | 3 diffusion steps per frame, 96×64, ~20 ms/frame on the 3060 |

**Diagnosis.** The model is an excellent single-step renderer and a poor dynamics model. Three structural
reasons, each fixable only by architecture:

1. **Attention exists but only at the bottleneck — and my earlier "no attention at all" was wrong.**
   `third_party/diamond/blocks.py:212` constructs `mid_blocks` with `attn=True`, so the U-Net already
   self-attends over the 12x8 = 96 bottleneck positions; the four encoder/decoder `attn_depths` are
   zero. So the global-mixing capability is present but sits only at 1/64 of the resolution, and adding
   *bottleneck* attention would largely repeat an experiment already run. Any attention argument has to
   be about attention at a finer scale or about cross-frame attention, not about its presence.
2. **Independent per-frame noise, 4-frame context.** Training always conditions on 4 *ground-truth*
   frames (`gen_frac 0`), so the model never sees its own drift. At inference the history is generated,
   and error compounds — the observed mush.
3. **Action conditioning is a side-channel.** A 5-slot adapter injects the action at the bottleneck;
   nothing ties action to *time*. Reversals need "the same scene, suddenly different direction", which
   is a temporal-binding problem.

## 2. What the frontier does (2024–2026)

- **GameNGen** — diffusion model simulating DOOM in real time, >20 fps, 4 DDIM steps, next-frame PSNR
  29.4. Establishes that pixel-space next-frame diffusion *is* a game engine at this scale.
  [arxiv 2408.14837](https://arxiv.org/abs/2408.14837v1)
- **DIAMOND** — pixel-space EDM diffusion world model, **4.4 M params** on Atari 100 k, SOTA there.
  Our current model is in this family; DIAMOND's edge is *agents trained inside it*, not bigger nets.
- **Diffusion Forcing / Causal Diffusion Forcing (CDF)** — trains a causal next-token model where each
  frame has its **own noise level**. Gives variable-horizon training, better long-horizon stability, and
  a natural handle on exposure bias. [arxiv 2407.01392](https://browse-export.arxiv.org/abs/2407.01392?context=cs.LG)
- **IRIS / Δ-IRIS** — VQ autoencoder + autoregressive transformer over discrete tokens; Δ-IRIS emits only
  the *changed* tokens, cutting tokens per frame and speeding training.
  [IRIS ICLR'23](https://iclr.cc/virtual/2023/session/13356)
- **Genie 2 / 3** — autoregressive **latent** diffusion, large transformer dynamics, CFG for action
  control; scale far beyond a 3060 but the recipe (autoencoder → latent frame tokens → causal transformer
  → action conditioning) is the standard shape. [DeepMind blog](https://deepmind.google/blog/genie-2-a-large-scale-foundation-world-model/)
- **Oasis / nanoOasis** — open Minecraft world model distilled to a **13.5 M-param spatiotemporal DiT**
  predicting the next latent from the past 8 latents + action, trained with **EDM preconditioning +
  Diffusion Forcing + context-noise augmentation**. This is the closest published recipe to our budget.
  [nanoOasis](https://huggingface.co/VemVemRu/nanoOasis)

**Takeaway:** the frontier-minimal recipe for a 6 GB card is *not* a bigger U-Net. It is a **small
spatiotemporal transformer with causal temporal attention over latents or patches, trained with
per-frame noise levels and noise-augmented context**. We have none of those three things.

## 3. Candidates, sized for a 6 GB RTX 3060

Frame 96×64×3 = 6,144 px. A patch-8 tokeniser gives 12×8 = **96 tokens/frame**; an 8-frame context is
768 tokens — trivial for attention. Our current training peak is 991 MB, so ~5× headroom exists.

| option | shape | params | est. VRAM @ batch 8 | est. s/step | implements |
|---|---|---|---|---|---|
| **A. Pixel spatiotemporal DiT + DF** | patch-8 tokens, 8 frames, dim 384, 12 blocks, causal temporal + spatial attention, per-frame σ | ~20 M | ~2.5 GB | ~0.5–0.8 | DiT, DF noise, noise-augmented context |
| **B. Latent DiT (Oasis-style)** | VAE 96×64→12×8×8, then DiT on latents, 8 frames | VAE 6 M + DiT 14 M | ~2 GB + 0.5 GB | ~0.6 (plus VAE encode) | + VAE stage, better long-horizon |
| **C. Discrete tokens + AR transformer (Δ-IRIS)** | VQ-VAE 16×16 patches → 24 tokens/frame, causal LM, 8-frame context | VQ 5 M + AR 25 M | ~2 GB | ~0.15 (1 forward, no sampler) | fastest inference; different failure mode |

Option C is the cheapest at inference (one forward pass, no 3-step sampler) and the most efficient to
train per step, but drift with discrete tokens tends to appear as "confidently wrong" scenes rather than
soft mush. Option A is the smallest step from what we have and tests the two hypotheses that matter
(attention, DF) with no autoencoder to debug. Option B is the published recipe and the best long-term bet.

## 4. Recommendation

**Do A first (5 days), then B if A saturates.** A isolates the two changes our measurements point at,
with no new moving parts:

1. **Spatiotemporal DiT** — 12×8 patch tokens per frame, 8-frame context, spatial attention within a
   frame + causal attention across frames, AdaLN-Zero conditioning, action embedded per frame and added
   to that frame's tokens (replacing the 5-slot side adapter).
2. **Diffusion Forcing** — independent σ per frame in the sequence, sampled from a per-frame log-normal,
   with the causal mask. Enables training on 8 frames at once and dropping context during training.
3. **Context-noise augmentation** — corrupt 25–50 % of *history* frames with noise so the model learns
   to continue from its own imperfect outputs. This is the direct fix for the drift we measured.

Expected wins, tied to the failures we can measure: reversal pan ≫ 0.01, static prior below the guard,
and a rollout margin that finally moves off its ceiling.

### Budget: ONE run of 3–5 days — this changes the plan

The compute is a single training run, not a research allotment. At 0.6 s/step (today's speed) 3–5 days
is 430 k–720 k steps; a model 3× slower still gets 240 k–400 k. So:

- **No ablation budget.** One config, chosen before the run starts, with the reasoning written down.
- **Fail fast inside the run.** Go/no-go checkpoints at ~10 %, 25 %, 50 % and 100 % of the step budget,
  with numeric thresholds. A wrong architecture has to be visible at 10 %, while 90 % of the budget is
  still unspent.
- **Size the model to the clock, not the VRAM.** We have ~5× VRAM headroom but a fixed wall clock, so
  params must be chosen such that s/step stays ≤ ~1.5 s (≥ 250 k steps in 5 days). A 20 M DiT at
  ~0.8 s/step gives ~400 k steps and is the sweet spot; a 60 M model at 2.5 s/step gets 170 k steps and
  is likely worse because it is undertrained.

| phase | steps | what is measured | continue if |
|---|---|---|---|
| warm-up | 0–20 k | loss, sampler round-trip, no NaN | loss on the EDM curve, rollout images recognisable |
| **gate 1** | **20 k** | `cf_reversal_eval` pan, `cf_pan_eval` L/R | reversal pan **> 0.2** and both directions non-zero |
| midpoint | 20–150 k | stage_report every 10 k; static guard | render ≥ 34.8, static guard < 42.3 |
| **gate 2** | **150 k** | reversal pan, rank1, rollout stability at 10 s | reversal pan **≥ 0.6** → keep going |
| end | 150 k–budget | final evaluation on held-out + demo seed | reversal pan ≥ 0.9, render ≥ 35.0 |

### Kill criteria (each one spends the remaining days differently)
- **reversal pan < 0.2 at 20 k** → temporal binding is not happening at all; stop and move to discrete
  tokens (C) rather than burning 4 more days on A.
- **reversal pan stuck < 0.6 at 150 k** → attention+DF is insufficient at this scale; the fallback is a
  VAE + latent DiT (B), which spends the remaining time on a smaller token count.
- **static prior > 42.6 while reversal pan is low** → the copy prior dominates; fix the sampler's NOOP
  share and the context-noise level before spending more compute on capacity.
- **render < 34.5 at 20 k** → the patch/token config is wrong for 96×64; fix tokenisation first,
  dynamics second.

## 5. What we reuse (no new infrastructure)

Everything around the model is already built and validated this session and should not be rebuilt:
`native96` data layer + sampler (strata, mirroring), `pair`/`counterfactual` harness, the held-out sets,
`stage_report`, `cf_pan_eval`, `cf_stand_eval`, `cf_reversal_eval`, `psnr_probe --split test`, the
watchdog/supervisor pattern, and the dashboard conventions.

## 6. Sources

- GameNGen: https://arxiv.org/abs/2408.14837v1
- Diffusion Forcing: https://browse-export.arxiv.org/abs/2407.01392?context=cs.LG
- IRIS (ICLR'23): https://iclr.cc/virtual/2023/session/13356
- Δ-IRIS description: https://archive-ouverte.unige.ch/unige:194368
- Genie 2: https://deepmind.google/blog/genie-2-a-large-scale-foundation-world-model/
- DIAMOND (4.4 M pixel diffusion): https://aclanthology.org/2026.findings-aacl.80.pdf
- nanoOasis (13.5 M DiT + DF + context noise): https://huggingface.co/VemVemRu/nanoOasis
