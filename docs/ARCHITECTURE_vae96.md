# Architecture — latent world model for SuperTux (`vae96` / goal v9→v15)

A pixel-art world model that plays SuperTux L1 at 96×64, 16 Hz, 12 discrete actions, from a
4-frame history. Two stages: a frozen convolutional VAE compresses frames into a small latent, and a
diffusion transformer predicts the next latent conditioned on actions and history.

**Lineage.** Built after a 5.72 M conv U-Net (DIAMOND-style, `edm96_*`) whose attention lived only in
two 12×8 mid blocks and which had no temporal mixing at all. This page documents what replaced it.

---

## 1. End-to-end picture

```mermaid
flowchart LR
    subgraph Game
      F["4 history frames<br/>96×64×3 RGB8"]:::io
      A["5 action IDs<br/>a[s-1..s+3]"]:::io
    end

    F --> E["VAE encoder<br/>0.93 M params"]:::model
    E --> Z["latent history<br/>4 × 8×16×24"]:::latent

    Z --> TF["diffusion transformer<br/>67.28 M params, 20 blocks"]:::model
    A --> TF
    N["σ · ε<br/>noise"]:::io --> TF
    TF --> ZN["predicted latent<br/>8×16×24"]:::latent
    ZN --> D["VAE decoder<br/>frozen"]:::model
    D --> OUT["next frame<br/>96×64×3 RGB8"]:::io
    OUT -.->|feedback| F

    classDef io fill:#1f6feb22,stroke:#1f6feb,color:#c9d1d9
    classDef model fill:#2ea04322,stroke:#2ea043,color:#c9d1d9
    classDef latent fill:#8957e522,stroke:#8957e5,color:#c9d1d9
```

Two independent networks, trained in two stages, connected only by the latent tensor. Gradients never
cross from the transformer into the codec.

---

## 2. Stage 1 — the codec (frozen tokenizer)

```mermaid
flowchart TB
    X["96×64×3 RGB8<br/>18,432 scalars"]:::io
    X --> PU["PixelUnshuffle(2)<br/>→ 24×48×12"]
    PU --> C1["Conv3×3 12→48 + SiLU"]
    C1 --> C2["Conv3×3 stride 2 48→96 + SiLU<br/>→ 96×12×24"]
    C2 --> R["2 × ConvResidual(96)"]
    R --> MU["Conv1×1 96→16<br/>= 8 mean + 8 logvar"]:::latent
    MU --> Z["latent z<br/>8×16×24<br/>3,072 scalars"]:::latent
    Z --> DC1["Conv3×3 8→96 + SiLU"]
    DC1 --> DR["2 × ConvResidual(96)"]
    DR --> DC2["Conv3×3 → 4·48, PixelShuffle(2)"]
    DC2 --> DC3["ConvResidual(48)"]
    DC3 --> DC4["Conv3×3 → 12, PixelShuffle(2)"]
    DC4 --> Y["reconstruction<br/>96×64×3 RGB8"]:::io

    classDef io fill:#1f6feb22,stroke:#1f6feb,color:#c9d1d9
    classDef latent fill:#8957e522,stroke:#8957e5,color:#c9d1d9
```

| property | value |
|---|---|
| type | convolutional **VAE** (not a plain AE) |
| parameters | **0.933 M** |
| latent | **8 × 16 × 24 = 3,072** scalars per frame |
| compression | **6×** scalars, **4×** spatial area (96×64 → 16×24) |
| objective | `MSE + 0.05·edge-L1 + 1e-5·KL` |
| deploy path | **posterior mean** (deterministic — no sampling jitter) |
| reconstruction | **34.97 dB** mean per-frame on 2,400 held-out `valid_val` frames; 32.10 dB pooled on the 128-window test self-test; edge PSNR 27.26 |
| worst-case | 26 dB frames, no collapses; 71 % of frames above 33 dB |

### Latent calibration (why `σ_data = 0.5`)

```mermaid
flowchart LR
    R["raw encoder output<br/>(any scale)"] --> S["accumulate per-channel<br/>mean & second moment<br/>on TRAIN frames only"]
    S --> C["center = per-channel mean"]
    S --> D["sd = sqrt(E[z²] − center²)"]
    C --> Q["encode: (raw − center) / scale"]
    D --> SC["scale = sd / 0.5"]
    SC --> Q
    Q --> OUT["calibrated latent<br/>per-channel std = 0.5"]:::latent
    classDef latent fill:#8957e522,stroke:#8957e5,color:#c9d1d9
```

The codec's latent has per-channel standard deviation pinned to **0.5**, which is exactly EDM's
`σ_data`. Getting this wrong mis-scales the whole denoiser — that bug class already produced a
"model that outputs black" earlier in this project.

A second calibration maps **pixel** noise to **latent** noise, because the encoder is nonlinear:

| pixel σ | 0.05 | 0.20 | 0.50 | 1.00 |
|---|---|---|---|---|
| measured latent σ | 0.391 | 0.473 | 0.714 | 0.994 |

`pixel_noise_sigmas` is fitted by encoding `x + σε` and measuring `RMS(E(x+σε) − E(x))`, so the
matched-noise probe never feeds the model an unseen noise scale.

---

## 3. Stage 2 — the diffusion transformer

### 3.1 Tokens: 96 per frame

The latent is 8 channels on a 16×24 grid. Patching in 2×2 latent cells (each cell = 4×4 source
pixels) gives an **8 × 12 = 96-token** grid:

```
latent 8×16×24                     tokens 8×12 = 96
┌────────────────────────┐         ┌──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┐
│ 2×2 cell → 1 token     │         │  │  │  │  │  │  │  │  │  │  │  │  │
│ 8 ch × 4 cells = 32    │  ────►  ├──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┤
│ values per token       │         │  │  │  │  │  │  │  │  │  │  │  │  │
└────────────────────────┘         └──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┘
                                             96 tokens / prediction
```

The **four history frames ride in the channel dimension**, not as extra tokens. The input to the
patch convolution is:

```
context (4 × 8 ch) + noisy target (8 ch) = 40 channels
+ fixed 2-D sin/cos positions (512-dim, frequencies 10000^(−i/128))
→ Conv2d(40 → 512, k=2, stride=2) → 96 tokens of width 512
```

That is the single biggest design trade-off in the model: **96 tokens instead of 480** (5 frames ×
96), which is what makes 67 M parameters affordable on a 6 GB laptop. The cost is that context frames
are conditioning only — they carry no gradient.

### 3.2 One block (× 20)

```mermaid
flowchart TB
    X["tokens x<br/>96 × 512"]:::latent
    C["conditioning vector<br/>64"]:::io
    A["AdaLN-Zero<br/>Linear(64 → 3072)<br/>zero-initialised"]
    C --> A
    A -->|"shift, scale, gate ×2"| N1

    subgraph BLOCK["one of 20 identical blocks"]
      N1["LayerNorm (no affine)"]:::model
      N1 --> AT["Multi-head self-attention<br/>8 heads × 64<br/>global over all 96 tokens<br/>F.scaled_dot_product_attention"]:::model
      AT --> G1["x + gate_a · attn_out"]:::model
      G1 --> N2["LayerNorm (no affine)"]:::model
      N2 --> ML["MLP 512 → 2048 → 512<br/>GELU"]:::model
      ML --> G2["x + gate_f · mlp"]:::model
    end

    X --> N1
    G2 --> OUT["tokens x"]:::latent

    classDef io fill:#1f6feb22,stroke:#1f6feb,color:#c9d1d9
    classDef model fill:#2ea04322,stroke:#2ea043,color:#c9d1d9
    classDef latent fill:#8957e522,stroke:#8957e5,color:#c9d1d9
```

Every block gets its **own** AdaLN-Zero modulation (DiT / Peebles & Xie 2023). Because the six
modulation outputs are zero-initialised, each block starts as the identity function and learns how
much conditioning to inject — that is what makes a 20-block network trainable from scratch.

### 3.3 Conditioning vector

```mermaid
flowchart LR
    A["5 action IDs<br/>Embedding(12 → 32)<br/>= 160"]:::io
    S["target σ<br/>128 Fourier features<br/>of log(σ)/4"]:::io
    H["4 history σ values<br/>log1p(σᵢ / 0.06)<br/>= 4"]:::io
    A --> CAT["concat<br/>160 + 128 + 4 = 292"]
    S --> CAT
    H --> CAT
    CAT --> L1["Linear(292 → 512) + SiLU"]
    L1 --> L2["Linear(512 → 64)"]
    L2 --> OUT["per-block AdaLN input<br/>64"]:::latent
    classDef io fill:#1f6feb22,stroke:#1f6feb,color:#c9d1d9
    classDef latent fill:#8957e522,stroke:#8957e5,color:#c9d1d9
```

The four history-σ inputs are a **zero-initialised extension** of the original 288→512 layer, so a
checkpoint trained before they existed loads unchanged and the new inputs have exactly zero effect at
step 0. They tell the model *how degraded its own history is* — the GameNGen trick (corrupt the
context, then hand the model the noise level).

### 3.4 Output

```
96 tokens × 512  →  LayerNorm(affine)  →  Linear(512 → 32)
                 →  reshape to 8×12 × (8 ch × 4 cells)
                 →  PixelShuffle(2)    →  8×16×24 latent
```

### 3.5 Sizes

| item | value |
|---|---|
| parameters | **67,283,424** (asserted at construction) |
| width / depth / heads | 512 / 20 / 8 × 64 |
| tokens per prediction | 96 |
| conditioning width | 64 |
| compute per update | ~1.16 TFLOP forward+backward at batch 32 |
| VRAM | ~2.9 GiB reserved of 6 GB |
| step time | 0.20–0.23 s/update (two-target training), 87 °C |

---

## 4. Training

### 4.1 Objective — EDM, next frame only

Continues the EDM formulation (`σ_data = 0.5`) from the U-Net generation:

```python
σ     ~ 90 % log-normal(loc −1.2, scale 1.2) truncated to [0.01, 5]
        10 % point mass at σ = 5
z_hat = D_θ(c_in·(z + σε), σ, context, actions, history_σ)   # denoise
c_skip = σ_data² / (σ² + σ_data²)
c_out  = σ·σ_data / √(σ² + σ_data²)
loss  = w(σ) · (c_skip·(z+σε) + c_out·D_θ − z)² ,  w(σ) = (σ²+σ_data²)/(σ·σ_data)²
```

### 4.2 Two-target feedback — the mechanism that mattered

The two runs that set the reference bar (`edm96_world`, `edm96_bal`) used the U-Net's single-step
feedback branch on **100 %** of updates and never used generated history. This model ports that
branch, reusing the denoise already computed for pass one so it costs **zero extra sampler calls**:

```mermaid
sequenceDiagram
    participant W as window (6 real frames)
    participant E as encoder (frozen)
    participant M as transformer
    participant D as decoder (frozen)

    W->>E: frames 0..3 (37.5 % corrupted)
    E-->>M: z0..z3
    M->>M: pass 1: denoise z4 | z0..z3, σ_hist=[σ,σ,σ,σ]
    M-->>D: ẑ4 (detached, no grad)
    D-->>E: RGB8 → re-encode
    E-->>M: feedback4
    M->>M: pass 2: denoise z5 | z1,z2,z3,feedback4, σ_hist=[σ,σ,σ,0]
    Note over M: loss = 0.5·L4 + 0.5·L5<br/>one AdamW + EMA step
```

Because the substitution is detached and RGB8-quantised, the model sees exactly the kind of state it
will see in deployment — its own decoded output — while no gradient flows through the codec.

```
pass 1:  [z0 z1 z2 z3]              → ẑ4        supervised against z4
              ↓ decode → RGB8 → encode (no_grad)
pass 2:  [z1 z2 z3 ẑ4_rgb8]         → ẑ5        supervised against z5
```

### 4.3 History corruption

| parameter | value |
|---|---|
| share of windows corrupted | **37.5 %** |
| σ | one draw per window, `U(0, 0.06)`, shared across the four frames |
| space | **pixel** space in [-1,1], independent per element, then clipped and rounded to RGB8 before encoding |
| conditioning | `log1p(σᵢ / 0.06)` per slot; `[σ,σ,σ,σ]` on pass 1, `[σ,σ,σ,0]` on pass 2 |

### 4.4 Optimiser and schedule

| item | value |
|---|---|
| optimizer | AdamW, β=(0.9, 0.999), weight decay 0.01, grad-clip 1.0 |
| LR | 2e-4, 2,000-step warmup, cosine to 2e-5 |
| batch | 32 six-frame windows, no accumulation |
| precision | BF16 compute, FP32 loss / optimiser / EDM arithmetic, fused Flash SDPA |
| EMA | 0.999 |
| budget | 400,000 updates (≈ 16–28 h on the laptop RTX 3060) |

---

## 5. Sampling

The model ships a **one-shot** sampler: start from `5·N(0, I)` and take a single denoise step at
σ = 5.

```mermaid
flowchart LR
    N["x = 5·ε<br/>ε ~ N(0,I)"]:::io --> DN["denoise at σ = 5<br/>EDM preconditioning"]:::model
    DN --> Z["ẑ  (latent)"]:::latent
    Z --> DEC["decode → RGB8"]:::model
    DEC --> OUT["frame"]:::io
    classDef io fill:#1f6feb22,stroke:#1f6feb,color:#c9d1d9
    classDef model fill:#2ea03e22,stroke:#2ea03e,color:#c9d1d9
    classDef latent fill:#8957e522,stroke:#8957e5,color:#c9d1d9
```

This is deliberate, not a shortcut. Measured on the same 48-frame clip, same context/actions/seeds:

| denoiser calls | pooled PSNR | p95 latency | playable FPS |
|---|---|---|---|
| **1 (shipped)** | **26.70 dB** | 35–51 ms | 23–28 |
| 2 | 26.81 dB | 46–73 ms | 16 |
| 3 | 26.79 dB | 66–96 ms | 12 |
| 7 (Heun) | **20.18 dB** | 145–195 ms | 6 |

**Iterating through intermediate σ makes this model 6.5 dB worse.** Diagnosis: training corrupts the
*true* target latent, while the sampler's intermediate states are the model's own predictions. At
σ = 0.01, `c_skip = 0.9996`, so the learned correction is scaled by ~1 % and cannot repair
accumulated error:

| σ | Heun-path state | direct clean+noise |
|---|---|---|
| 5.0 | 27.15 | 27.58 |
| 1.29 | 27.64 | 28.13 |
| 0.20 | 25.97 | 30.63 |
| **0.01** | **20.37** | **41.81** |

A multi-step sampler would only pay off if the model trained on its own iterated states. Heun remains
available as `rollout_heun_*` for historical comparability.

---

## 6. Evaluation

Scoring the decoded rollout against raw GT charges the codec's error to the dynamics model, so two
protocols are logged:

| metric family | reference | meaning |
|---|---|---|
| `rollout_deploy_*` (**primary**, gates) | `decode(encode(GT))` | one-shot sampler; dynamics error only |
| `rollout_heun_*` (baseline) | `decode(encode(GT))` | seven-call Heun, historical |
| `*_codec_ceiling_*` | raw GT | codec's own reconstruction error |
| `*_headroom_db` | ratio | `10log10(1 + MSE(pred, codec_GT) / codec_MSE)`; 0 = matches the codec reference |

**Matched audit** (8 test runs × 48 frames, identical initial frames, actions, seeds):

| horizon | this model (1 call) | `edm96_bal` (3 calls) | `edm96_world` (3 calls) |
|---|---|---|---|
| 1 | **25.77** | 24.79 | 24.10 |
| 5 | **21.36** | 24.45 | 22.05 |
| 16 | 17.71 | **21.03** | 17.72 |
| 48 | 17.22 | **18.25** | 16.65 |
| pooled | 18.17 | **20.70** | 17.99 |

At 94.5 k steps the latent model led at frame one but degraded faster; the U-Net was nearly flat to
five frames. The two-target feedback branch (active from 43.7 k) is the mechanism aimed at exactly
that drift gap.

---

## 7. Playing it

```bash
cd /tmp/gw-edm96
REPO="$HOME/Documents/deepseek-harness/default-workspace/gamewm"
S="$REPO/data/supertux_l1_96_16"
env PYTHONPATH=src "$REPO/.venv/bin/python" -m gamewm.scripts.vae96_play \
  --root "$REPO" \
  --ckpt "$HOME/.vae96-play/world.pt" \
  --checkpoint-sha256 "$(cat "$HOME/.vae96-play/world.pt.sha256")" \
  --codec "$REPO/data/ckpt/vae96/codec.pt" \
  --clip-file "$S/shards/train/runs_l1_patterns_stopgo_3250_2.npy" \
  --actions-file "$S/actions/train/runs_l1_patterns_stopgo_3250_2.npy" \
  --start 77 --keep-seed-actions --steps 1
```

Arrow keys steer · Space jump · A action · R reset · Q quit. The player's video path is identical to
the evaluator's rollout, so what is played is what the metrics measure.

---

## 8. Known limitations

1. **Codec ceiling.** A perfect latent prediction still decodes to ≈32 dB on the test split against
   the inherited 34.5 dB frame-1 bar. Raw-parity claims need a better codec or measurable error
   cancellation.
2. **No certified action evaluation.** The LEFT/RIGHT and JUMP/NOOP probes have never been run
   against this model; the old counterfactual runner still has a stale-action-queue bug.
3. **Long-horizon drift.** The two-target branch is the fix under test; the matched audit still shows
   a ~2.4 dB pooled deficit versus `edm96_bal`.
4. **Context frames carry no gradient** — 96 tokens instead of 480 is a budget choice on a 6 GB card,
   not a claim that it is optimal.
5. **One-shot sampler** means the model is not doing iterative refinement; the diffusion framing is
   honest only in the "denoise a fully-noised latent once" sense.

---

## 9. Code map

| file | role |
|---|---|
| `src/gamewm/models/vae96.py` | VAE codec: encoder/decoder, posterior, calibration buffers, `encode`/`decode` |
| `src/gamewm/train/vae96_codec_train.py` | stage-1 training, held-out self-test, calibration, `codec.pt` export |
| `src/gamewm/models/vae96_world.py` | transformer, EDM preconditioning, integrators, `next_frame` |
| `src/gamewm/train/vae96_train.py` | stage-2 training: two-target feedback, corruption, schedules, logging |
| `src/gamewm/train/vae96_eval.py` | rollout + one-step evaluation, codec-relative metrics |
| `src/gamewm/train/vae96_media.py` | dashboard videos and PNG grids (five contexts) |
| `src/gamewm/models/loader96.py` | checkpoint/codec loading for evaluation and play |
| `src/gamewm/scripts/vae96_play.py` | pygame player + headless latency measurement |
| `src/gamewm/scripts/vae96_matched_rollout.py` | matched U-Net vs latent-model audit |
| `src/gamewm/scripts/vae96_sampler_audit.py` | the multi-step vs one-shot diagnosis |

## 10. Glossary

- **EDM** — Karras et al. 2022 continuous-noise diffusion with σ-dependent preconditioning and loss weighting.
- **AdaLN-Zero** — DiT's conditioning scheme: LayerNorm modulation produced by a zero-initialised linear layer.
- **Codec ceiling** — the best PSNR achievable by decoding a perfect latent prediction; a hard cap on rollout quality.
- **Two-target feedback** — training pass 2 on a context that contains the model's own detached, RGB8-quantised output from pass 1.
- **Deploy sampler** — the one-shot σ = 5 sampler used by the demo and by `rollout_deploy_*` metrics.
- **σ_data** — the standard deviation of the data distribution, here the calibrated latent std of 0.5.

---

*Sources: the code in this repository (constants quoted from source, not from memory), plus Peebles & Xie 2023 (DiT), Karras et al. 2022 (EDM), Alonso et al. 2024 (DIAMOND), Chen et al. 2024 (Diffusion Forcing), and the GameNGen context-corruption trick. Measured numbers are from the runs in `data/ckpt/`.*
