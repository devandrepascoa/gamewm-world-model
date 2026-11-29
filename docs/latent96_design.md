# Latent SuperTux at 96×64 and 16 Hz

The tokenizer has 183,668 trainable parameters. A 2×2 pixel unshuffle preserves the four pixel phases before convolution. Two residual blocks on each side of the bottleneck map RGB to 8×32×48 and back. That is 12,288 latent scalars versus 18,432 RGB scalars (1.5× compression by scalar count). The mild bottleneck gives thin outlines and hard color boundaries room to survive. Training uses pixel MSE plus 0.1 L1. The checkpoint records pooled RGB PSNR after uint8 quantization on 128 fixed, uniform five-frame windows from the held-out test shards. World training requires 35 dB. Per-channel centering and scaling use training windows only and target a standard deviation of 0.5. The world model freezes the calibrated tokenizer.

The 2,874,368-parameter transformer uses 4×4 latent patches, 96 tokens per frame, six blocks of width 160 and five 32-dimensional heads. Alternating spatial attention and causal temporal attention avoid full attention over all 480 tokens. Each destination frame has its own producing action and sigma embedding. Every block has zero-initialized adaptive LayerNorm shift, scale and residual gates. The block starts as an exact identity with unit normalization modulation. Native windows supply the five destination slots. A check against real shards found that native mirroring reversed height while swapping action directions. The two new trainers mirror width and swap LEFT/RIGHT in all five slots.

Each window contributes equal weight. In 85% of windows, the target is supervised and each history slot is independently clean half the time or receives Gaussian noise with sigma drawn uniformly from [0, 0.06]. In the other 15%, all five slots receive independent log-normal noise and are supervised. The EDM loss uses sigma_data 0.5. Deployment starts the target from zero-mean Gaussian noise with standard deviation sigma_max (5), a high-noise approximation to the conditional EDM marginal. Euler takes three updates over a rho-7 schedule from 5 through 0.002 to zero. Four history slots have zero sigma. The decoder produces RGB, the sampler rounds it to uint8, and the next context uses an encoding of those quantized pixels. Use `load_for_play`, `next_frame`, or `rollout` in `gamewm.models.latent96_world`.

World training uses microbatch 4 × 2 accumulation, CUDA BF16, AdamW, EMA 0.999 and warmup with cosine decay. The 500-update dashboard cycle uses fixed held-out and training clips. It reports the four fixed-sigma latent denoise PSNRs and held-out closed-loop PSNR at frames 1–5, 16, 32 and 48. Fixed-sigma PSNR here applies noise in latent space. Compare the playability baseline using aligned RGB rollouts, and document the noise protocol when comparing one-step scores. Archives are saved every 5,000 updates and `latest.pt` is saved after completed media cycles. Resume uses the original deadline, schedule, optimizer state, EMA and RNG state. Keep the exact tokenizer checkpoint paired with the world checkpoint.

## Measurements and launch

| Measurement | Result |
|---|---|
| Held-out tokenizer reconstruction | Pending CUDA |
| Seconds per optimizer update, media cycle, peak VRAM and peak sampled temperature | Pending CUDA |
| Native eligible five-frame windows | 310,150 train and 13,545 held out |
| Offline checks | Action indexing and mirroring on real shards, tokenizer geometry, zero-gate identity, causal attention with nonzero gates, quantized feedback and action queue shifts with a stubbed sampler, and synthetic H.264 media verified |

The sandbox has no accessible NVIDIA device, and SSH could not resolve the laptop. Both training entry points stopped with `RuntimeError: CUDA required; PyTorch cannot access an NVIDIA GPU`. The standing review session also failed to initialize on a read-only filesystem. GPU smoke, standing approval and a training-budget estimate are pending.

NVML binds to the single physical NVIDIA GPU. The trainer synchronizes before admitting work, inserts idle time for at most 85% scheduled duty, cools from 75 °C to 70 °C and aborts at any observed reading of 80 °C or higher. Work is admitted in microbatch-sized bursts and once per rollout transition. This is a sampled software guard. An absolute physical ceiling requires a verified hardware thermal limit. GPU overshoot, sensor behavior and cooling have yet to be measured on the laptop.

After standing review, launch the tokenizer and the 20-update pilot using the laptop worktree and its existing environment. To keep the full first experiment inside nine hours, use the same absolute deadline for both phases and, if charged to the experiment, its smoke. Run these commands from the repository root. Choose fresh run paths. Keep smoke output outside the dashboard's checkpoint directory.

```bash
export PYTHONPATH=src
export GAMEWM_ROOT="$PWD"
export LATENT96_DEADLINE="$(( $(date +%s) + 9 * 3600 ))"
scripts/detach.sh /tmp/latent96-tokenizer.log .venv/bin/python -m gamewm.train.latent96_tokenizer_train --out data/ckpt/latent96_tokenizer --deadline "$LATENT96_DEADLINE"
```

After tokenizer training produces a calibrated checkpoint:

```bash
scripts/detach.sh /tmp/latent96-smoke.log .venv/bin/python -m gamewm.train.latent96_world_train --smoke --out /tmp/latent96-world-smoke --tokenizer data/ckpt/latent96_tokenizer/latest.pt --deadline "$LATENT96_DEADLINE"
```

Use the reported mean from updates 6–20 plus the measured media time divided by 500. Reserve setup, checkpoint and thermal headroom when selecting `STEPS` from the remaining wall time. Start only one production world run. Preserve the original arguments and add `--resume` to recover it.

```bash
scripts/detach.sh /tmp/latent96-world.log .venv/bin/python -m gamewm.train.latent96_world_train --steps "$STEPS" --out data/ckpt/latent96_world --tokenizer data/ckpt/latent96_tokenizer/latest.pt --deadline "$LATENT96_DEADLINE"
```

## Most likely failures

- The tokenizer softens moving edges or drops small sprites even if its aggregate PSNR passes. Inspect quantized reconstructions on moving and jump windows.
- The model follows history and underuses the new command, particularly on reversals and jumps. The same-noise LEFT/RIGHT RMS is a wiring diagnostic. Certified holdout action probes still determine playability.
- Feedback may drift or high-noise Euler may lose scene detail. Check the early RGB rollout curve against 34.5, 33.5, 31.7, 25.2 and 23.1 dB, and test 3–5 s stability. Thermal waits and VRAM pressure may also cut the number of useful updates in nine hours.
