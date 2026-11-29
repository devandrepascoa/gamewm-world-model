# Goal v7 — SuperTux latent world model

**Date** 2026-11-29  
**Status** Active. Supersedes v6 for this experiment.

The latest request replaces the previous pixel transformer with a fresh latent pipeline and caps the first experiment at one nine-hour run on the 6 GB RTX 3060 Laptop. Use 96×64 RGB at 16 Hz, four context frames and 12 destination action IDs. Reuse the native dataset and detached launcher. Keep the previous transformer outside the implementation and checkpoint lineage.

1. Train and freeze a convolutional tokenizer from scratch. Report fixed held-out window reconstruction PSNR after uint8 quantization. Require at least 35 dB before launching production world training.
2. Train a latent-patch transformer from scratch with per-block zero-initialized action AdaLN, independent frame sigmas, EDM sigma_data 0.5, primarily next-frame supervision, minority full-window supervision and history corruption. Deploy three Euler steps with uint8 feedback.
3. Run a 20-update CUDA smoke from a calibrated tokenizer. Verify sample, loss, backward, feedback rollout and media writing. Measure optimizer update wall time, media time, peak reserved VRAM and sampled GPU temperature before choosing the production step count. Launch one detached, resumable production run with the nine-hour wall limit. Write dashboard media at least every 500 updates and checkpoint archives every 5,000. Use the 80 °C limit and record the distinction between observed temperature and an enforced hardware ceiling.
4. Compare held-out RGB rollouts against the previous U-Net's early free rollout of 34.5, 33.5, 31.7, 25.2 and 23.1 dB. Its 35.13 dB one-step number refers to the prior pixel denoise protocol. Report the new latent-noise protocol separately.
5. For playable release, retain the corrected same-state action and stability gates from v6. Use positive engine controls, ≥50 distinct measurable held-out groups per probe, group bootstrap, and count tracker failure as a failed trial. Require ≥80% joint LEFT/RIGHT and JUMP/NOOP success and median commanded displacement at least half the matched GT. Demonstrate a content-preserving sprint→LEFT reversal. Require late 3 s free MSE ≤0.088, late 5 s free MSE ≤0.80× the matched GT-context control and free/reset ≤1.5×. Run the live demo and paired render assessment before claiming playability. Keep scope on the laptop and preserve scratch lineage.

See [implementation, measurements and launch](../latent96_design.md). The v6 step gates were defined for a 500k-update pixel run. This experiment uses its measured nine-hour budget.
