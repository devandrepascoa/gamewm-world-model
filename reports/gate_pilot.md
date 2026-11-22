# Gate evaluation

- checkpoint: `data/ckpt/l1_x0_pilot/best.pt` (step 13500)
- sampler steps: 8

## val (32 windows)

- repeat-last: MSE 0.0262 / PSNR 21.84 dB
- model (8-step sample): MSE 0.0231 / PSNR 22.39 dB
- per-frame PSNR h1/h2/h3/h4: 24.60 / 23.00 / 21.85 / 20.92
- x0 MSE per t: t=0.3: 0.0060, t=0.5: 0.0086, t=0.7: 0.0111, t=0.9: 0.0128
- x0 MSE with zeroed context: t=0.3: 0.0234, t=0.5: 0.2131, t=0.7: 0.4974, t=0.9: 0.5550

- action counterfactuals (n=10): rel_effect zero=0.0241, flip=0.0336, noise-control=0.0745

## test (32 windows)

- repeat-last: MSE 0.0406 / PSNR 19.93 dB
- model (8-step sample): MSE 0.0433 / PSNR 19.65 dB
- per-frame PSNR h1/h2/h3/h4: 21.36 / 20.21 / 19.16 / 18.43
- x0 MSE per t: t=0.3: 0.0097, t=0.5: 0.0147, t=0.7: 0.0194, t=0.9: 0.0256
- x0 MSE with zeroed context: t=0.3: 0.0296, t=0.5: 0.1987, t=0.7: 0.4747, t=0.9: 0.5267

- action counterfactuals (n=14): rel_effect zero=0.0340, flip=0.0441, noise-control=0.0896

