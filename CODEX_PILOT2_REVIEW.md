# SuperTux world model pilot 2 review

**Let the second 15,000-step pilot finish.** The event-weighting and holdout fixes work on the current dataset. Live test evaluation still uses the old action alignment, so its scores cannot isolate the effect of the action change. Rescore the saved checkpoints afterward with consistent alignment and matched sampler settings.

## Findings in priority order

1. **Training and live test use different action alignment.** Training, validation, and dashboard previews now slice actions from one video frame earlier. Live test and the standalone rollout script still use the original slice. On the exact dashboard test batch, the two slices differ in **16 of 32 chunks**, affecting 19 of 128 individual action masks. The one-frame shift is a reasonable approximation for the existing captures. Verifying it requires logging the masks the engine actually applied during the three physics ticks leading into each target frame. Share one action-slicing helper across training, evaluation, and rollout. [Training and test slices](src/gamewm/train/loop.py#L333) · [Training batch](src/gamewm/train/loop.py#L401) · [Standalone rollout](src/gamewm/scripts/rollout.py#L77)
2. **The new gate measures action sensitivity at a noise level that still exposes the future.** The action variants share noise, which improves the comparison. The gate still supplies a noisy version of the true future at `t=0.5` and measures any output change. The one-step sampler starts from pure noise at `t=1`. Run same-state left/right and jump/no-jump branches from shared model noise and score signed avatar displacement and jump onset. [Gate evaluation](src/gamewm/scripts/gate_eval.py#L125)
3. **Resume restores the best score and then resets it.** The loop reads `best_psnr` from the checkpoint and subsequently assigns `-1e9`, allowing the first evaluation after resume to replace a higher-scoring artifact. The CSV cleanup does remove rows later than the resume checkpoint. The current run started fresh, so this matters if it is resumed. [Best-score restore](src/gamewm/train/loop.py#L325) · [Best-score reset](src/gamewm/train/loop.py#L367)
4. **The new MP4 repeats a static contact sheet.** The encoder receives the same eight-frame strip at every frame. Keep the PNG strip for inspecting seams and encode one ground-truth/prediction pair per MP4 frame to show motion. The dashboard now draws validation and test together, while the summary card still labels pooled PSNR as `h4`. The true h4 metric measures only the fourth generated frame. [Video writer](src/gamewm/train/loop.py#L181) · [Dashboard card](src/gamewm/scripts/dashboard.py#L170)

## Verified fixes

- **Event weights.** Compared the updated weights before dedup against the intended intervals for all **983,241** regular training windows. There were zero mismatches. [Event weighting](src/gamewm/data/dataset.py#L143)
- **Idle holdout.** All **300** retained idle candidates pass the training mask and stay outside the validation and test bands. Applying the regular mask reduced the pool from 1,027 candidates, so coverage of stationary behavior still deserves a check. [Idle index](src/gamewm/data/dataset.py#L181)
- **Offline evaluation mask.** The default validation file selection now produces **44 valid clips with zero mask violations**. The previous path returned 77 invalid clips among 80 selected. [Offline evaluator](src/gamewm/scripts/evaluate.py#L32)

## Early pilot 2 readout

At the review snapshot, `l1_x0_pilot2` was at **2,140 / 15,000** steps. Its first evaluation, at step 1,500, reported **14.33 dB validation** and **14.23 dB test**, with one sampling step. Pilot 1 used eight sampling steps. Pilot 2 also enables shard preloading and uses the corrected event and idle sampling. A direct comparison of the live scores mixes these changes with the test alignment mismatch. [Pilot 2 metrics](data/ckpt/l1_x0_pilot2/metrics.csv) · [Live dashboard](http://127.0.0.1:7860/)

On the same ground-truth preview at step 1,500, the ratio of pixel jumps at 6×6 patch seams to jumps elsewhere dropped from **5.76× to 2.87×** across vertical seams and from **2.31× to 1.95×** across horizontal seams. The grid is weaker in this preview. Compare both pilots with the same sampler, context, actions, and noise before attributing the difference to training. [Pilot 1 preview](data/ckpt/l1_x0_pilot/samples/step_0001500.png) · [Pilot 2 preview](data/ckpt/l1_x0_pilot2/samples/step_0001500.png)

The review used read-only dataset checks, the live dashboard, and saved previews. The training process and checkpoints were left untouched.
