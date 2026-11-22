# Independent review request — SuperTux world model (training pipeline + current run)

You are an independent, skeptical senior ML engineer reviewing this work. **Do not modify files**; this is a read-only review. Reproduce anything you doubt with the commands below. Report concrete defects with file/line, triggering conditions, expected vs observed behavior, and impact. Where you find no defect, say what you checked. Prioritize the most consequential claims first.

## 1. Goal and user constraints

- Build a **world model for SuperTux level 1** (`welcome_antarctica`), not a policy.
- Must be **playable in real time by a human** (keyboard drives a generated world). Laptop GPU is an RTX 3060 Laptop 6 GB; if realtime fails there it must work on a rented GPU (4090/A6000).
- Video resolution **48×36 RGB, 20 fps**; 6-bit action masks (LEFT/RIGHT/JUMP/ACTION/DOWN/UP), physics 60 Hz (3 ticks/frame).
- Overfit level-1 visuals, but learn general dynamics (movement, jumping, enemies, blocks, coins, power-up transitions small→big egg and big→fire flower, damage/shrink).
- Architecture decisions already agreed: pixel-space 3D DiT, rectified flow, context C=16 / target T=4 (20-frame windows = 5 temporal patches ×6×8 = **240 tokens**), action conditioning, action dropout 10%, EMA, fp16.

## 2. Environment / reproduction

```bash
cd gamewm
. .venv/bin/activate                       # torch 2.7.1+cu126, RTX 3060 Laptop 6GB
python tests/verify_training.py --gpu      # expectation: 7/7 pass
python -m gamewm.scripts.dashboard --port 7860   # live dashboard (http://127.0.0.1:7860)
```

Current training run (snapshot at step 5,720 / 15,000):
- output dir: `data/ckpt/l1_x0_pilot/` (`last.pt`, `ema.pt`, `best.pt`, `ckpt_0005000.pt`, `log.csv`, `metrics.csv`, `samples/`)
- restart command:
  `python -m gamewm.train --config configs/l1_48_act2.yaml --steps 15000 --out data/ckpt/l1_x0_pilot --eval-every 1500 --ckpt-every 5000 --workers 8 --resume`
- metrics so far (EMA, 8-step sampler):

| step | val loss | val PSNR@h4 | test loss | test PSNR@h4 |
|---|---|---|---|---|
| 1500 | 0.0705 | 15.38 | 0.0718 | 14.98 |
| 3000 | 0.0279 | 16.14 | 0.0334 | 14.67 |
| 4500 | 0.0208 | 17.41 | 0.0276 | 15.43 |

train loss at 5,720: **0.0128** (`log.csv`); s/step ≈0.09–0.10 (GPU util 22–50%, temp ~77–86 °C).
Repeat-last baseline on the same val windows: **≈19.9 dB** (MSE ~0.041) — the model is not above it yet.

## 3. Code map

| path | role |
|---|---|
| `src/gamewm/models/dit.py` | 3D DiT: patch `(4,6,6)`, dim 256, depth 8, heads 4, AdaLN-zero, learned 3D pos, action MLP added to timestep embedding, `in_ch=9` (3 rgb + 6 action channels on target frames) |
| `src/gamewm/diffusion/flow.py` | **x0-parameterization**: `corrupt()` returns `(x_t, x0)`; `sample_chunk()` fixed-eps reparameterized sampler; `rollout()` |
| `src/gamewm/train/loop.py` | training loop, EMA, weighted sampler, val+test eval every `eval_every`, EMA sample videos, checkpoint rotation, resume |
| `src/gamewm/data/dataset.py` | `WindowDataset`: valid-window index, event boosts, dedup weights, idle windows, in-RAM preload option (currently **disabled** in config), `ShardDataset` wrapper |
| `src/gamewm/train/__main__.py` | CLI (`--config/--resume/--steps/--out/--eval-every/--ckpt-every/--workers`) |
| `src/gamewm/scripts/{dashboard,evaluate,rollout,bench_infer,state_probe}.py` | tooling |
| `tests/verify_training.py` | 7 invariant/gate tests (flow algebra, EMA, metrics, dataset invariants, overfit gate, action-path sensitivity) |
| `configs/l1_48_act2.yaml` | main config (see §6) |
| `data/supertux_l1_48/` | shards/actions/states/valid + `manifest.json`, `event_frames.json`, `novelty/` |

## 4. How we got here (context you should verify, not trust)

1. First pilot used **velocity-parameterized** flow. It plateaued at loss ≈0.47, samples were noise, val PSNR ≈9.3 dB even at 15k steps.
2. Diagnostic A/B on 8 fixed windows: direct **x0 regression** reached MSE ~0.006; velocity training plateaued ~0.45 on the same task.
3. Independent reviewer's explanation: **output-rank bottleneck** — the head maps `dim=256 → out_ch=3·4·6·6=432` per token, so outputs live in a ≤256-dim subspace; velocity target contains full-rank unit-variance ε (floored at ~0.41/element, flat over t); x0 target is effectively rank ~114 and representable. Hence x0-parameterization, not a t-sampling fix.
4. Switched to x0 objective. Overfit test with real `corrupt()` + sampler: train loss 0.0022, sampled MSE 0.0014 (8 steps). Real pilot now improving: 15.4 → 16.1 → 17.4 dB val over 1.5k–4.5k steps, loss 0.47→0.013.
5. Data work earlier: action↔frame alignment was off by 1–3 ticks; fixed by realigning all runs (`tick0 = 3*(READY//3+1)`) and verified with an engine-side capture-tick sidecar. Frame-level holdout bands: val x∈[1600,2400), test x∈[4200,6000) excluded from train (`tests/verify_training.py` asserts no leakage). Seven duplicate train/test runs were removed.

## 5. What to review (prioritized)

1. **x0 sampler correctness and quality**: read `flow.py::sample_chunk`. Is the fixed-ε reparameterization right? Endpoint behavior (t=1, t=0, last model call at t=1/steps), clamping `x0_hat` to [-1,1], interaction with `rollout()` (autoregressive context shift), action conditioning in sampler vs training? Also: given the head-rank finding, what is the expected detail ceiling of this architecture, and is the sampler hiding or exposing it?
2. **Training configuration**: `configs/l1_48_act2.yaml` + `loop.py`. LR 2e-4 cosine over 100k, warmup 500, batch 16, EMA 0.999, fp16+GradScaler, grad clip 1.0, action dropout 0.1, context noise 0.3 (σ0.05) + stale-context 0.1, weighted sampler (event boosts ×8/×6/×3, dedup factor 0.5 below novelty 0.3), idle window mixing 5%. Is there a scheduling/EMA/regularization mistake? Is 100k steps (1.63 epochs over 1.09M windows) enough for this model/data, and what is the best way to decide?
3. **Evaluation methodology** (`loop.py::evaluate_val`, `scripts/evaluate.py`):
   - Val/test batches are stratified one-window-per-run (max 64/32) — is this representative?
   - PSNR at h=1/2/4 from a *sampled* chunk (not teacher forcing) — is the reported number comparable to the repeat-last baseline? Define horizons precisely.
   - Missing per-t x0 MSE, context-ablation control (zero context), copy-x_t control, motion/direction metrics. The reviewer flagged that aggregate x0 MSE can look good from copying.
   - Action-gap test in `scripts/evaluate.py` is known-blind: random intra-chunk permutation changes actions in only ~37% of chunks; zeroing changes velocity ~0.8%. How should action sensitivity be measured properly for this model?
4. **Data pipeline** (`data/dataset.py`, `build_event_frames.py`, `split_val_band.py`):
   - Event-window boost math: events boosted for starts `s ∈ [f-19,f]` (state) / `[f-19,f-16]` (transitions). Check this against window/target conventions.
   - Idle-window mixing from `dmg2`/probe runs; novelty/dedup calibration (42.5% of windows had mean novelty <0.5 at threshold 0.5; config uses threshold 0.3/factor 0.5).
   - Holdout masks and boundary leakage (tests check bands, but 64-px tile buckets can straddle).
5. **Speed/throughput**: GPU util 22–50%, s/step 0.09–0.10 despite a pure-compute benchmark of ~0.035 s/step at this config. `WindowDataset(preload_shards=True)` exists but is disabled. What is the most likely bottleneck and the right fix (preload, workers, batch size, persistent workers, file format)? Note: no changes should be made during review.
6. **Playability path (not yet implemented)**: planned split client/server (`gamewm/play/server.py` + pygame client), 4-frame chunks at 20 fps, double-buffered generation, torch.compile/CUDA graphs, optional few-step distillation; 3060 budget measured at ~77 ms/chunk for 8 sampler steps. Review the plan's feasibility and missing pieces (input latency, drift, seed context).

## 6. Known open issues / caveats (already accepted or pending)

- Repeat-last baseline (~19.9 dB) not yet beaten; pilot may simply be undertrained. Decide from the loss curve whether to extend steps or change the target parameterization (e.g., residual from last context frame) — do not assume the current trajectory is sufficient.
- `dashboards` and `evaluate.py` have had multiple bugs (JS syntax, query-string routing, mp4v codec, SSIM channel handling); dashboard now verified in headless Chromium. Any remaining suspicious behavior?
- Sample cadence bug (auto-stretch used a wrong average step time) was fixed, but the running process predates the fix; restart will apply it.
- fp16 without bf16; no torch.compile; no speedrun-style optimizer experiments yet (Muon/QK-norm/U-Net skips deferred deliberately).
- Event localization is partial: transforms 100%, damage 93%, block_hit 89%, death 62%, stomp 46%, coin 16%; non-localizable events are not boosted.

## 7. Deliverable

A written review with:
1. Verdict on the x0 switch and sampler (with your own derivation/measurements where possible).
2. Defects, ordered by impact, with file/line and repro steps.
3. The single most likely reason the model is still below repeat-last at 5.7k steps, and what to test next.
4. Concrete, minimal-diff recommendations for the 100k main run and the playable demo.
5. Anything in the pipeline you would have verified differently.
