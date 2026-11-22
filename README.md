# gamewm — an action-free Minecraft world model on one 6GB RTX 3060

Pixel-space autoregressive video model: given 8 frames, generate the next 4, and slide
the window to roll out indefinitely. No actions, no gimbal, no real-time.

## Why 32×32 (and why no upscaler yet)

DIAMOND's CS:GO world model ran its **dynamics model at 30×56 px** and used a separate
**×5 upsampler to 150×280** — 51M of its 381M params were the upsampler. The detail you
remember from that demo came from the upsampler, not from a high-resolution dynamics model.

Minecraft frames are square, so the equivalent is **32×32**, tokenized with 4×4 patches
(3 temporal × 8 × 8 = **192 tokens** over a 12-frame window). Stage 1 trains only the
dynamics model; a small 32→64 upsampler is stage 2 (M4). We keep 64² shards on disk from
the start so the upsampler needs no re-download.

## Data

[MineRL Navigate](https://zenodo.org/records/12659939) (MIT): 193 recordings, `recording.mp4`
at 64×64, 20 fps, ~98 s each. The zip ships no split, so the test set is a deterministic
20% tail of the sorted recording list.

## Quickstart

```bash
uv venv --system-site-packages .venv
source .venv/bin/activate
uv pip install -e . --no-deps

python -m gamewm.data.download
python -m gamewm.data.preprocess --raw data/raw/extracted --out data --sizes 32 64
python -m gamewm.train --config configs/base32.yaml --resume
python -m gamewm.scripts.sample --ckpt data/ckpt/base32/ema.pt --chunks 30
python -m gamewm.scripts.evaluate --ckpt data/ckpt/base32/ema.pt --limit 10
```

Smoke test without the real dataset:

```bash
python -m gamewm.scripts.make_synthetic --out data/synth
python -m gamewm.train --config configs/synth.yaml
```

## Layout

```
configs/            base32.yaml, synth.yaml
src/gamewm/
  data/             download.py, preprocess.py, dataset.py
  models/dit.py     pixel 3D DiT (AdaLN-zero, learned 3D pos, patch embed)
  diffusion/flow.py rectified-flow loss, Euler sampler, rollouts
  train/loop.py     loop, EMA, checkpoints, `python -m gamewm.train`
  eval/metrics.py   PSNR / SSIM / optional LPIPS
  scripts/          sample.py, evaluate.py, make_synthetic.py
data/               raw/, shards32/, shards64/, ckpt/
samples/            rollout mp4s
reports/            metrics.md, notes
```

## Design notes

- Rectified flow: `x_t = (1-t)·x0 + t·ε`, model regresses `ε - x0`; 15 Euler steps.
- Fixed 12-frame window → learned 3D position embedding instead of RoPE (same grid every
  step, so length generalization is not needed).
- Context-noise augmentation is planned for M2 (anti-drift); checkpoints every 2k steps,
  atomically; `--resume` restores model, EMA, optimizer and scaler.
- Metrics: PSNR/SSIM per horizon 1/2/4/8, against a repeat-last-frame baseline; LPIPS is
  used when `torchvision` is installed, otherwise reported as n/a.

## Known limitations

- Action-free: there is no way to control the model, by design for this stage.
- 32×32 is deliberately low; expect blocky output until the stage-2 upscaler.
- Research use only: MineRL is MIT but the underlying game footage is not ours to
  redistribute, and no trained weights will be released.
