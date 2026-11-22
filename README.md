# gamewm — action-conditioned SuperTux pixel world model (RTX 3060)

Pixel-space, action-conditioned world model for **SuperTux level 1 (`welcome_antarctica`)**:
48×36 RGB at 20 fps, 6-bit action masks (LEFT=1, RIGHT=2, JUMP=4, ACTION=8, DOWN=16, UP=32).
The model predicts the next 0.8 s chunk (16 frames) from context + actions and slides the window
to roll out through 3–5 s (and beyond, with degradation allowed after 5 s).

## Architecture (current)

- **x0-flow DiT**, pixel space, patch `(1,6,6)`→tokens; dim 256, depth 8, heads 4.
- Chunk `C=16` context / `T=4` target; in_ch 9 (last frame + 6-bit action mask + placeholder).
- Action conditioning via an MLP on the timestep embedding (AdaLN-zero blocks).
- One-step sampler for rollouts (`sample_chunk(..., steps=1)`); 8-step sampler for training metrics.
- Optional zero-init 3×3 residual post-conv after unpatchify (seam experiment).

## Training recipe (this run's lineage)

- 116-frame windows so the target ends **5 s** after the seed; generated-context curriculum up to
  depth 24 (`window_extra: 96`, `max_prev_chunks: 24`, `p_max 0.25`, weight 0.5, ramp 2000).
- Mirror augmentation 0.5, edge loss 0.10, action dropout 0.10, t1_frac 0.25, batch 8,
  EMA 0.999, GPU-only (CUDA; CPU raises unless `GAMEWM_ALLOW_CPU=1` for tests).
- New runs must start from this run's checkpoints only (pinned 30k EMA / 60k `final.pt`); old
  chained warm starts are forbidden.

## Data

SuperTux runs captured with `supertux_bot` (engine in `vendor/supertux`), sharded to
`data/supertux_l1_48` with per-split holdout masks. Build banks for action probes with
`gamewm.scripts.engine_bank` and audit them with `gamewm.scripts.bank_audit`.

## Quickstart

```bash
uv venv --system-site-packages .venv
source .venv/bin/activate
uv pip install -e . --no-deps
python -m gamewm.train --config configs/l1_clean60k.yaml
```

Evaluate a checkpoint (fixed-clip 1-step protocol + stability bands):

```bash
python -m gamewm.scripts.quality_eval --ckpt data/ckpt/l1_clean60k/final.pt --chunks 25 --limit 12 \
  --render-clips-file reports/clips_short_12.json --out reports/quality_60k.json
python -m gamewm.scripts.rollout_eval --ckpt data/ckpt/l1_clean60k/final.pt --split val --chunks 25 \
  --clips-file reports/clips_val_25.json --out reports/rollout_60k_val25.json
```

## Status

See `docs/STATUS.md` (metrics ledger) and `docs/ADVERSARIAL_REVIEW.md` (withdrawn claims and
open correctness fixes). No action pass/fail claim is valid without a certified engine bank with
same-observable player tracking and real positive controls.

## License

SuperTux is GPL; the game assets are not ours to redistribute beyond local research use.
