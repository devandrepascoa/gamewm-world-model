# Playable realtime demo + action-evidence clips

`src/gamewm/scripts/play.py` — interactive/headless demo for the SuperTux world model
(48×36 RGB @ 20 fps, masks LEFT=1 RIGHT=2 JUMP=4 ACTION=8 DOWN=16 UP=32).

The model has C=16 context frames and predicts T=4 frames per call with the **one-step**
x0-flow sampler. Every 4 sim frames the demo calls
`sample_chunk(model, ctx, steps=1, actions=mask, eps=...)`, appends the 4 predicted frames and
slides the context. One chunk = 200 ms budget = 4 frames at 50 ms deadlines.

## Controls (toggle mode)

| key | action |
|---|---|
| ← / → | LEFT / RIGHT |
| space | JUMP |
| ↑ / ↓ | UP / DOWN |
| a | ACTION |
| r | restart generation (same seed clip/start/noise sequence) |
| q / esc | quit |

OpenCV `waitKeyEx` exposes key **presses only** (no reliable key-up), so each press **toggles**
the corresponding bit: tap once for LEFT, tap again to release. Arrow keys use the full
`waitKeyEx` codes to avoid the classic `'Q'=81` collision with the masked arrow codes.
Window close is detected each presented frame and exits cleanly. Press `r` to reset the
context/mask/noise sequence (same as relaunching with the same `--clip-file/--start/--seed`).

## Interactive (laptop graphical session only)

```bash
cd ~/Documents/deepseek-harness/default-workspace/gamewm
source .venv/bin/activate
python -m gamewm.scripts.play --ckpt data/ckpt/l1_clean60k/last.pt \
  --clip-file data/supertux_l1_48/shards/train/runs_l1_back2_jumpleft_6750_1.npy --start 120
```

- No `--clip-file`: seeds from the default known-good shard (real clip), not random noise.
- `--random-context` is a **smoke-only** flag for when no dataset is present.
- Overlay: action mask (bits + numeric, marked `toggle keys`), per-chunk inference latency and
  inference capacity (chunks/s), presented FPS and missed 50 ms deadlines.
- One priming inference is run (and discarded) before the loop so first-chunk allocator warmup
  does not pollute timing; it does not advance the context nor consume seeded sampler noise.

## Headless (ssh-friendly; no display)

```bash
python -m gamewm.scripts.play --headless --chunks 12 --action-script jumpburst \
  --ckpt data/ckpt/l1_clean60k/last.pt --out /tmp/play_smoke.mp4
```

- Scripted actions: `right`, `left`, `jump`, `noop`, `jumpburst` (first half RIGHT, then
  RIGHT|JUMP every third chunk).
- Sampler noise is **seeded** (`--seed`): same seed + seed clip + chunks ⇒ identical predicted
  chunks, which is what makes the paired evidence below valid.
- Writes the mp4 (×10 nearest) plus `<out>.masks.json` with the applied mask per chunk.
- Add `--paced` to also simulate the 50 ms frame deadlines and report presented FPS / missed
  deadlines; without it the run is an unpaced throughput measurement.

## Paired action-evidence clips (acceptance artifact)

```bash
python -m gamewm.scripts.play_evidence --ckpt data/ckpt/l1_clean60k/last.pt \
  --start 120 --seed 0 --chunks 14
```

Produces in `reports/demo/`:

| file | contents |
|---|---|
| `left.mp4`, `right.mp4`, `jump.mp4`, `noop.mp4` | individual scripted rollouts (same ckpt/clip/seed/noise) |
| `left_vs_right.mp4` | two-panel: LEFT vs RIGHT |
| `jump_vs_noop.mp4` | two-panel: JUMP vs NOOP |
| `*.masks.json` | applied action mask per chunk |
| `*_sheet.png` | contact sheet (4 chunk snapshots) |
| `action_evidence.json` | masks + phase-correlation displacement stats (dx/dy/corr per clip) |

The JSON `shift_dx_dy_corr` is the quantitative check: expected LEFT vs RIGHT background
displacement should have opposite signs; JUMP should differ from NOOP around the sprite.

## Caveats

- One-step 48×36 inference is ~15–25 ms/chunk on the 3060 (realtime-feasible); the current
  limitation is prediction quality/action fidelity, not latency.
- No client/server split, no checkpoint hot-reload, no state serialization; `cv2` needs a
  desktop session for the interactive window.
- Action masks apply to the 4 generated frames; the model was trained with "mask at frame f
  drives f→f+1".

Sampling: `--steps N` (default 4; 1 is blurriest) and `--interp nearest|linear|cubic|lanczos` (default lanczos) control sharpness vs latency.
