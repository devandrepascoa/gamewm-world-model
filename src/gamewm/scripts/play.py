"""Interactive / headless demo for the SuperTux world model (48x36 @ 20 fps).

Interactive (needs the laptop's graphical session):
    python -m gamewm.scripts.play --ckpt data/ckpt/l1_clean60k/last.pt

Headless smoke (scripted actions, writes mp4 + applied-mask log):
    python -m gamewm.scripts.play --headless --chunks 12 --action-script jumpburst \
        --out /tmp/play_smoke.mp4

Action scripts (headless): right, left, jump, noop, jumpburst (RIGHT then RIGHT|JUMP bursts).

Controls (hold mode; OpenCV waitKeyEx cannot report key-up, only keydown + OS key-repeat):
    left/right arrows : LEFT / RIGHT   (held while key repeats, + short hold window)
    up/down arrows    : UP / DOWN
    a                 : ACTION
    space             : JUMP           (momentary: one chunk per press, not auto-repeated)
    r                 : reset generation (re-seed context/mask/noise)
    q / esc           : quit

Notes:
- Sampler noise is seeded (`--seed`), so runs with the same seed and seed clip are
  bit-identical for the generated chunks; this is what the paired action-evidence clips use.
- `--random-context` is a smoke-only flag: by default the context comes from a real shard.
"""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

from gamewm.data.dataset import load_clip
from gamewm.diffusion.flow import sample_chunk
from gamewm.platform import describe, require_accelerator, sync
from gamewm.train.loop import build_model

LEFT, RIGHT, JUMP, ACTION, DOWN, UP = 1, 2, 4, 8, 16, 32
DEFAULT_CLIP = "data/supertux_l1_48/shards/train/runs_l1_back2_jumpleft_6750_1.npy"
WINDOW = "gamewm"

# waitKeyEx full codes (GTK/Qt) + masked waitKey codes; full codes avoid the 'Q'=81 collision
KEY_LEFT = {81, 65361}
KEY_RIGHT = {83, 65363}
KEY_UP = {82, 65362}
KEY_DOWN = {84, 65364}
KEY_JUMP = {32}
KEY_ACTION = {ord("a"), ord("A")}
KEY_RESET = {ord("r")}
KEY_QUIT = {27, ord("q"), ord("Q")}
INTERP = "lanczos"

# --- input latching (OpenCV waitKeyEx never reports key-up: only keydown + key-repeat) ---
# Movement keys stay held while repeat keydowns keep arriving, and for HOLD_S after the
# last keydown. A keydown additionally guarantees its bit lands in the very next chunk mask
# even when the chunk boundary comes later than HOLD_S (e.g. a slow inference), so taps are
# never dropped. JUMP is momentary: one chunk per press burst, never re-latched by OS
# key-repeat. Distinguishing a new press from repeat is the hard part: after the initial
# ~500-660 ms delay, OS repeats arrive ~30 ms apart, so a short quiet gap proves nothing.
# JUMP is therefore re-armed only after JUMP_REARM_S of no keydown for the jump key, chosen
# longer than the OS initial-repeat delay (X11/GNOME default is ~0.5-0.66 s).
HOLD_S = 0.30       # movement hold window after the last keydown (s)
JUMP_REARM_S = 1.0  # quiet gap before a jump keydown counts as a new press (s)
MOVE_BITS = (LEFT, RIGHT, UP, DOWN, ACTION)

KEY_TO_BIT = {code: bit for codes, bit in (
    (KEY_LEFT, LEFT), (KEY_RIGHT, RIGHT), (KEY_UP, UP),
    (KEY_DOWN, DOWN), (KEY_JUMP, JUMP), (KEY_ACTION, ACTION)) for code in codes}


def key_to_bit(key):
    """Map a waitKeyEx code to its action bit (None for non-action keys such as r/q/esc)."""
    return KEY_TO_BIT.get(key)


class InputState:
    """Latch keydown events into the action mask for the NEXT chunk (hold-to-act).

    OpenCV gives us no key-up event, so:
    - movement bits (LEFT/RIGHT/UP/DOWN/ACTION): a keydown guarantees the bit is applied to
      the next chunk (even if that boundary is more than HOLD_S away) and keeps it held
      while repeat keydowns keep arriving, plus HOLD_S after the last keydown.
    - JUMP: momentary. A keydown starts a press burst and latches JUMP for exactly one
      chunk; further keydowns of the same still-held key (OS auto-repeat) cannot re-latch
      it. Because the first OS repeat of a held key can arrive ~500-660 ms after the
      initial keydown, a jump keydown counts as a new press only after JUMP_REARM_S of
      quiet (no keydown for that key).
    """

    def __init__(self, hold_s=HOLD_S, jump_rearm_s=JUMP_REARM_S):
        self.hold_s = float(hold_s)
        self.jump_rearm_s = float(jump_rearm_s)
        self._held_until = {bit: float("-inf") for bit in MOVE_BITS}
        self._move_pending = 0
        self._jump_pending = False
        self._jump_last = float("-inf")

    def keydown(self, bit, now):
        """Register a keydown event for action `bit` at monotonic time `now`."""
        if bit == JUMP:
            if now - self._jump_last > self.jump_rearm_s:
                self._jump_pending = True  # new press burst -> exactly one momentary jump
            self._jump_last = now
        elif bit in self._held_until:
            self._held_until[bit] = now + self.hold_s
            # tap guarantee: apply the bit to the next chunk even if the boundary is late
            self._move_pending |= bit
        else:
            raise ValueError(f"unknown action bit {bit!r}")

    def next_mask(self, now):
        """Mask to apply to the next chunk, evaluated at chunk-boundary time `now`."""
        mask = self._move_pending  # pending taps: consumed exactly once, at this boundary
        self._move_pending = 0
        for bit, until in self._held_until.items():
            if until > now:
                mask |= bit
        if self._jump_pending:
            mask |= JUMP
            self._jump_pending = False
        return mask

    def reset(self, now=None):
        """Forget all latched state (used by the 'r' generation reset).

        `now` also gates JUMP re-arming: a jump key that is still physically held keeps
        emitting auto-repeats right after the reset, and with no key-up event those must
        not be mistaken for a new press. So the first accepted jump needs a quiet gap
        longer than JUMP_REARM_S measured from the reset.
        """
        now = time.monotonic() if now is None else float(now)
        for bit in MOVE_BITS:
            self._held_until[bit] = float("-inf")
        self._move_pending = 0
        self._jump_pending = False
        self._jump_last = now  # re-arm gate: next jump needs a quiet gap > jump_rearm_s


def to_uint8(x):
    """(C, T, H, W) in [-1, 1] -> (T, H, W, C) uint8 (RGB)."""
    x = ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return x.permute(1, 2, 3, 0).cpu().numpy()


def find_default_clip(cfg):
    roots = []
    shards = cfg.get("data", {}).get("shards")
    if shards:
        roots.append(Path(shards))
    roots.append(Path("data/supertux_l1_48/shards"))
    for root in roots:
        for sub in ("train", "test", ""):
            files = sorted((root / sub).glob("*.npy")) if sub else sorted(root.glob("*.npy"))
            if files:
                return str(files[0])
    return None


def load_model(ckpt, dev):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg).to(dev)
    model.load_state_dict(ck.get("ema") or ck["model"])
    model.eval()
    return model, cfg, ck.get("step")


def init_context(cfg, dev, clip_file=None, start=0, seed=0, random_context=False):
    C = int(cfg["data"]["context"])
    H, W = int(cfg["model"]["res"][0]), int(cfg["model"]["res"][1])
    if random_context:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        ctx = (torch.rand(1, 3, C, H, W, generator=g) * 2 - 1).to(dev)
        return ctx, "random-uniform context (smoke only)"
    if clip_file is None:
        clip_file = DEFAULT_CLIP if Path(DEFAULT_CLIP).exists() else find_default_clip(cfg)
    if not clip_file or not Path(clip_file).exists():
        raise SystemExit(f"no real seed clip found ({clip_file}); pass --clip-file or --random-context")
    clip = load_clip(clip_file)
    start = max(0, min(int(start), max(0, len(clip) - C)))
    frames = np.asarray(clip[start:start + C])
    if len(frames) < C:
        pad = np.repeat(frames[-1:], C - len(frames), axis=0)
        frames = np.concatenate([frames, pad], axis=0)
    ctx = torch.from_numpy(np.ascontiguousarray(frames))
    ctx = (ctx.permute(3, 0, 1, 2).float().unsqueeze(0) / 127.5 - 1.0).to(dev)
    return ctx, f"clip={clip_file} start={start}"


def action_for(script, i, n_chunks):
    if script == "right":
        return RIGHT
    if script == "left":
        return LEFT
    if script == "jump":
        return JUMP
    if script == "noop":
        return 0
    if script == "jumpburst":
        half = max(1, n_chunks // 2)
        if i < half:
            return RIGHT
        return RIGHT | JUMP if (i - half) % 3 == 0 else RIGHT
    raise SystemExit(f"unknown action script {script}")


def chunk_eps(seed, k, shape, dev):
    """Deterministic per-chunk sampler noise (CPU generator -> device) for reproducibility."""
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed) * 100003 + int(k))
    return torch.randn(*shape, generator=g, dtype=torch.float32).to(dev)


def overlay(frame, mask, latency_ms, capacity_hz, presented_fps, missed, mode):
    img = frame.copy()
    bits = "".join(n for n, b in (("L", LEFT), ("R", RIGHT), ("J", JUMP),
                                  ("A", ACTION), ("D", DOWN), ("U", UP)) if mask & b) or "-"
    keys_hint = "hold keys, R=reset" if mode == "interactive" else "scripted"
    lines = [f"mask={bits} ({mask:02d})  [{mode}, {keys_hint}]",
             f"infer {latency_ms:5.1f} ms ({capacity_hz:5.1f} chunks/s)"]
    if presented_fps is not None:
        lines.append(f"presented {presented_fps:4.1f} fps, missed {missed}")
    for i, text in enumerate(lines):
        y = 9 + i * 8
        cv2.putText(img, text, (2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.24, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, text, (2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.24, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def scaled(frame, scale):
    h, w = frame.shape[:2]
    interp = {"nearest": cv2.INTER_NEAREST, "linear": cv2.INTER_LINEAR,
              "cubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4}[INTERP]
    return cv2.resize(frame, (w * scale, h * scale), interpolation=interp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="data/ckpt/l1_clean60k/last.pt")
    ap.add_argument("--clip-file", default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0, help="sampler noise seed (and random-context seed)")
    ap.add_argument("--random-context", action="store_true", help="smoke-only random initial context")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--chunks", type=int, default=0)
    ap.add_argument("--out", default="/tmp/play_smoke.mp4")
    ap.add_argument("--masks-out", default=None, help="applied-mask JSON (default <out>.masks.json)")
    ap.add_argument("--action-script", default="jumpburst",
                    choices=["right", "left", "jump", "noop", "jumpburst"])
    ap.add_argument("--scale", type=int, default=10)
    ap.add_argument("--steps", type=int, default=4,
                    help="sampler steps per chunk (>=1; higher = sharper/slower)")
    ap.add_argument("--interp", default="lanczos",
                    choices=["nearest", "linear", "cubic", "lanczos"],
                    help="upscale interpolation")
    ap.add_argument("--paced", action="store_true",
                    help="headless: also simulate 50 ms frame deadlines and report pacing")
    args = ap.parse_args()
    if args.steps < 1:
        ap.error("--steps must be >= 1")

    global INTERP
    INTERP = args.interp
    dev = require_accelerator("play")
    print(f"device: {describe(dev)}")
    model, cfg, step = load_model(args.ckpt, dev)
    C, T = int(cfg["data"]["context"]), int(cfg["data"]["target"])
    H, W = int(cfg["model"]["res"][0]), int(cfg["model"]["res"][1])
    print(f"ckpt {args.ckpt} step={step} | C={C} T={T} res={H}x{W}")
    ctx, ctx_src = init_context(cfg, dev, args.clip_file, args.start, args.seed, args.random_context)
    print(f"context: {ctx_src} | sampler seed={args.seed}")

    mask_json = Path(args.masks_out) if args.masks_out else Path(str(args.out) + ".masks.json")

    # one discarded priming inference: no context advance, separate noise, not counted
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
        sample_chunk(model, ctx, steps=args.steps, actions=torch.zeros((1, T), dtype=torch.long, device=dev),
                     eps=chunk_eps(args.seed + 99991, 0, (1, 3, T, H, W), dev))
    sync(dev)
    print("primed one inference (discarded)")

    writer = None
    if args.headless:
        if args.chunks <= 0:
            raise SystemExit("--headless requires --chunks N")
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 20,
                                 (W * args.scale, H * args.scale))
        if not writer.isOpened():
            raise SystemExit(f"cannot open video writer for {out}")
    else:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, W * args.scale, H * args.scale)

    masks_log = []
    lat = deque(maxlen=50)
    inp = InputState()  # interactive: latches keydowns into the NEXT chunk's mask
    restart = False
    n_chunks = args.chunks if args.headless else 10 ** 9
    missed = 0
    presented = 0
    t_present0 = None
    i = 0
    t_start = time.monotonic()
    try:
        while i < n_chunks:
            if restart:
                ctx, ctx_src = init_context(cfg, dev, args.clip_file, args.start, args.seed,
                                            args.random_context)
                inp.reset(time.monotonic())
                restart = False
                i = 0
                lat.clear()
                missed = 0
                presented = 0
                t_present0 = None
                t_start = time.monotonic()
                masks_log.append({"reset": True, "context": ctx_src})
                print(f"reset generation: {ctx_src} seed={args.seed}")
            if args.headless:
                chunk_mask = action_for(args.action_script, i, args.chunks)
            else:
                # latch everything pressed during the last chunk into this chunk's mask
                chunk_mask = inp.next_mask(time.monotonic())
            actions = torch.full((1, T), chunk_mask, dtype=torch.long, device=dev)
            t0 = time.time()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                                 enabled=dev.type == "cuda"):
                pred = sample_chunk(model, ctx, steps=args.steps, actions=actions,
                                    eps=chunk_eps(args.seed, i, (1, 3, T, H, W), dev))
            sync(dev)
            latency = (time.time() - t0) * 1000.0
            lat.append(latency)
            capacity = 1000.0 / (sum(lat) / len(lat))
            masks_log.append({"chunk": i, "mask": int(chunk_mask)})
            frames = to_uint8(pred[0])
            ctx = torch.cat([ctx[:, :, T:], pred.detach()], dim=2)

            mode = "headless" if args.headless else "interactive"
            if writer is not None:
                if args.paced:
                    if t_present0 is None:
                        t_present0 = time.monotonic()
                    base = t_present0 + i * 0.2
                    for j, fr in enumerate(frames):
                        deadline = base + j * 0.05
                        now = time.monotonic()
                        if now > deadline + 0.005:
                            missed += 1
                        elif now < deadline:
                            time.sleep(deadline - now)
                        presented += 1
                        img = overlay(scaled(fr, args.scale), chunk_mask, latency, capacity,
                                      presented / max(1e-6, time.monotonic() - t_present0), missed, mode)
                        writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                else:
                    for fr in frames:
                        img = overlay(scaled(fr, args.scale), chunk_mask, latency, capacity, None, 0, mode)
                        writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            else:
                # interactive: present 4 frames on 50 ms monotonic deadlines, poll input between
                t0p = time.monotonic()
                for j, fr in enumerate(frames):
                    deadline = t0p + j * 0.05
                    now = time.monotonic()
                    if now > deadline + 0.005:
                        missed += 1
                    elif now < deadline:
                        time.sleep(deadline - now)
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        raise SystemExit(0)
                    presented += 1
                    fps = presented / max(1e-6, time.monotonic() - t_start)
                    cv2.imshow(WINDOW, cv2.cvtColor(
                        overlay(scaled(fr, args.scale), chunk_mask, latency, capacity, fps, missed, mode),
                        cv2.COLOR_RGB2BGR))
                    key = cv2.waitKeyEx(1)
                    if key != -1:
                        if key in KEY_QUIT:
                            raise SystemExit(0)
                        if key in KEY_RESET:
                            restart = True
                            break
                        bit = key_to_bit(key)
                        if bit is not None:
                            # no key-up events: latch on keydown into the next chunk;
                            # key-repeat extends movement holds and never toggles off
                            inp.keydown(bit, time.monotonic())
            if args.headless:
                print(f"chunk {i + 1:3d} mask={chunk_mask:02d} latency {latency:6.1f} ms")
            i += 1
    finally:
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()
        mask_json.parent.mkdir(parents=True, exist_ok=True)
        mask_json.write_text(json.dumps({"ckpt": args.ckpt, "clip": ctx_src, "seed": args.seed,
                                         "action_script": args.action_script,
                                         "chunks": masks_log}, indent=1))
    total = time.monotonic() - t_start
    mean_lat = sum(lat) / len(lat) if lat else 0.0
    print(f"chunks={i} mean_chunk_latency={mean_lat:.1f} ms "
          f"inference_capacity={1000.0 / mean_lat if mean_lat else 0:.2f} chunks/s "
          f"wall_time={total:.2f}s")
    if presented:
        print(f"presented_frames={presented} presented_fps={presented / max(1e-6, total):.2f} "
              f"missed_deadlines={missed}")
    print(f"masks_log={mask_json}")
    if writer is not None:
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
