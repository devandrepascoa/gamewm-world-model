"""Playable / headless demo for the native 96x64 / 16 Hz five-slot EDM world model.

Pygame interactive demo (laptop graphical session)::

    cd /tmp/gw-edm96
    export GAMEWM_ROOT=/home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
    export PYTHONPATH=/tmp/gw-edm96/src
    $GAMEWM_ROOT/.venv/bin/python -m gamewm.scripts.edm_play \
        --ckpt runs/edm96_16hz/last.pt --steps 3 --scale 6

Headless smoke / artifact (ssh-friendly, no display)::

    ... -m gamewm.scripts.edm_play --headless --seconds 3 --out /tmp/edm96_play.mp4 \
        --measure --scale 4

Contract (plan v8 §5/§7/§8.4):

* one input snapshot per 62.5 ms slot; keydown/keyup latches for LEFT/RIGHT/UP/DOWN/ACTION/JUMP
  are mapped to the 12-ID space as ``h*4 + jump*2 + action`` (both directions -> h=0);
* the 4-frame history + 5-slot action buffer includes the predecessor action ``a[s-1]``;
  the player seeds it from a real dataset window (or ``--clip-file/--start``);
* the next frame is sampled with the vendored upstream ``DiffusionSampler`` (3 steps default,
  2 via ``--steps``) using a fixed per-tick noise seed, uint8-quantised and fed back;
* overlay: action ID + held bits, tick, FPS, snapshot-to-present p50/p95 (last 120 slots),
  event-to-present, deadline-miss %, checkpoint name/step, GT-seed marker;
* ``r`` reset to the seed context/noise, ``q``/Esc quit, focus loss clears held latches;
* ``--headless --out <mp4> --seconds N`` runs the same loop without a window.

Controls: ←/→ LEFT/RIGHT, ↑/↓ UP/DOWN (aliased/unused bits), space JUMP, ``a`` ACTION,
``r`` reset, ``q``/Esc quit.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from collections import OrderedDict, deque
from pathlib import Path

import numpy as np
import torch

# Import the adapter first: it fixes sys.path for the vendored DIAMOND modules.
from gamewm.models import edm96  # noqa: E402
from gamewm.data.native96 import Native96  # noqa: E402

FPS = 16
DT = 1.0 / FPS
HEIGHT, WIDTH = 64, 96
CONTEXT = 4
SLOTS = 5

MASK_LEFT, MASK_RIGHT, MASK_JUMP, MASK_ACTION, MASK_DOWN, MASK_UP = 1, 2, 4, 8, 16, 32
HELD_NAMES = ("left", "right", "up", "down", "jump", "action")
_LATE_TOL = 0.0015          # 1.5 ms scheduling slack before a slot counts as missed
WARMUP_TICKS = 5
WARMUP_INFER = 3      # discarded inferences: CUDA context/allocator warm-up
STATS_WINDOW = 120


# --------------------------------------------------------------------------- action mapping
def held_to_action_id(held):
    """Map a held-key set to the 12-ID action space: ``h*4 + jump*2 + action``.

    ``h = 1`` if only LEFT, ``2`` if only RIGHT, ``0`` otherwise (both directions -> none).
    UP/DOWN are documented aliases and do not change the ID (plan v8 §11.1).
    """
    h = 1 if ("left" in held and "right" not in held) else (
        2 if ("right" in held and "left" not in held) else 0)
    jump = 1 if "jump" in held else 0
    action = 1 if "action" in held else 0
    return h * 4 + jump * 2 + action


def held_to_mask(held):
    mask = 0
    for name, bit in (("left", MASK_LEFT), ("right", MASK_RIGHT), ("jump", MASK_JUMP),
                      ("action", MASK_ACTION), ("down", MASK_DOWN), ("up", MASK_UP)):
        if name in held:
            mask |= bit
    return mask


def action_id_to_mask(action_id):
    """Inverse 12-ID -> engine mask bits (LEFT/RIGHT/JUMP/ACTION) for the overlay."""
    action_id = int(action_id)
    h = action_id // 4
    left = MASK_LEFT if h == 1 else 0
    right = MASK_RIGHT if h == 2 else 0
    jump = MASK_JUMP if action_id & 2 else 0
    action = MASK_ACTION if action_id & 1 else 0
    return left | right | jump | action


def mask_names(mask):
    return "".join(n for n, b in (("L", MASK_LEFT), ("R", MASK_RIGHT), ("J", MASK_JUMP),
                                  ("A", MASK_ACTION), ("D", MASK_DOWN), ("U", MASK_UP))
                   if mask & b) or "-"


class HeldState:
    """Held bits driven by keydown/keyup latches (cleared on focus loss / reset)."""

    def __init__(self):
        self._held = set()

    def press(self, name):
        if name not in HELD_NAMES:
            raise ValueError("unknown held key %r" % (name,))
        self._held.add(name)

    def release(self, name):
        self._held.discard(name)

    def clear(self):
        self._held.clear()

    def snapshot(self):
        return frozenset(self._held)

    def action_id(self):
        return held_to_action_id(self._held)

    def mask(self):
        return held_to_mask(self._held)


class ActionBuffer:
    """5-slot action buffer ``a[s-1 .. s+3]`` including the predecessor slot."""

    def __init__(self, seed_act):
        act = np.asarray(seed_act, dtype=np.int64).reshape(-1)
        if act.shape[0] != SLOTS:
            raise ValueError("expected %d seed action slots, got %d" % (SLOTS, act.shape[0]))
        self.act = act.copy()

    def set_outgoing(self, action_id):
        self.act[SLOTS - 1] = int(action_id)

    def slide(self):
        self.act = np.concatenate([self.act[1:], self.act[SLOTS - 1:]])

    def tensor(self, device):
        return torch.from_numpy(self.act.copy()).to(device).long().unsqueeze(0)


class LatencyStats:
    """Rolling snapshot-to-present / event-to-present / miss statistics."""

    def __init__(self, window=STATS_WINDOW):
        self.snapshot_ms = deque(maxlen=window)
        self.event_ms = deque(maxlen=window)
        self.present_ts = deque(maxlen=window)
        self.misses = 0
        self.skipped = 0
        self.presented = 0

    def add(self, snapshot_ms, event_ms, present_ts, miss=False):
        self.snapshot_ms.append(float(snapshot_ms))
        if event_ms is not None:
            self.event_ms.append(float(event_ms))
        self.present_ts.append(float(present_ts))
        self.presented += 1
        if miss:
            self.misses += 1

    @staticmethod
    def _pct(values, q):
        if not values:
            return None
        return float(np.percentile(np.asarray(values, dtype=np.float64), q))

    def snapshot_p(self, q):
        return self._pct(self.snapshot_ms, q)

    def event_p(self, q):
        return self._pct(self.event_ms, q)

    def fps(self):
        if len(self.present_ts) < 2:
            return 0.0
        span = self.present_ts[-1] - self.present_ts[0]
        return (len(self.present_ts) - 1) / span if span > 1e-9 else 0.0

    def skip(self, count):
        self.skipped += count
        self.misses += count

    def miss_pct(self):
        total = self.presented + self.skipped
        return 100.0 * self.misses / total if total else 0.0

    def summary(self):
        return {
            "snapshot_p50_ms": self.snapshot_p(50), "snapshot_p95_ms": self.snapshot_p(95),
            "snapshot_p99_ms": self.snapshot_p(99),
            "event_p50_ms": self.event_p(50), "event_p95_ms": self.event_p(95),
            "event_p99_ms": self.event_p(99),
            "presented": int(self.presented), "misses": int(self.misses), "skipped": self.skipped,
            "miss_pct": self.miss_pct(), "fps": self.fps(),
        }


# --------------------------------------------------------------------------- seeding
def float_frames_to_uint8(frames):
    """(...,3,H,W) float in [-1,1] -> (...,H,W,3) uint8, exact round-trip for dataset frames."""
    x = np.asarray(frames, dtype=np.float32)
    ndim = x.ndim
    x = ((x + 1.0) * 127.5)
    x = np.rint(x).clip(0, 255).astype(np.uint8)
    axes = tuple(range(ndim - 3)) + (ndim - 2, ndim - 1, ndim - 3)
    return np.ascontiguousarray(x.transpose(axes))


def seed_from_dataset(root=None, split="train", seed=0):
    """Seed the player from a real, eligible dataset window; returns (frames, act, meta)."""
    ds = Native96(split, "train", root=root)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    w = ds.sample(1, rng, seq_targets=1, val=False)
    frames = float_frames_to_uint8(w.obs)[0]
    act = np.asarray(w.act[0], dtype=np.int64)
    meta = {"source": "dataset", "split": split, "run": ds.names[int(w.run_ids[0])],
            "start": int(w.starts[0]), "warning": None, "gt_frames": 4}
    return frames, act, meta


def seed_from_clip(clip_file, start=0, actions_file=None):
    """Seed from ``--clip-file`` (+actions). Missing predecessor -> neutral slot + warning."""
    clip_path = Path(clip_file)
    if not clip_path.is_file():
        raise SystemExit("seed clip not found: %s" % clip_path)
    frames = np.load(clip_path, mmap_mode="r")
    if frames.ndim != 4 or frames.shape[1:] != (HEIGHT, WIDTH, 3):
        raise SystemExit("seed clip has shape %s, expected (T,64,96,3)" % (frames.shape,))
    if actions_file is None:
        actions_file = str(clip_path).replace("/shards/", "/actions/")
        if actions_file == str(clip_path):
            actions_file = str(clip_path.with_name(clip_path.name))
    apath = Path(actions_file)
    if not apath.is_file():
        raise SystemExit("seed action file not found: %s (pass --actions-file)" % apath)
    actions = np.load(apath)
    n = len(actions)
    start = int(start)
    if start + CONTEXT > n:
        start = max(0, n - CONTEXT)
    warning = None
    frames_u8 = np.asarray(frames[start:start + CONTEXT])
    if start < 1:
        warning = "predecessor action a[s-1] missing at start=0 -> neutral slot 0"
        pred = np.zeros(1, dtype=np.int64)
        slots = np.concatenate([pred, actions[0:CONTEXT].astype(np.int64)])
    else:
        slots = actions[start - 1:start + CONTEXT].astype(np.int64)
    meta = {"source": str(clip_path), "split": None, "run": clip_path.stem,
            "start": int(start), "warning": warning, "gt_frames": CONTEXT}
    return frames_u8, slots, meta


def random_seed_context(seed=0):
    g = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    frames = g.integers(0, 256, size=(CONTEXT, HEIGHT, WIDTH, 3), dtype=np.uint8)
    return frames, np.zeros(SLOTS, dtype=np.int64), {
        "source": "random-context (smoke only)", "run": "-", "start": 0,
        "warning": None, "gt_frames": CONTEXT}


# --------------------------------------------------------------------------- model loading
REQUIRED_MODEL_KEYS = ("img_channels", "num_steps_conditioning", "cond_channels", "depths",
                       "channels", "attn_depths", "num_actions", "sigma_data",
                       "sigma_offset_noise")
EXPECTED_MODEL = dict(edm96.DEFAULT_MODEL, **edm96.DEFAULT_DENOISER)


def _yaml_model_section(path):
    import yaml
    try:
        doc = yaml.safe_load(Path(path).read_text()) or {}
    except Exception as exc:
        raise SystemExit("cannot read --config %s: %s" % (path, exc))
    if not isinstance(doc, dict):
        raise SystemExit("--config %s must be a YAML mapping" % path)
    model = doc.get("model")
    if model is None and "img_channels" in doc:      # flat config
        model = {k: doc[k] for k in REQUIRED_MODEL_KEYS if k in doc}
    return model


def load_checkpoint_model(ckpt_path, config_path=None, device=None):
    """Load ``--ckpt`` (EMA preferred) with the trainer's model config; fail clearly on mismatch."""
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise SystemExit("checkpoint not found: %s" % ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise SystemExit("checkpoint %s is not a dict" % ckpt_path)
    doc = ckpt.get("config") or {}
    ckpt_model = None
    if isinstance(doc, dict):
        ckpt_model = doc.get("model")
        if ckpt_model is None and "img_channels" in doc:
            ckpt_model = {k: doc[k] for k in REQUIRED_MODEL_KEYS if k in doc}
    model_cfg = dict(EXPECTED_MODEL)
    if isinstance(ckpt_model, dict):
        unknown = [k for k in ckpt_model if k not in EXPECTED_MODEL]
        if unknown:
            raise SystemExit("checkpoint %s carries unknown model keys %s (config mismatch)"
                             % (ckpt_path, unknown))
        model_cfg.update(ckpt_model)
    if config_path is not None:
        user_model = _yaml_model_section(config_path)
        if user_model is None:
            raise SystemExit("--config %s has no model section" % config_path)
        if isinstance(ckpt_model, dict):
            for k, v in user_model.items():
                if k in ckpt_model and ckpt_model[k] != v:
                    raise SystemExit("checkpoint/config mismatch: %s.%s ckpt=%r config=%r"
                                     % ("model", k, ckpt_model[k], v))
                if k not in ckpt_model:
                    raise SystemExit("checkpoint/config mismatch: %s not in checkpoint model"
                                     % k)
        model_cfg.update({k: v for k, v in user_model.items() if k in model_cfg})
    for key, expected in (("img_channels", 3), ("num_steps_conditioning", CONTEXT),
                          ("num_actions", 12), ("cond_channels", 192)):
        if model_cfg[key] != expected:
            raise SystemExit("checkpoint/model mismatch: %s=%r, five-slot 96x64 model needs %r"
                             % (key, model_cfg[key], expected))
    if len(model_cfg["channels"]) != len(model_cfg["depths"]):
        raise SystemExit("checkpoint/model mismatch: channels/depths lengths differ")
    dev = torch.device(device) if device is not None else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    denoiser = edm96.build_denoiser(edm96.make_denoiser_config(model_cfg), dev)
    weights = ckpt.get("ema") if ckpt.get("ema") is not None else ckpt.get("model")
    if weights is None:
        weights = {k: v for k, v in ckpt.items() if torch.is_tensor(v)}
    if not weights:
        raise SystemExit("checkpoint %s has neither 'ema' nor 'model' weights" % ckpt_path)
    try:
        denoiser.load_state_dict(weights, strict=True)
    except RuntimeError as exc:
        raise SystemExit("checkpoint/model mismatch loading %s:\n%s" % (ckpt_path, exc))
    denoiser.eval()
    meta = {"path": str(ckpt_path), "name": ckpt_path.stem,
            "step": int(ckpt.get("step", 0) or 0), "config": doc,
            "model_config": model_cfg, "amp": ckpt.get("amp")}
    return denoiser, meta


# --------------------------------------------------------------------------- sampling
def _hist_tensor(frames_u8, device):
    x = torch.from_numpy(np.ascontiguousarray(frames_u8))
    if x.dtype != torch.float32:
        x = x.float()
    x = x.permute(0, 3, 1, 2).div(127.5).sub(1.0).unsqueeze(0).to(device)
    return x.clamp(-1, 1)


@torch.no_grad()
def sample_frame(model, sampler, hist_u8, act5, seed_int, device):
    """Sample one next frame. Returns ``(uint8 (H,W,3), sample_ms)``."""
    hist = _hist_tensor(hist_u8, device)                       # (1,4,3,H,W)
    act = torch.from_numpy(np.asarray(act5, dtype=np.int64)).to(device).long().unsqueeze(0)
    t0 = time.perf_counter()
    pred = edm96.sample_next_frame(model, sampler, hist, act, noise_seed=seed_int)
    frame = edm96.to_uint8(pred[0]).permute(1, 2, 0).cpu().numpy()
    ms = (time.perf_counter() - t0) * 1000.0
    return np.ascontiguousarray(frame), ms


def warmup(model, sampler, hist_u8, act5, device, n=WARMUP_INFER, *, sample=sample_frame):
    """Discarded priming inferences so cold-start latency never pollutes the deadline stats."""
    for i in range(int(n)):
        sample(model, sampler, hist_u8, act5, frame_seed(0, -1 - i), device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def frame_seed(seed, tick):
    """Fixed per-tick sampler noise (same initial x for --steps 2 vs 3)."""
    return (int(seed) * 100003 + int(tick) * 7919 + 17) & 0x7FFFFFFF


# --------------------------------------------------------------------------- overlay / video
def overlay_lines(action_id, mask, tick, stats, ckpt_name, ckpt_step, steps, fps_now,
                  miss_pct, warning=None, gt_seed=False, snapshot_ms=None):
    lines = [
        "act %2d bits=%s (%d)  %s" % (action_id, mask_names(mask), mask,
                                      "GT seed" if gt_seed else "model history"),
        "tick %5d  FPS %5.1f  ckpt %s @ %d  steps=%d"
        % (tick, fps_now, ckpt_name, ckpt_step, steps),
        "snap->present p50 %s p95 %s ms  event->present %s ms"
        % (_fmt(stats.snapshot_p(50)), _fmt(stats.snapshot_p(95)),
           _fmt(stats.event_p(95))),
        "miss %.1f%% (%d/%d)  infer %.1f ms%s"
        % (miss_pct, stats.misses, stats.presented + stats.skipped,
           snapshot_ms if snapshot_ms is not None else 0.0,
           ("  WARN " + warning) if warning else ""),
    ]
    return lines


def _fmt(x):
    return "  -  " if x is None else "%5.1f" % x


def scale_rgb(frame, scale):
    """Nearest-neighbour up-scale with cv2 (headless)."""
    import cv2
    return cv2.resize(frame, (WIDTH * scale, HEIGHT * scale), interpolation=cv2.INTER_NEAREST)


def render_headless_image(frame, scale, lines):
    import cv2
    img = scale_rgb(frame, scale)
    bar = 15 * len(lines) + 4
    canvas = np.zeros((img.shape[0] + bar, img.shape[1], 3), dtype=np.uint8)
    # keep RGB: the ffmpeg pipe is rgb24; the cv2 fallback converts to BGR in write()
    canvas[:img.shape[0]] = img
    for i, text in enumerate(lines):
        y = img.shape[0] + 12 + i * 15
        cv2.putText(canvas, text, (2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                    (0, 255, 0), 1, cv2.LINE_AA)
    return canvas


class Mp4Writer:
    """H.264 mp4 via an ffmpeg rawvideo pipe, with a cv2 mp4v fallback."""

    def __init__(self, path, fps, size):
        self.path = str(path)
        self.frames = 0
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._proc = None
        try:
            self._proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                 "-pix_fmt", "rgb24", "-s", "%dx%d" % (size[0], size[1]), "-r", str(fps),
                 "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", self.path],
                stdin=subprocess.PIPE)
        except (OSError, FileNotFoundError):
            self._proc = None
        self._cv2 = None
        self._size = size
        if self._proc is None:
            import cv2
            self._cv2 = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"),
                                        float(fps), (size[0], size[1]))
            if not self._cv2.isOpened():
                raise SystemExit("cannot open video writer for %s" % self.path)

    def write(self, rgb):
        self.frames += 1
        if self._proc is not None:
            self._proc.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
        else:
            import cv2
            self._cv2.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def close(self):
        if self._proc is not None:
            try:
                self._proc.stdin.close()
            except Exception:
                pass
            self._proc.wait()
        if self._cv2 is not None:
            self._cv2.release()


def scripted_action(tick):
    """Deterministic headless action script: walk right, jump, walk left, jump, action, idle."""
    segments = [(2, 8), (10, 4), (4, 8), (2, 4), (9, 6), (0, 6)]   # (12-ID, ticks)
    total = sum(n for _, n in segments)
    pos = int(tick) % total
    for action, n in segments:
        if pos < n:
            return action
        pos -= n
    return 0


# --------------------------------------------------------------------------- headless loop
def wait_to_present(stats, interval):
    if stats.present_ts:
        remaining = stats.present_ts[-1] + interval - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)


def run_headless(model, sampler, seed_frames, seed_act, out_path, *, seconds=3.0,
                 fps=FPS, neutralize_seed_actions=True,
                 scale=4, pace=True, measure=False, checkpoint_step=0, checkpoint_name="-",
                 steps=3, seed=0, device=None, max_ticks=None, sample=sample_frame,
                 seed_for_tick=frame_seed, actions=None, capture=None):
    """Headless demo loop (writes mp4, returns latency/miss stats).

    ``pace=True`` schedules one frame per 62.5 ms slot. Overruns are counted as deadline misses
    and are **not queued**: if a frame is late by whole slots those slots are skipped (plan v8
    §8.4). ``pace=False`` is a pure throughput measurement.
    """
    device = device or next(model.parameters()).device
    tick_seconds = 1 / fps
    ticks = int(max_ticks if max_ticks is not None else round(float(seconds) * fps))
    if ticks < 1:
        raise SystemExit("--seconds too small")
    if actions is not None and len(actions) < ticks:
        raise ValueError("Not enough actions for the headless clip")
    hist = np.asarray(seed_frames, dtype=np.uint8).copy()
    act = ActionBuffer(seed_act)
    if neutralize_seed_actions:
        act.act[:] = 0     # no action information from the seed
    else:
        act.set_outgoing(0)   # user drives from tick 0
    warmup(model, sampler, hist, act.act, device, sample=sample)
    writer = Mp4Writer(out_path, fps, (WIDTH * scale, HEIGHT * scale + 64))
    stats = LatencyStats()
    started = t0 = time.perf_counter()
    tick = 0
    next_print = max(1, fps)
    try:
        while tick < ticks:
            slot_start = t0 + tick * tick_seconds
            if pace:
                now = time.perf_counter()
                if now < slot_start:
                    time.sleep(slot_start - now)
                elif now > slot_start + tick_seconds:
                    late = min(ticks - tick, int((now - slot_start) / tick_seconds))
                    stats.skip(late)
                    tick += late
                    if tick >= ticks:
                        break
                    slot_start = t0 + tick * tick_seconds
            action = scripted_action(tick) if actions is None else int(actions[tick])
            t_snapshot = time.perf_counter()
            act.set_outgoing(action)
            frame, sample_ms = sample(model, sampler, hist, act.act, seed_for_tick(seed, tick),
                                            device)
            lines = overlay_lines(action, action_id_to_mask(action), tick, stats,
                                  checkpoint_name, checkpoint_step, steps, stats.fps(),
                                  stats.miss_pct(), gt_seed=tick < WARMUP_TICKS,
                                  snapshot_ms=sample_ms)
            image = render_headless_image(frame, scale, lines)
            if pace:
                wait_to_present(stats, tick_seconds)
            writer.write(image)
            present_ts = time.perf_counter()
            dt_ms = (present_ts - t_snapshot) * 1000.0
            if pace:
                miss = present_ts > slot_start + tick_seconds + _LATE_TOL
            else:
                miss = dt_ms > tick_seconds * 1000.0       # compute does not fit the 16 Hz slot
            stats.add(dt_ms, dt_ms, present_ts, miss=miss)
            if capture is not None:
                capture.append(frame.copy())
            hist = np.concatenate([hist[1:], frame[None]], axis=0)
            act.slide()
            tick += 1
            if pace:
                while tick < ticks and present_ts > t0 + tick * tick_seconds + tick_seconds + _LATE_TOL:
                    stats.skip(1)
                    tick += 1
                # After accounting for expired slots, start the next slot no
                # earlier than this presentation so lateness does not compound.
                t0 = max(t0, present_ts - tick * tick_seconds)
            if tick >= next_print or tick >= ticks:
                s = stats.summary()
                print("[headless] tick %4d/%d act=%2d infer %.1f ms p50 %s p95 %s "
                      "miss %.1f%%" % (tick, ticks, action, sample_ms,
                                       _fmt(s["snapshot_p50_ms"]), _fmt(s["snapshot_p95_ms"]),
                                       s["miss_pct"]), flush=True)
                next_print += max(1, fps)
                if next_print > ticks:
                    next_print = ticks
    finally:
        writer.close()
    s = stats.summary()
    result = {"out": str(out_path), "frames": writer.frames, "steps": int(steps),
              "snapshot_p50_ms": s["snapshot_p50_ms"],
              "snapshot_p95_ms": s["snapshot_p95_ms"],
              "snapshot_p99_ms": s["snapshot_p99_ms"],
              "event_p50_ms": s["event_p50_ms"], "event_p95_ms": s["event_p95_ms"],
              "event_p99_ms": s["event_p99_ms"], "miss_pct": s["miss_pct"],
              "misses": s["misses"], "skipped": s["skipped"], "presented": s["presented"], "fps": s["fps"]}
    if measure:
        warm = min(WARMUP_TICKS, max(0, tick // 10))
        samples = list(stats.snapshot_ms)[warm:] or list(stats.snapshot_ms)
        if samples:
            arr = np.asarray(samples, dtype=np.float64)
            result["warm_p50_ms"] = float(np.percentile(arr, 50))
            result["warm_p95_ms"] = float(np.percentile(arr, 95))
            result["warm_p99_ms"] = float(np.percentile(arr, 99))
        print("[measure] steps=%d ticks=%d p50=%.1f p95=%.1f p99=%.1f ms miss=%.1f%% "
              "(budget <=48 misses / 960 slots)" % (
                  steps, tick, result.get("warm_p50_ms", -1), result.get("warm_p95_ms", -1),
                  result.get("warm_p99_ms", -1), result["miss_pct"]), flush=True)
    print("[headless] wrote %s (%d frames, %.1f FPS wall)" % (
        out_path, writer.frames, writer.frames / max(1e-9, time.perf_counter() - started)), flush=True)
    return result


# --------------------------------------------------------------------------- interactive loop
def run_interactive(model, sampler, seed_frames, seed_act, *, scale=6, steps=3, seed=0,
                    neutralize_seed_actions=True,
                    checkpoint_step=0, checkpoint_name="-", device=None, fps=FPS, sample=sample_frame,
                    seed_for_tick=frame_seed, title="EDM-96"):
    """Pygame loop: one held-state snapshot per 62.5 ms slot, keydown/keyup latches."""
    try:
        import pygame
    except ImportError:
        raise SystemExit("pygame is not installed: pip install pygame (or use --headless)")
    device = device or next(model.parameters()).device
    tick_seconds = 1 / fps
    pygame.init()
    try:
        screen = pygame.display.set_mode((WIDTH * scale, HEIGHT * scale + 64))
    except pygame.error as exc:
        pygame.quit()
        raise SystemExit("cannot open a window (%s); use --headless over ssh" % exc)
    pygame.display.set_caption("%s playable demo (%dx%d @ %d Hz)" % (title, WIDTH, HEIGHT, fps))
    font = pygame.font.SysFont("monospace", 13)
    keymap = {pygame.K_LEFT: "left", pygame.K_RIGHT: "right", pygame.K_UP: "up",
              pygame.K_DOWN: "down", pygame.K_SPACE: "jump", pygame.K_a: "action"}
    focus_lost = getattr(pygame, "WINDOWFOCUSLOST", -1)

    held = HeldState()
    hist = np.asarray(seed_frames, dtype=np.uint8).copy()
    act = ActionBuffer(seed_act)
    if neutralize_seed_actions:
        act.act[:] = 0     # no action information from the seed
    else:
        act.set_outgoing(0)   # user drives from tick 0
    warmup(model, sampler, hist, act.act, device, sample=sample)
    stats = LatencyStats()
    tick = 0
    t0 = time.perf_counter()
    last_event_ts = None
    running = True
    reset = False

    def poll_events():
        """Drain pending events; returns (running, reset)."""
        nonlocal last_event_ts, reset
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False, reset
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    return False, reset
                if event.key == pygame.K_r:
                    reset = True
                elif event.key in keymap:
                    held.press(keymap[event.key])
                    last_event_ts = time.perf_counter()
            elif event.type == pygame.KEYUP:
                if event.key in keymap:
                    held.release(keymap[event.key])
                    last_event_ts = time.perf_counter()
            elif event.type == focus_lost:
                held.clear()          # focus loss clears held latches (plan v8 §5)
                last_event_ts = None
        return True, reset

    try:
        while running:
            slot_start = t0 + tick * tick_seconds
            while True:
                now = time.perf_counter()
                if now >= slot_start:
                    break
                running, reset = poll_events()
                if not running or reset:
                    break
                time.sleep(min(0.003, max(0.0, slot_start - now)))
            if not running:
                break
            if reset:
                held.clear()
                hist = np.asarray(seed_frames, dtype=np.uint8).copy()
                act = ActionBuffer(seed_act)
                if neutralize_seed_actions:
                    act.act[:] = 0     # no action information from the seed
                else:
                    act.set_outgoing(0)   # user drives from tick 0
                stats = LatencyStats()
                tick = 0
                t0 = time.perf_counter()
                last_event_ts = None
                reset = False
                continue
            # always drain events once per iteration: a permanently slow frame must still be
            # interruptible (and key latches must stay current)
            running, reset = poll_events()
            if not running:
                break
            if reset:
                held.clear()
                hist = np.asarray(seed_frames, dtype=np.uint8).copy()
                act = ActionBuffer(seed_act)
                if neutralize_seed_actions:
                    act.act[:] = 0     # no action information from the seed
                else:
                    act.set_outgoing(0)   # user drives from tick 0
                stats = LatencyStats()
                tick = 0
                t0 = time.perf_counter()
                last_event_ts = None
                reset = False
                continue
            now = time.perf_counter()
            if now > slot_start + tick_seconds:
                late = int((now - slot_start) / tick_seconds)
                stats.skip(late)
                tick += late
                slot_start = t0 + tick * tick_seconds
            snapshot = held.snapshot()
            action = held_to_action_id(snapshot)
            t_snapshot = time.perf_counter()
            act.set_outgoing(action)
            frame, sample_ms = sample(model, sampler, hist, act.act,
                                     seed_for_tick(seed, tick), device)
            surf = pygame.surfarray.make_surface(np.ascontiguousarray(frame.transpose(1, 0, 2)))
            surf = pygame.transform.scale(surf, (WIDTH * scale, HEIGHT * scale))
            screen.fill((0, 0, 0))
            screen.blit(surf, (0, 0))
            lines = overlay_lines(action, held_to_mask(snapshot), tick, stats,
                                  checkpoint_name, checkpoint_step, steps, stats.fps(),
                                  stats.miss_pct(), gt_seed=tick < CONTEXT,
                                  snapshot_ms=sample_ms)
            for i, text in enumerate(lines):
                screen.blit(font.render(text, True, (0, 255, 0)),
                            (2, HEIGHT * scale + 2 + i * 15))
            wait_to_present(stats, tick_seconds)
            pygame.display.flip()
            present_done = time.perf_counter()
            dt_ms = (present_done - t_snapshot) * 1000.0
            miss = present_done > slot_start + tick_seconds + _LATE_TOL
            event_ms = (None if last_event_ts is None
                        else (present_done - last_event_ts) * 1000.0)
            stats.add(dt_ms, event_ms, present_done, miss=miss)
            hist = np.concatenate([hist[1:], frame[None]], axis=0)
            act.slide()
            tick += 1
            # overruns are counted, not queued (plan v8 §8.4)
            while present_done > t0 + tick * tick_seconds + tick_seconds + _LATE_TOL:
                stats.skip(1)
                tick += 1
            t0 = max(t0, present_done - tick * tick_seconds)
    finally:
        pygame.quit()
    s = stats.summary()
    print("[play] ticks=%d %s" % (tick, json.dumps({k: s[k] for k in
          ("snapshot_p50_ms", "snapshot_p95_ms", "snapshot_p99_ms", "event_p95_ms",
           "miss_pct", "fps")})), flush=True)
    return {"ticks": int(tick), **s}


# --------------------------------------------------------------------------- CLI
def build_argparser():
    ap = argparse.ArgumentParser(description="Playable 96x64/16Hz EDM demo")
    ap.add_argument("--ckpt", default=None, help="checkpoint (EMA weights preferred)")
    ap.add_argument("--config", default=None, help="optional yaml config to cross-check")
    ap.add_argument("--clip-file", default=None, help="dataset shard npy to seed the context")
    ap.add_argument("--actions-file", default=None, help="action npy for --clip-file")
    ap.add_argument("--start", type=int, default=0, help="seed clip start frame s")
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--keep-seed-actions", action="store_true",
                    help="keep the dataset action slots in the seed context; by default ALL "
                         "seed action slots are zeroed (no action information from the seed)")
    ap.add_argument("--seed", type=int, default=0, help="seed clip + per-tick sampler noise")
    ap.add_argument("--steps", type=int, default=3, choices=[2, 3])
    ap.add_argument("--scale", type=int, default=6)
    ap.add_argument("--fps", type=int, default=FPS)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--out", default="/tmp/edm96_play.mp4")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--measure", action="store_true",
                    help="print warmed p50/p95/p99 + miss budget")
    ap.add_argument("--no-pace", action="store_true",
                    help="headless: do not simulate real-time slots (throughput only)")
    ap.add_argument("--random-context", action="store_true",
                    help="smoke-only: random uint8 context instead of a dataset window")
    ap.add_argument("--random-init", action="store_true",
                    help="smoke-only: random-initialised model instead of --ckpt")
    ap.add_argument("--device", default=None, choices=["cuda", "cpu"])
    ap.add_argument("--report-json", default=None, help="optional path for a JSON report")
    return ap


def main(argv=None):
    args = build_argparser().parse_args(argv)
    dev = torch.device(args.device) if args.device else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    if args.random_init:
        model = edm96.build_denoiser(edm96.make_denoiser_config(), dev)
        model.eval()
        ckpt_meta = {"name": "random-init", "step": 0, "path": None}
        print("[edm96_play] random-init model (smoke only)", flush=True)
    else:
        if not args.ckpt:
            raise SystemExit("--ckpt is required (or --random-init for smoke)")
        model, ckpt_meta = load_checkpoint_model(args.ckpt, args.config, dev)
        print("[edm96_play] loaded %s step=%d" % (ckpt_meta["path"], ckpt_meta["step"]),
              flush=True)
    print("[edm96_play] device=%s steps=%d scale=%d headless=%s"
          % (dev, args.steps, args.scale, args.headless), flush=True)
    if args.random_context:
        seed_frames, seed_act, seed_meta = random_seed_context(args.seed)
    elif args.clip_file:
        seed_frames, seed_act, seed_meta = seed_from_clip(args.clip_file, args.start,
                                                          args.actions_file)
    else:
        root = os.environ.get("GAMEWM_ROOT")
        try:
            seed_frames, seed_act, seed_meta = seed_from_dataset(
                root, args.split if args.split in ("train", "test") else "train", args.seed)
        except Exception as exc:
            raise SystemExit("cannot seed from the native dataset (%s); pass --clip-file or "
                             "--random-context" % exc)
    print("[edm96_play] seed: %s" % json.dumps(seed_meta), flush=True)
    sampler = edm96.build_sampler(model, steps=args.steps)
    if args.headless:
        res = run_headless(model, sampler, seed_frames, seed_act, args.out,
                           seconds=args.seconds, fps=args.fps, scale=args.scale,
                           pace=not args.no_pace, measure=args.measure,
                           checkpoint_step=ckpt_meta["step"],
                           checkpoint_name=ckpt_meta["name"], steps=args.steps,
                           seed=args.seed, device=dev)
    else:
        res = run_interactive(model, sampler, seed_frames, seed_act, scale=args.scale,
                              steps=args.steps, seed=args.seed,
                              checkpoint_step=ckpt_meta["step"],
                              checkpoint_name=ckpt_meta["name"], device=dev, fps=args.fps,
                              neutralize_seed_actions=not args.keep_seed_actions)
    res.update({"ckpt": ckpt_meta["path"], "ckpt_step": ckpt_meta["step"],
                "seed": args.seed, "seed_meta": seed_meta, "device": str(dev)})
    if args.report_json:
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_json).write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
