"""Training loop for the native 96x64 / 16 Hz five-slot EDM world model.

Implements plan v8 §8.3 / §10.2 / §11.4 around the vendored DIAMOND model adapter
(:mod:`gamewm.models.edm96`, five action slots + history-sigma conditioning):

* ordinary updates: 75% 5-frame windows (4 context + 1 target) and 25% 6-frame windows
  (4 context + 2 targets; the second target's context gets upstream's detached quantized
  single-step feedback).  History corruption: 50% clean / 50% ``sigma_h ~ U[0, 0.06]`` added to
  the 4 real history frames of 5-frame windows; any window containing feedback uses
  ``sigma_h = 0`` and no Gaussian corruption.
* after ``0.8 * steps``: 75% ordinary / 25% generated-history updates.  The generated branch
  samples an aligned 6/7-frame clip, generates ``k in {1,2}`` frames with the online model's
  3-step upstream ``DiffusionSampler`` (detached, uint8-quantised), rebuilds the 4-frame history
  and supervises only the final aligned GT target.
* AdamW (lr 1e-4, wd 1e-2), grad clip 1.0, EMA 0.999, bf16 autocast when supported else
  fp16 + scaler.  Atomic checkpoints every 5k steps with weights / EMA / optimizer / scaler /
  RNG states / phase / step / config; resume support.
* Dashboard-compatible writers under the out dir: ``config.yaml``, ``log.csv``, ``metrics.csv``,
  ``runtime.json`` (same columns/layout as the existing trainer / ``gamewm.scripts.dashboard``).

Run::

    PYTHONPATH=src GAMEWM_ROOT=/path/to/gamewm \
      /path/to/gamewm/.venv/bin/python -m gamewm.train.edm96_train \
      --out runs/edm96_16hz --steps 120000

    # CPU/GPU-agnostic 3-step smoke (writes all artifacts, exercises both update branches):
    ... -m gamewm.train.edm96_train --smoke --out /tmp/edm96_smoke
"""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import yaml

# Import the adapter first: it fixes sys.path for the vendored DIAMOND modules.
from gamewm.models import edm96  # noqa: E402
from gamewm.data.native96 import Native96  # noqa: E402
from gamewm.models.edm96 import FiveSlotDenoiser  # noqa: E402
from gamewm.platform import describe, require_accelerator  # noqa: E402
from gamewm.scripts import edm96_track as tracker  # noqa: E402

LOG_COLS = ["step", "loss", "lr", "s_per_step", "grad_norm", "gpu_mem_mb", "loss_ema",
            "phase", "branch", "seq_len", "sigma_h_mean", "gen_k"]
MET_COLS = ["step", "val_loss", "val_psnr", "test_loss", "test_psnr",
            "val_h1", "val_h2", "val_h3", "val_h4", "test_h1", "test_h2",
            "test_h3", "test_h4", "eval_steps", "roll5_h4", "roll5_h8", "roll5_h20",
            # counterfactual action-conditioning probe (same context/noise, held action differs)
            "act_dx_left", "act_dx_right", "act_jump_up", "act_noop_dx",
            "act_effect", "act_respect", "act_dir_ok", "act_pair_l1",
            "act_jump1_up", "act_jump_effect", "act_jump_respect", "act_jump_ok",
            # landmark-tracked world displacement (px/frame): the gate-relevant measurement
            "act_track_left", "act_track_right", "act_track_noop", "act_track_jump",
            # teacher-forced counterfactual: does the branch matching the GT action win?
            "act_cf_psnr_correct", "act_cf_psnr_best_other", "act_cf_match",
            # generated camera pan vs ground truth, px/frame - the motion axis (appearance plateaus first)
            "act_pan_gt", "act_pan_left", "act_pan_right", "act_pan_noop",
            # fraction of the four landmark measurements that actually locked (0.0 dx is ambiguous)
            "act_track_ok"]
#: One-step validation PSNR at these sigmas fills metrics.csv ``val_h1..h4``.
VAL_SIGMAS = (0.05, 0.2, 0.5, 1.0)


@dataclass
class TrainConfig:
    """Flat training config; saved to checkpoints / ``config.yaml`` (nested dashboard layout)."""

    data_root: Optional[str] = None
    out: str = "runs/edm96_16hz"
    steps: int = 120000
    phase_frac: float = 0.8
    micro_batch: int = 8
    grad_accum: int = 4
    lr: float = 1e-4
    weight_decay: float = 1e-2
    clip: float = 1.0
    ema_decay: float = 0.999
    sigma_loc: float = -0.4
    sigma_scale: float = 1.2
    sigma_min: float = 0.002
    sigma_max: float = 20.0
    history_sigma_max: float = 0.06
    stratified_sample: bool = False   # draw batches from NOOP/LEFT/RIGHT/jump-onset strata
    #: probability of horizontally mirroring a training window and swapping LEFT/RIGHT ids. The game
    #: pans left at ~0.25-0.8 px/frame against ~1.2-1.5 right, so real leftward motion is both rare and
    #: weak; mirroring produces full-quality leftward windows with no extra disk.
    mirror_prob: float = 0.0
    #: linear warmup steps and cosine floor for the learning-rate schedule (1.0 floor = off)
    lr_warmup_steps: int = 0
    lr_min_frac: float = 1.0
    action_probe: bool = True         # counterfactual action probe at each validation
    strata_weights: tuple = (0.25, 0.25, 0.25, 0.25)  # jump_onset, noop, left, right
    feedback_frac: float = 0.25       # ordinary: share of 6-frame feedback windows
    pair_frac: float = 0.0            # ordinary: share of micro-batches drawn as counterfactual groups
    history_corrupt_prob: float = 0.5  # share of windows whose real history gets sigma_h noise
    gen_frac: float = 0.25            # after boundary: share of generated-history updates
    gen_micro_batch: int = 4
    gen_grad_accum: int = 8
    sampler_steps: int = 3
    gen_k_min: int = 1
    gen_k_max: int = 2
    log_every: int = 25
    ckpt_every: int = 5000
    media_every: int = 500
    media_horizon: int = 48
    media_contexts: int = 5
    media_start_mode: str = "start"   # start | random (debug): media clip start policy
    media_mixed: str = "allow"        # allow | require-unmixed: mixed action-slot filter
    val_every: int = 1500
    eval_batch: int = 8
    eval_seed: int = 7919
    seed: int = 0
    smoke: bool = False
    resume: Optional[str] = None
    resume_allow_config_change: bool = False
    init_from: Optional[str] = None   # warm start: load weights only, fresh optimizer/schedule
    device: Optional[str] = None
    amp: str = "auto"                 # auto | bf16 | fp16 | none
    keep_last: int = 0                # 0 = keep every periodic checkpoint
    force_branch: Optional[str] = None  # smoke-only: "ordinary" | "generated"
    probe: bool = False               # throughput/VRAM probe: no validation, no checkpoints

    @property
    def batch_size(self):
        return self.micro_batch * self.grad_accum

    @property
    def phase_boundary(self):
        return int(round(self.phase_frac * self.steps))


def apply_smoke_defaults(cfg: TrainConfig) -> TrainConfig:
    """Tiny 3-step run that exercises both update branches and every writer."""
    cfg.smoke = True
    cfg.steps = 3
    cfg.micro_batch = 2
    cfg.grad_accum = 1
    cfg.gen_micro_batch = 2
    cfg.gen_grad_accum = 1
    cfg.log_every = 1
    cfg.ckpt_every = 2
    cfg.val_every = 2
    cfg.eval_batch = 2
    cfg.keep_last = 2
    cfg.force_branch = "generated"   # last (post-boundary) step exercises the generated branch
    return cfg


_DATASET_FP_CACHE = {}


def _dataset_content_sha256(data_root) -> str:
    """sha256 over every dataset array (shards/actions/states/valid/valid_val/mixed).

    The manifest hash only identifies the inventory; this binds the actual training content so a
    same-shape shard or mask replacement invalidates a resume. Cached per process on the manifest
    stat so checkpoint writes do not re-read ~18 GB.
    """
    root = _dataset_dir(data_root)
    man = root / "manifest.json"
    try:
        st = man.stat()
        key = (str(root), st.st_mtime_ns, st.st_size)
    except OSError:
        return ""
    if key in _DATASET_FP_CACHE:
        return _DATASET_FP_CACHE[key]
    h = hashlib.sha256()
    for sub in ("shards", "actions", "states", "valid", "valid_val", "mixed"):
        for split in ("train", "test"):
            d = root / sub / split
            if not d.is_dir():
                continue
            for f in sorted(d.glob("*.npy")):
                h.update(("%s/%s/%s\0" % (sub, split, f.name)).encode())
                with open(f, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
    fp = h.hexdigest()
    _DATASET_FP_CACHE[key] = fp
    return fp


def _dataset_dir(data_root) -> Path:
    """Single source of truth for which dataset directory a run reads."""
    root = data_root or os.environ.get("GAMEWM_ROOT") or ""
    name = os.environ.get("GAMEWM_DATASET") or "supertux_l1_96_16"
    return Path(str(root)) / "data" / name


def _pairs_sha256(data_root) -> str:
    """Hash of the counterfactual group metadata; a changed pairs set must invalidate a resume."""
    p = _dataset_dir(data_root) / "groups.json"
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return ""


def _cohorts_sha256(data_root) -> str:
    p = _dataset_dir(data_root) / "cohorts.json"
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return ""


def _manifest_sha256(data_root) -> str:
    """sha256 of the frozen dataset manifest, bound into every checkpoint config."""
    p = Path(str(data_root)) / "data" / "supertux_l1_96_16" / "manifest.json"
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return ""


def _resume_config_diff(want: dict, got: dict):
    """Names of the dataset/schedule fields that changed since the checkpoint was written."""
    diff = []
    for sec in ("data", "sigma", "sampler"):
        if want.get(sec) != got.get(sec):
            diff.append(sec)
    if want.get("seed") != got.get("seed"):
        diff.append("seed")
    if want.get("amp") != got.get("amp"):
        diff.append("amp")
    wtrain, gtrain = want.get("train", {}), got.get("train", {})
    for k in ("steps", "phase_boundary", "batch_size", "micro_batch", "grad_accum",
              "lr", "weight_decay", "clip", "ema", "gen_frac", "gen_micro_batch",
              "gen_grad_accum", "gen_k_min", "gen_k_max", "feedback_frac",
              "pair_frac", "strata_weights", "history_corrupt_prob"):
        if wtrain.get(k) != gtrain.get(k):
            diff.append("train." + k)
    return diff


def config_doc(cfg: TrainConfig) -> dict:
    """Nested config document compatible with ``gamewm.scripts.dashboard``."""
    model = dict(edm96.DEFAULT_MODEL)
    model.update(edm96.DEFAULT_DENOISER)
    data_root = cfg.data_root or os.environ.get("GAMEWM_ROOT") or ""
    return {
        "data": {
            "root": str(data_root),
            "dataset": "supertux_l1_96_16",
            "manifest_sha256": _manifest_sha256(data_root),
            "content_sha256": _dataset_content_sha256(data_root),
            "pairs_sha256": _pairs_sha256(data_root),
            "pair_frac": float(getattr(cfg, "pair_frac", 0.0)),
            "strata_weights": list(getattr(cfg, "strata_weights", []) or []),
            "history_corrupt_prob": float(getattr(cfg, "history_corrupt_prob", 0.5)),
            "stratified_sample": bool(getattr(cfg, "stratified_sample", False)),
            "mirror_prob": float(getattr(cfg, "mirror_prob", 0.0)),
            "lr_warmup_steps": int(getattr(cfg, "lr_warmup_steps", 0)),
            "lr_min_frac": float(getattr(cfg, "lr_min_frac", 1.0)),
            "cohorts_sha256": _cohorts_sha256(data_root),
            "context": edm96.SLOTS - 1,
            "target": 1,
            "fps": 16,
            "width": 96,
            "height": 64,
            "split": "train",
            "valid_split": "train",
        },
        "model": model,
        "sigma": {
            "loc": cfg.sigma_loc,
            "scale": cfg.sigma_scale,
            "sigma_min": cfg.sigma_min,
            "sigma_max": cfg.sigma_max,
            "history_sigma_max": cfg.history_sigma_max,
            "sample": dict(edm96.DEFAULT_SIGMA_TRAINING),
        },
        "sampler": {"steps": cfg.sampler_steps, "sigma_min": 0.002, "sigma_max": 5.0,
                    "rho": 7, "order": 1, "s_churn": 0.0},
        "train": {
            "steps": int(cfg.steps),
            "batch_size": int(cfg.batch_size),
            "micro_batch": int(cfg.micro_batch),
            "grad_accum": int(cfg.grad_accum),
            "lr": float(cfg.lr),
            "weight_decay": float(cfg.weight_decay),
            "clip": float(cfg.clip),
            "ema": float(cfg.ema_decay),
            "phase_boundary": int(cfg.phase_boundary),
            "gen_frac": float(cfg.gen_frac),
            "gen_micro_batch": int(cfg.gen_micro_batch),
            "gen_grad_accum": int(cfg.gen_grad_accum),
            "gen_k_min": int(cfg.gen_k_min),
            "gen_k_max": int(cfg.gen_k_max),
            "feedback_frac": float(cfg.feedback_frac),
            "out": str(cfg.out),
            "ckpt_every": int(cfg.ckpt_every),
            "log_every": int(cfg.log_every),
            "val_every": int(cfg.val_every),
            "media_every": int(cfg.media_every),
            "media_horizon": int(cfg.media_horizon),
            "media_contexts": int(cfg.media_contexts),
            "media_start_mode": str(cfg.media_start_mode),
            "media_mixed": str(cfg.media_mixed),
        },
        "seed": int(cfg.seed),
        "smoke": bool(cfg.smoke),
        "amp": cfg.amp,
    }


# ---------------------------------------------------------------------------- device / amp
def resolve_device(cfg: TrainConfig):
    if cfg.device:
        dev = torch.device(cfg.device)
        if dev.type == "cpu" and not (cfg.smoke or os.environ.get("GAMEWM_ALLOW_CPU") == "1"):
            raise RuntimeError("CPU training requires --smoke or GAMEWM_ALLOW_CPU=1")
        return dev
    if torch.cuda.is_available():
        return torch.device("cuda")
    if cfg.smoke or os.environ.get("GAMEWM_ALLOW_CPU") == "1":
        return torch.device("cpu")
    return require_accelerator("edm96_train")


def resolve_amp(cfg: TrainConfig, dev: torch.device):
    """Return ``(dtype_or_None, scaler_or_None, label)``."""
    want = cfg.amp
    if want == "auto":
        want = "bf16" if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else (
            "fp16" if dev.type == "cuda" else "none")
    if want == "bf16" and dev.type != "cuda":
        want = "none"
    if want == "fp16":
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=True)
        except (AttributeError, TypeError):  # older torch
            scaler = torch.cuda.amp.GradScaler()
        return torch.float16, scaler, "fp16"
    if want == "bf16":
        return torch.bfloat16, None, "bf16"
    return None, None, "none"


def autocast_ctx(dev: torch.device, amp_dtype):
    if amp_dtype is None:
        return torch.autocast(device_type=dev.type, enabled=False)
    return torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=True)


# ---------------------------------------------------------------------------- data helpers
def build_data(cfg: TrainConfig):
    train_ds = Native96("train", "train", root=cfg.data_root)
    _gp = _dataset_dir(cfg.data_root) / "groups.json"
    if _gp.is_file():
        n_groups = train_ds.load_groups(_gp)
        print("[edm96] counterfactual groups: %d" % n_groups, flush=True)
    val_ds = Native96("train", "val", root=cfg.data_root)
    return train_ds, val_ds


def to_tensor(x, dev):
    return torch.from_numpy(np.ascontiguousarray(x)).to(dev)


def make_val_batch(val_ds, cfg, dev, val=True):
    """Fixed validation windows (valid_val masks on train runs), reused for every eval."""
    rng = np.random.default_rng(int(cfg.eval_seed))
    w = val_ds.sample(int(cfg.eval_batch), rng, seq_targets=1, val=val)
    obs = torch.from_numpy(np.ascontiguousarray(w.obs))
    targets = torch.from_numpy(np.ascontiguousarray(w.targets))
    act = torch.from_numpy(np.ascontiguousarray(w.act))
    return {"obs": obs, "targets": targets, "act": act, "n": int(len(w.ok)),
            "starts": w.starts, "run_ids": w.run_ids}


def history_corruption(obs, rng, torch_gen, cfg, dev):
    """``history_corrupt_prob`` share corrupt: sigma_h ~ U[0, history_sigma_max] on the 4 real
    history frames. The corrupted frames are carried into the second (autoregressive) context."""
    b = obs.shape[0]
    corrupt = rng.random(b) < float(getattr(cfg, "history_corrupt_prob", 0.5))
    sigma_h = np.zeros(b, dtype=np.float32)
    n_corrupt = int(corrupt.sum())
    if n_corrupt:
        sigma_h[corrupt] = rng.uniform(0.0, float(cfg.history_sigma_max), size=n_corrupt)
    sh = torch.from_numpy(sigma_h).to(dev)
    noise = torch.randn(obs[:, :4].shape, generator=torch_gen, dtype=torch.float32).to(dev)
    obs = obs.clone()
    obs[:, :4] = obs[:, :4] + sh.reshape(-1, 1, 1, 1, 1) * noise
    return obs, sh


def _strata(cfg):
    return tuple(cfg.strata_weights) if getattr(cfg, "stratified_sample", False) else None


def ordinary_micro_batch(train_ds, cfg, rng, torch_gen, dev):
    """One ordinary micro-batch: 5-frame (75%) or 6-frame feedback (25%) windows."""
    seq_targets = 2 if rng.random() < float(cfg.feedback_frac) else 1
    b = int(cfg.micro_batch)
    groups = getattr(train_ds, "_groups", None)
    pair_frac = float(getattr(cfg, "pair_frac", 0.0))
    if pair_frac > 0.0 and rng.random() < pair_frac:
        if not groups:
            raise RuntimeError("--pair-frac > 0 but no counterfactual groups are loaded")
        if b % 4:
            raise RuntimeError("paired micro-batches need a batch size divisible by 4")
        # complete four-branch groups: same context, four commands (b//4 groups -> b windows)
        w = train_ds.sample_groups(b // 4, rng, seq_targets=seq_targets)
        w.source = "paired"
    else:
        # base half is drawn from NON-paired runs only, or the two halves would overlap
        if pair_frac > 0.0:
            # base windows still go through the stratifier: pairing must not silently change the
            # action distribution of the non-paired half
            w = train_ds.sample_base(b, rng, seq_targets=seq_targets,
                                     strata_weights=_strata(cfg))
            w.source = "base"
        else:
            w = train_ds.sample(b, rng, seq_targets=seq_targets, strata_weights=_strata(cfg),
                                mirror_prob=float(getattr(cfg, "mirror_prob", 0.0)))
            w.source = "real"
    obs = to_tensor(w.obs, dev)
    targets = to_tensor(w.targets, dev)
    act = to_tensor(w.act, dev)
    n = 4
    seq = int(seq_targets)
    # corruption applies to the real history of BOTH window kinds: at feedback_frac 1.0 the
    # 5-frame branch disappears, so skipping it here would silently drop the regulariser
    hist, sh = history_corruption(obs, rng, torch_gen, cfg, dev)
    sigma_h = sh.reshape(b, 1).expand(b, seq).contiguous()
    obs_seq = torch.cat([hist, targets], dim=1)                       # (B, 4+seq, 3, H, W)
    mask = torch.ones(b, n + seq, dtype=torch.bool, device=dev)
    return {"obs_seq": obs_seq, "act": act, "mask": mask, "sigma_hist": sigma_h,
            "seq_len": n + seq, "sigma_h_mean": float(sigma_h.mean().item()),
            "branch": "feedback" if seq == 2 else "ordinary"}


def generated_micro_batch(train_ds, cfg, sampler, model, rng, gen_rng, dev, k=None):
    """Generated-history micro-batch: generate k frames, supervise the final aligned GT target."""
    if k is None:
        k = int(gen_rng.integers(int(cfg.gen_k_min), int(cfg.gen_k_max) + 1))
    length = 4 + k + 1                       # 4 context + k generated + 1 GT target
    b = int(cfg.gen_micro_batch)
    clip = train_ds.sample_clip(b, rng, length=length, strata_weights=_strata(cfg),
                                mirror_prob=float(getattr(cfg, "mirror_prob", 0.0)))
    frames = to_tensor(clip.frames, dev)     # (B,L,3,H,W)
    acts = to_tensor(clip.act, dev)          # (B,L) slots a[s-1 .. s+L-2]
    ctx = frames[:, :4]
    gen_frames = []
    for j in range(k):
        a_j = acts[:, j:j + 5]
        seed_int = int(gen_rng.integers(0, 2 ** 31 - 1))
        g = edm96.sample_next_frame(model, sampler, ctx, a_j, noise_seed=seed_int)
        g = g.detach()
        gen_frames.append(g)
        ctx = torch.cat([ctx[:, 1:], g.unsqueeze(1)], dim=1)
    # 4-frame history right before the supervised target: (4-k) real frames + k generated.
    hist = torch.cat([frames[:, k:4]] + [g.unsqueeze(1) for g in gen_frames], dim=1)
    target = frames[:, k + 4:k + 5]          # final aligned GT target (never generated)
    act_seq = acts[:, k:k + 5]               # slots producing history frames + target
    obs_seq = torch.cat([hist, target], dim=1)
    sigma_h = torch.zeros(b, 1, device=dev)
    mask = torch.ones(b, 5, dtype=torch.bool, device=dev)
    return {"obs_seq": obs_seq, "act": act_seq, "mask": mask, "sigma_hist": sigma_h,
            "seq_len": 5, "sigma_h_mean": 0.0, "branch": "generated", "gen_k": int(k)}


# ---------------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(eval_model, ema, val_batch, cfg, dev, amp_dtype):
    """EMA one-step validation: loss on fixed windows + PSNR at fixed sigmas."""
    eval_model.load_state_dict(ema)
    eval_model.eval()
    obs = val_batch["obs"].to(dev)
    targets = val_batch["targets"].to(dev)
    act = val_batch["act"].to(dev)
    b = obs.shape[0]
    n = 4
    ctx = obs.reshape(b, n * 3, obs.shape[-2], obs.shape[-1])
    obs_seq = torch.cat([obs, targets], dim=1)
    mask = torch.ones(b, n + 1, dtype=torch.bool, device=dev)
    with torch.random.fork_rng(devices=([dev.index or 0] if dev.type == "cuda" else [])):
        torch.manual_seed(int(cfg.eval_seed))
        with autocast_ctx(dev, amp_dtype):
            val_loss = eval_model.loss_and_logs(obs_seq, act, mask,
                                                torch.zeros(b, device=dev))
    psnrs = []
    for j, sigma in enumerate(VAL_SIGMAS):
        with torch.random.fork_rng(devices=([dev.index or 0] if dev.type == "cuda" else [])):
            torch.manual_seed(int(cfg.eval_seed) + 1 + j)
            s = torch.full((b,), float(sigma), device=dev)
            noisy = eval_model.apply_noise(targets[:, 0], s, eval_model.cfg.sigma_offset_noise)
            with autocast_ctx(dev, amp_dtype):
                cs = eval_model.compute_conditioners(s)
                out = eval_model.compute_model_output(noisy, ctx, act, cs,
                                                      torch.zeros(b, device=dev))
            pred = eval_model.wrap_model_output(noisy, out, cs)
            mse = float(torch.nn.functional.mse_loss(pred, targets[:, 0]))
            psnrs.append(10.0 * math.log10(4.0 / max(mse, 1e-12)))
    return {"val_loss": float(val_loss.item()), "val_psnr": float(np.mean(psnrs)),
            "val_h": psnrs, "eval_steps": int(b)}




# ------------------------------------------------------------- action probe
#: 12-ID space: h*4 + jump*2 + action  (LEFT=4, RIGHT=8, JUMP=2, NOOP=0)
#: ``jump`` holds JUMP (re-jumps on landing), ``jump1`` presses it once then NOOPs: the latter is
#: the honest single-impulse test of jump conditioning.
ACTION_PROBE_IDS = {"left": 4, "right": 8, "jump": 2, "jump1": 2, "noop": 0}


def _probe_action(name, i):
    """Action to hold at rollout step ``i`` for a probe branch."""
    if name == "jump1":
        return 2 if i == 0 else 0
    return ACTION_PROBE_IDS[name]


def _mean_pan(frames, stride=2):
    """Mean horizontal scene shift between consecutive frames, px/frame (phase correlation).

    This is the motion instrument validated against real play; it is what showed that commanded LEFT
    reaches ground-truth pan rate late in the world-coverage run. Logging it here makes that visible in
    metrics.csv and therefore on the dashboard, which otherwise only shows appearance metrics that
    plateau long before the motion behaviour changes.
    """
    if len(frames) < 3:
        return 0.0
    out = []
    for i in range(0, len(frames) - 1, max(1, stride)):
        out.append(_phase_shift(frames[i], frames[i + 1])[0])
    return float(np.mean(out)) if out else 0.0


def _phase_shift(a, b):
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    (dx, dy), _ = cv2.phaseCorrelate(ga, gb)
    return float(dx), float(dy)


@torch.no_grad()
def probe_action_respect(eval_model, sampler, obs0, act_ctx, cfg, dev,
                         steps=None, horizon=32, gt_next=None):
    """Counterfactual action probe: identical context and identical sampler noise per step, only
    the HELD action differs (LEFT / RIGHT / JUMP / NOOP). Returns signed cumulative phase shift per
    branch and the conditioning-respect ratios over time.

    ``respect`` = |dx_right - dx_left| / (|dx_noop| + eps): how much the action moves the world
    relative to the model's own drift. A decaying curve means conditioning fades during rollout.
    """
    steps = int(cfg.sampler_steps if steps is None else steps)
    obs0 = obs0.to(dev)
    act_ctx = act_ctx.to(dev)
    B = int(obs0.shape[0])
    frames = {}
    shifts = {}
    for name in ACTION_PROBE_IDS:
        aid = _probe_action(name, 0)
        slots = torch.cat([act_ctx[:, :4],
                           torch.full((B, 1), aid, dtype=torch.long, device=dev)], dim=1)
        obs = obs0.clone()
        seq, sx, sy = [], [], []
        prev = edm96.to_uint8(obs[:1, -1].float())[0].permute(1, 2, 0).cpu().numpy()
        for i in range(horizon):
            nxt = edm96.sample_next_frame(eval_model, sampler, obs, slots, noise_seed=7000 + i)
            arr = edm96.to_uint8(nxt[0].float().cpu()).permute(1, 2, 0).numpy()
            dx, dy = _phase_shift(prev, arr)
            sx.append(dx); sy.append(dy); prev = arr
            seq.append(arr)
            obs = torch.cat([obs[:, 1:], nxt[:, None]], dim=1)
            aid = _probe_action(name, i + 1)
            slots = torch.cat([slots[:, 1:],
                               torch.full((B, 1), aid, dtype=torch.long, device=dev)], dim=1)
        frames[name] = np.stack(seq)          # (H, H_px, W_px, 3) uint8
        shifts[name] = (np.asarray(sx), np.asarray(sy))

    def _cum(name, h):
        # image shift is opposite to world motion (camera pans with Tux): negate dx
        return -float(np.sum(shifts[name][0][:h])), -float(np.sum(shifts[name][1][:h]))

    out = {}
    # Teacher-forced counterfactual match: the branch that matches the ground-truth action should
    # produce the frame closest to what actually happened. This needs no landmark tracking and is
    # the most direct test of "does the model use the command".
    if gt_next is not None:
        # gt_next arrives normalised in [-1,1]; convert exactly like the sampler does
        _gt = gt_next if torch.is_tensor(gt_next) else torch.as_tensor(gt_next)
        gt_u8 = edm96.to_uint8(_gt.float().cpu()).permute(0, 2, 3, 1).numpy()
        # map the outgoing action id (0..11) to the probe branch name. The probe generates the four
        # canonical branches (no action-button bit), so the ACT bit is folded: the metric therefore
        # tests DIRECTION and JUMP use, not the run button.
        def _branch_of(aid):
            h_dir, jmp = int(aid) >> 2, (int(aid) >> 1) & 1
            if jmp:
                return "jump"
            return {1: "left", 2: "right", 0: "noop"}.get(h_dir, "noop")
        correct, wrong, n_exact = [], [], 0
        for b in range(gt_u8.shape[0]):
            aid = int(act_ctx[b, -1].item())
            want = _branch_of(aid)      # every id 0..11 maps to one of the four branches
            scores = {}
            for name, seq in frames.items():
                if name not in ("left", "right", "jump", "noop"):
                    continue
                pred = seq[0].astype(np.float32)
                mse = float(np.mean((pred - gt_u8[b].astype(np.float32)) ** 2))
                scores[name] = 10.0 * np.log10(255.0 ** 2 / max(mse, 1e-6))
            if want in scores:
                n_exact += 1
                correct.append(scores[want])
                others = [v for k, v in scores.items() if k != want]
                if others:
                    wrong.append(max(others))
        if correct and wrong:
            out["act_cf_psnr_correct"] = float(np.mean(correct))
            out["act_cf_psnr_best_other"] = float(np.mean(wrong))
            out["act_cf_match"] = float(np.mean(correct) - np.mean(wrong))
            out["act_cf_n"] = float(n_exact)
    for h, tag in ((min(16, horizon), "1s"), (min(32, horizon), "2s")):
        if h <= 0:
            continue
        lx, _ = _cum("left", h); rx, _ = _cum("right", h); nx, _ = _cum("noop", h)
        _, jy = _cum("jump", h)
        effect = abs(rx - lx)
        out["act_dx_left_" + tag] = lx
        out["act_dx_right_" + tag] = rx
        j1y, _ = _cum("jump1", h)
        _, ny = _cum("noop", h)
        out["act_jump_up_" + tag] = jy             # held JUMP; positive = upward
        out["act_jump1_up_" + tag] = j1y           # single-jump impulse
        out["act_noop_dx_" + tag] = nx
        out["act_effect_" + tag] = effect
        out["act_respect_" + tag] = effect / (abs(nx) + 1e-6)
        out["act_dir_ok_" + tag] = 1.0 if rx > lx else 0.0
        jump_effect = j1y - ny
        out["act_jump_effect_" + tag] = jump_effect
        out["act_jump_respect_" + tag] = jump_effect / (abs(ny) + 1e-6)
        out["act_jump_ok_" + tag] = 1.0 if j1y > ny + 1.0 else 0.0
        hh = min(h, frames["left"].shape[0])
        # one landmark chosen from the shared GT context, reused by every branch
        _ctx_u8 = edm96.to_uint8(obs0[:1, -1].float())[0].permute(1, 2, 0).cpu().numpy()
        _ctx_frames = [edm96.to_uint8(obs0[0, i].float()).permute(1, 2, 0).cpu().numpy()
                       for i in range(obs0.shape[1])]
        # generated motion vs the ground-truth motion of the same window
        out["act_pan_gt_" + tag] = _mean_pan(list(_ctx_frames))
        for br in ("left", "right", "noop"):
            out["act_pan_%s_%s" % (br, tag)] = _mean_pan(list(frames[br][:hh]))
        _box = tracker.pick_landmark(_ctx_u8)
        out["act_pair_l1_" + tag] = float(
            np.abs(frames["left"][:hh].astype(np.int16) - frames["right"][:hh].astype(np.int16)).mean()
            / 255.0)
        # world px/frame from a static landmark: robust where phase correlation aliases
        _ok = 0
        for br in ("left", "right", "noop", "jump1"):
            m = tracker.measure([_ctx_u8] + list(frames[br][:hh]), box=_box)
            key = "act_track_%s_%s" % ("jump" if br == "jump1" else br, tag)
            ok = bool(m.get("ok"))
            _ok += int(ok)
            out[key] = float(m.get("dx_per_frame", 0.0)) if ok else 0.0
        # a failed landmark lock currently reads as 0.0 px/frame, which is indistinguishable from
        # "the world did not move". Record how many of the four measurements actually succeeded.
        out["act_track_ok_" + tag] = _ok / 4.0
    return out


# --------------------------------------------------------------------------- media artifacts
def _rgb_frames(t):
    """torch (T,3,H,W) in [-1,1] -> list of uint8 HWC RGB frames."""
    u = edm96.to_uint8(t.detach().float().cpu()).permute(0, 2, 3, 1).numpy()
    return [u[i] for i in range(u.shape[0])]


def _write_video(frames, path, fps=16):
    h, w = frames[0].shape[:2]
    path = Path(path)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-framerate", str(fps), "-i", "-",
           "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    proc.wait()


def write_short_clip(compare, out, n_frames=12, scale=2, fps=16, from_end=False):
    """Derive a big looping ``short_*`` clip from an existing GT|MODEL compare video.

    No new model sampling: it trims ``n_frames`` frames of the compare rollout (head by
    default, tail with ``from_end``), upscales by ``scale`` (nearest, keeps the labels crisp)
    and re-encodes at ``fps``. 12 frames at 16 fps = 0.750 s.
    """
    compare, out = Path(str(compare)), Path(str(out))
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if from_end:
        cmd += ["-sseof", "-%.3f" % (float(n_frames) / float(fps))]
    cmd += ["-i", str(compare), "-frames:v", str(int(n_frames)), "-an",
            "-vf", "scale=iw*%d:ih*%d:flags=neighbor" % (int(scale), int(scale)),
            "-r", str(fps), "-c:v", "libx264", "-preset", "ultrafast",
            "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    return out


#: Fixed seed for ``--media-start-mode random`` (debug only): never seeded with ``step``, so even
#: the debug windows are identical across checkpoints.
MEDIA_RANDOM_SEED = 424242


def _media_bounds_ok(s0, horizon, n_frames, n_acts):
    """True when a rollout from ``s0`` only reads frames / action slots that exist.

    Five-slot convention (``gamewm.models.edm96.sample_next_frame``): a rollout from context
    frames ``f[s0 .. s0+3]`` takes the 5 slots ``a[s0-1 .. s0+3]`` -- the 4 slots that produced
    the context plus the outgoing action ``a[s0+3]`` that produces ``f[s0+4]``. Step ``j`` reads
    ``a[s0-1+j .. s0+3+j]``, so ``horizon`` steps need ``a[s0-1 .. s0+horizon+2]`` (horizon+4
    slots) and frames ``f[s0 .. s0+3+horizon]`` (horizon+4 frames).
    """
    return (s0 >= 1
            and s0 + 4 + horizon <= n_frames
            and s0 + horizon + 3 <= n_acts)


def choose_media_contexts(cfg, root, horizon, split="test"):
    """Deterministically pick the media clips: ``[{"name", "s0", ...}, ...]``.

    The policy never depends on ``step``, so every checkpoint of a run rolls out the same frames
    with the same GT actions and the videos stay comparable over time (only the sampler noise is
    step-seeded). Test runs are considered in sorted name order and the first
    ``cfg.media_contexts`` runs with a usable window are taken.

    * ``media_start_mode="start"`` (default): the earliest in-range start, i.e. the beginning of
      the run (``s0 == 1`` for any run at least ``horizon + 5`` frames long). Mixed (ambiguous)
      action slots are tolerated by default: a 3 s rollout needs ``horizon + 4`` consecutive
      slots, only ~80/109 test runs have such a block unmixed and the median first unmixed start
      is ~200 frames, which would defeat start-of-run. The number of mixed slots inside the
      chosen window is recorded as ``mixed_slots`` so the compromise is auditable.
    * ``media_mixed="require-unmixed"``: optional strict fail-closed filter -- the lowest ``s0``
      whose whole window is unmixed (the old rule).
    * ``media_start_mode="random"`` (debug only): fixed-seed shuffle + fixed-seed draw among the
      eligible starts, so it is still identical across checkpoints.
    """
    mode = str(getattr(cfg, "media_start_mode", "start") or "start")
    mixed_mode = str(getattr(cfg, "media_mixed", "allow") or "allow")
    if mode not in ("start", "random"):
        raise SystemExit("media_start_mode must be 'start' or 'random', got %r" % (mode,))
    if mixed_mode not in ("allow", "require-unmixed"):
        raise SystemExit("media_mixed must be 'allow' or 'require-unmixed', got %r"
                         % (mixed_mode,))
    rng = np.random.default_rng(MEDIA_RANDOM_SEED)   # fixed: never seeded with ``step``
    man = json.loads((root / "manifest.json").read_text())
    # dashboard media draws ONLY from the reserved preview cohort, never the quantitative test set
    cohorts = root / "cohorts.json"
    names = []
    if split == "test" and cohorts.is_file():
        names = list(json.loads(cohorts.read_text()).get("preview") or [])
    if not names:
        names = sorted(e["name"] for e in man["levels"] if e["split"] == split)
    if mode == "random":
        rng.shuffle(names)
    picked = []
    for name in names:
        if len(picked) >= int(cfg.media_contexts):
            break
        try:
            fr = np.load(root / "shards" / split / f"{name}.npy", mmap_mode="r")
            ac = np.load(root / "actions" / split / f"{name}.npy")
            mx = np.load(root / "mixed" / split / f"{name}.npy")
        except FileNotFoundError:
            continue
        n_frames, n_acts = int(len(fr)), int(len(ac))
        if len(mx) != n_acts:
            continue                                  # misaligned masks: fail closed
        # Slot window read by the rollout is a[s0-1 .. s0+horizon+2] (horizon+4 slots).
        ok = [s0 for s0 in range(1, n_frames)
              if _media_bounds_ok(s0, horizon, n_frames, n_acts)
              and (mixed_mode == "allow" or not mx[s0 - 1:s0 + horizon + 3].any())]
        if not ok:
            continue
        s0 = int(ok[0]) if mode == "start" else int(ok[int(rng.integers(len(ok)))])
        picked.append({
            "name": name, "s0": s0, "horizon": int(horizon),
            "frames": n_frames, "actions": n_acts,
            "mixed_slots": int(mx[s0 - 1:s0 + horizon + 3].sum()),
            "mixed_mode": mixed_mode,
            "slot_range": [s0 - 1, s0 + horizon + 2],
            "frame_range": [s0, s0 + 3 + horizon],
        })
    return picked


def write_media(model, sampler, test_ds, out, step, dev, cfg):
    """GT-action 3 s rollouts + GT|model comparison + 0.75 s GT|MODEL loop + PNG grid into ``<out>/samples``.

    The clip/start policy is checkpoint-independent (:func:`choose_media_contexts`) so every
    checkpoint rolls out the same frames with the same GT actions; the chosen contexts are
    recorded in ``samples/media_manifest.json`` for audit. Only the sampler noise is step-seeded
    (``90000 + step + j + 17 * ctx``), which keeps successive samples from looking frozen.
    """
    _base = Path(cfg.data_root) if cfg.data_root else Path(os.environ.get("GAMEWM_ROOT", Path.cwd()))
    root = _base / "data" / "supertux_l1_96_16"
    was_training = model.training
    model.eval()
    horizon = int(cfg.media_horizon)
    contexts = choose_media_contexts(cfg, root, horizon)
    smp = Path(out) / "samples"
    smp.mkdir(parents=True, exist_ok=True)
    manifest = {
        "policy": {
            "start_mode": str(cfg.media_start_mode),
            "mixed": str(cfg.media_mixed),
            "horizon": horizon,
            "contexts": int(cfg.media_contexts),
            "run_order": "sorted(test run names)",
            "noise": {"base": 90000, "formula": "base + step + j + 17 * ctx"},
        },
        "step": int(step),
        "contexts": [],
    }
    for ctx, sel in enumerate(contexts):
        name, s0 = sel["name"], int(sel["s0"])
        fr = np.load(root / "shards" / "test" / f"{name}.npy")
        ac = np.load(root / "actions" / "test" / f"{name}.npy")
        # Five-slot action alignment (gamewm.models.edm96.sample_next_frame): context
        # obs = frames[s0:s0+4] (f[s0..s0+3]) was produced by a[s0-1..s0+2] and generating
        # f[s0+4] takes the outgoing a[s0+3], so the adapter needs a[s0-1..s0+3] -- 5 slots.
        # Step j therefore slices slots_all[j:j+5] out of a[s0-1 .. s0+horizon+2].
        frames = torch.from_numpy(np.ascontiguousarray(fr[s0:s0 + 4 + horizon]))
        frames = frames.float().permute(0, 3, 1, 2) / 127.5 - 1
        slots_all = np.asarray(ac[s0 - 1:s0 - 1 + horizon + 4], dtype=np.int64)
        if slots_all.shape[0] != horizon + 4:
            raise RuntimeError("media action slots misaligned for %s s0=%d: %s"
                               % (name, s0, slots_all.shape))
        obs = frames[:4].unsqueeze(0).to(dev)
        gen = []
        for j in range(horizon):
            act = torch.from_numpy(np.ascontiguousarray(slots_all[j:j + 5]))[None].long().to(dev)
            nxt = edm96.sample_next_frame(model, sampler, obs, act,
                                          noise_seed=90000 + int(step) + j + 17 * ctx)
            gen.append(nxt)
            obs = torch.cat([obs[:, 1:], nxt[:, None]], dim=1)
        gen = torch.stack(gen, dim=1)
        # Generated frame j is compared to GT frame frames[s0+4+j] (frame indexing unchanged by
        # the slot fix). GT tiles are the original capture frames: no uint8 -> float -> uint8
        # round trip, so the dashboard GT is pixel-exact.
        g = [np.asarray(fr[s0 + 4 + j]) for j in range(horizon)]
        m = _rgb_frames(gen[0])
        comp = []
        for a, c in zip(g, m):
            pair = np.concatenate([a, c], axis=1)
            pair = cv2.copyMakeBorder(pair, 12, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
            cv2.putText(pair, "GT", (2, 9), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
            cv2.putText(pair, "MODEL", (a.shape[1] + 2, 9), cv2.FONT_HERSHEY_SIMPLEX,
                        0.3, (255, 255, 255), 1)
            comp.append(pair)
        files = {
            "compare": "compare_step%07d_ctx%d_3s.mp4" % (step, ctx),
            "long": "long_%07d_ctx%d_3s.mp4" % (step, ctx),
            "grid": "step%07d_ctx%d_3s_grid.png" % (step, ctx),
            "gt": "gt_%07d_ctx%d_3s.mp4" % (step, ctx),
            "short": None,
            "short_model": None,
        }
        _write_video(comp, smp / files["compare"])
        _write_video(m, smp / files["long"])
        _write_video(g, smp / files["gt"])
        n_short = min(12, horizon)
        files["short"] = "short_%07d_ctx%d_%df.mp4" % (step, ctx, n_short)
        write_short_clip(smp / files["compare"], smp / files["short"], n_frames=n_short)
        files["short_model"] = "short_model_%07d_ctx%d_%df.mp4" % (step, ctx, n_short)
        write_short_clip(smp / files["long"], smp / files["short_model"], n_frames=n_short)
        idxs = [0, horizon // 3, 2 * horizon // 3, horizon - 1]
        grid = np.concatenate([np.concatenate([g[i], m[i]], axis=1) for i in idxs], axis=0)
        grid = cv2.resize(grid, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(smp / files["grid"]), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        if ctx == 0:
            # legacy canonical names the dashboard's older panels look for; keeping both makes a
            # run of any vintage show up identically in the samples / videos panels
            import shutil as _sh
            _sh.copyfile(smp / files["grid"], smp / ("step_%07d_s0.png" % step))
            _sh.copyfile(smp / files["compare"], smp / ("step_%07d_s0.mp4" % step))
        manifest["contexts"].append(dict(sel, ctx=ctx, files=files))
        print("[edm96] media ctx%d run=%s s0=%d frames=%d mixed_slots=%d slot_range=%d..%d"
              % (ctx, name, s0, sel["frames"], sel["mixed_slots"],
                 sel["slot_range"][0], sel["slot_range"][1]), flush=True)
    # ground-truth TRAINING-data clips: what the model is actually trained on (no model calls)
    train_files = []
    for i, sel in enumerate(choose_media_contexts(cfg, root, horizon, split="train")):
        fr = np.load(root / "shards" / "train" / (sel["name"] + ".npy"))
        s0 = int(sel["s0"])
        tr_frames = [np.asarray(fr[s0 + 4 + j]) for j in range(horizon)]
        fn = "train_gt_%07d_ctx%d_3s.mp4" % (step, i)
        _write_video(tr_frames, smp / fn)
        train_files.append({"name": sel["name"], "s0": s0, "file": fn})
    manifest["train_contexts"] = train_files
    (smp / "media_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    if contexts:
        print("[edm96] media step %d -> %s (%d contexts, %d frames)"
              % (step, smp, len(contexts), horizon), flush=True)
    else:
        print("[edm96] media skipped at step %d (no eligible test clip)" % step, flush=True)
    model.train(was_training)


# ---------------------------------------------------------------------------- checkpoints

def _cpu_state(state):
    return {k: (v.detach().to("cpu").clone() if torch.is_tensor(v) else v)
            for k, v in state.items()}


def atomic_save(payload, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save_checkpoint(path: Path, *, step, model, ema, opt, scaler, cfg, rng, gen_rng,
                    torch_gen, phase, amp_label, val_stats=None):
    payload = {
        "format": "edm96-v1",
        "step": int(step),
        "phase": str(phase),
        "config": config_doc(cfg),
        "train_config": asdict(cfg),
        "model": _cpu_state(model.state_dict()),
        "ema": _cpu_state(ema),
        "optimizer": opt.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "amp": amp_label,
        "rng": {
            "numpy": rng.bit_generator.state,
            "gen": gen_rng.bit_generator.state,
            "torch": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "torch_gen": torch_gen.get_state(),
        },
        "val": val_stats,
        "torch_version": torch.__version__,
    }
    atomic_save(payload, path)


def lr_at(step, base_lr, warmup, total, min_frac):
    """Linear warmup then cosine decay to ``min_frac * base_lr``.

    Without this an aggressive warm-start rate degrades the renderer for thousands of steps: the
    world-coverage stage measured -0.11 dB in 2.5k steps at 2e-4 with no warmup.
    """
    step = max(int(step), 1)
    warmup = max(int(warmup), 0)
    total = max(int(total), step)
    min_frac = float(min_frac)
    if min_frac >= 1.0 and warmup <= 0:
        return float(base_lr)
    if warmup > 0 and step <= warmup:
        return float(base_lr) * (step / float(warmup))
    span = max(total - warmup, 1)
    prog = min(max((step - warmup) / float(span), 0.0), 1.0)
    import math as _m
    return float(base_lr) * (min_frac + (1.0 - min_frac) * 0.5 * (1.0 + _m.cos(_m.pi * prog)))


def load_checkpoint(path: Path, dev):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise SystemExit("not an edm96 checkpoint (missing 'model'): %s" % path)
    return ckpt


def restore_rng(ckpt, rng, gen_rng, torch_gen, dev):
    st = ckpt.get("rng") or {}
    if "numpy" in st:
        rng.bit_generator.state = st["numpy"]
    if "gen" in st:
        gen_rng.bit_generator.state = st["gen"]
    if "torch" in st:
        torch.set_rng_state(st["torch"])
    if dev.type == "cuda" and st.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(st["torch_cuda"])
    if torch_gen is not None and st.get("torch_gen") is not None:
        torch_gen.set_state(st["torch_gen"])


def _ema_update(ema, model, decay):
    with torch.no_grad():
        for k, v in model.state_dict().items():
            e = ema[k]
            if torch.is_tensor(v) and v.dtype.is_floating_point:
                e.mul_(decay).add_(v.detach(), alpha=1.0 - decay)
            else:
                ema[k] = v.detach().clone() if torch.is_tensor(v) else v


def _ema_on_device(model):
    """EMA shadow weights live on the training device (CPU-copied only when checkpointing)."""
    return {k: (v.detach().clone() if torch.is_tensor(v) else v)
            for k, v in model.state_dict().items()}


# ---------------------------------------------------------------------------- logging
class CsvWriters:
    @staticmethod
    def _header_matches(path: Path, cols) -> bool:
        try:
            with open(path, newline="") as f:
                head = next(csv.reader(f), None)
        except OSError:
            return False
        return head == list(cols)

    def __init__(self, out: Path, append: bool):
        self.out = out
        self.log_path = out / "log.csv"
        self.met_path = out / "metrics.csv"
        append_log, append_met = append, append
        if append:
            # a changed column set must not be appended under the old header: rotate the old file
            append_log = self._header_matches(self.log_path, LOG_COLS)
            append_met = self._header_matches(self.met_path, MET_COLS)
            stamp = time.strftime("%Y%m%dT%H%M%S")
            for path, ok in ((self.log_path, append_log), (self.met_path, append_met)):
                if not ok and path.is_file():
                    path.rename(out / (path.stem + ".pre-" + stamp + ".csv"))
        self.log_f = open(self.log_path, "a" if append_log else "w", newline="")
        self.met_f = open(self.met_path, "a" if append_met else "w", newline="")
        self.log_w = csv.writer(self.log_f)
        self.met_w = csv.writer(self.met_f)
        if not append_log:
            self.log_w.writerow(LOG_COLS)
            self.log_f.flush()
        if not append_met:
            self.met_w.writerow(MET_COLS)
            self.met_f.flush()

    def log(self, row):
        self.log_w.writerow(row)
        self.log_f.flush()

    def metric(self, row):
        self.met_w.writerow(row)
        self.met_f.flush()

    def close(self):
        for f in (self.log_f, self.met_f):
            try:
                f.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------- training
def train(cfg: TrainConfig):
    if cfg.smoke:
        apply_smoke_defaults(cfg)
    if cfg.steps < 1:
        raise SystemExit("--steps must be >= 1")
    if cfg.media_start_mode not in ("start", "random"):
        raise SystemExit("media_start_mode must be 'start' or 'random', got %r"
                         % (cfg.media_start_mode,))
    if cfg.media_mixed not in ("allow", "require-unmixed"):
        raise SystemExit("media_mixed must be 'allow' or 'require-unmixed', got %r"
                         % (cfg.media_mixed,))
    dev = resolve_device(cfg)
    amp_dtype, scaler, amp_label = resolve_amp(cfg, dev)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    boundary = cfg.phase_boundary

    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed) & 0xFFFFFFFF)
    rng = np.random.default_rng(int(cfg.seed))
    gen_rng = np.random.default_rng(int(cfg.seed) + 2026)
    torch_gen = torch.Generator(device="cpu")
    torch_gen.manual_seed(int(cfg.seed) + 13)

    train_ds, val_ds = build_data(cfg)
    test_ds = Native96("test", "train", root=cfg.data_root)
    ds_stats = train_ds.stats()
    print("[edm96] device=%s amp=%s out=%s" % (dev, amp_label, out), flush=True)
    print("[edm96] train pools=%s valid=%s mixed=%s" % (
        ds_stats["pool_size"], "%.3f" % ds_stats["valid_fraction"],
        "%.3f" % ds_stats["mixed_fraction"]), flush=True)
    print("[edm96] steps=%d boundary=%d batch=%dx%d eff=%d gen=%dx%d" % (
        cfg.steps, boundary, cfg.micro_batch, cfg.grad_accum, cfg.batch_size,
        cfg.gen_micro_batch, cfg.gen_grad_accum), flush=True)

    model = FiveSlotDenoiser(edm96.make_denoiser_config()).to(dev)
    model.setup_training(edm96.make_sigma_training_config({
        "loc": cfg.sigma_loc, "scale": cfg.sigma_scale,
        "sigma_min": cfg.sigma_min, "sigma_max": cfg.sigma_max}))
    n_params = sum(p.numel() for p in model.parameters())
    print("[edm96] params=%.3fM" % (n_params / 1e6), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    ema = _ema_on_device(model)
    eval_model = FiveSlotDenoiser(edm96.make_denoiser_config()).to(dev)
    eval_model.setup_training(edm96.make_sigma_training_config({
        "loc": cfg.sigma_loc, "scale": cfg.sigma_scale,
        "sigma_min": cfg.sigma_min, "sigma_max": cfg.sigma_max}))
    eval_model.eval()
    sampler = edm96.build_sampler(model, steps=cfg.sampler_steps)
    media_sampler = edm96.build_sampler(eval_model, steps=cfg.sampler_steps)
    val_batch = make_val_batch(val_ds, cfg, dev)
    test_batch = make_val_batch(test_ds, cfg, dev, val=False)

    (out / "config.yaml").write_text(yaml.safe_dump(config_doc(cfg), sort_keys=False))

    start_step = 0
    append_csv = False
    if cfg.resume:
        ckpt_path = (out / "last.pt") if str(cfg.resume) in ("last", "") else Path(cfg.resume)
        if not ckpt_path.is_file():
            raise SystemExit("resume checkpoint not found: %s" % ckpt_path)
        ckpt = load_checkpoint(ckpt_path, dev)
        want_doc = config_doc(cfg)
        got_doc = ckpt.get("config") or {}
        want_model = want_doc["model"]
        got_model = got_doc.get("model")
        if got_model is not None and got_model != want_model:
            raise SystemExit("checkpoint/config mismatch: model config differs from %s" % ckpt_path)
        if got_doc and not getattr(cfg, "resume_allow_config_change", False):
            changed = _resume_config_diff(want_doc, got_doc)
            if changed:
                raise SystemExit(
                    "resume refused: %s was trained with a different dataset/schedule (%s); "
                    "training must continue on the same frozen data + schedule. Pass "
                    "--allow-config-change only for a deliberate new experiment."
                    % (ckpt_path, ", ".join(changed)))
        model.load_state_dict(ckpt["model"])
        ema = ({k: v.to(dev) for k, v in ckpt["ema"].items()} if ckpt.get("ema")
               else _ema_on_device(model))
        if ckpt.get("optimizer"):
            opt.load_state_dict(ckpt["optimizer"])
        if scaler is not None and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        restore_rng(ckpt, rng, gen_rng, torch_gen, dev)
        start_step = int(ckpt.get("step", 0))
        eval_model.load_state_dict(ema)
        append_csv = (out / "log.csv").is_file() and start_step > 0
        print("[edm96] resumed %s at step %d" % (ckpt_path, start_step), flush=True)
    elif cfg.init_from:
        # Warm start for a deliberate new stage (e.g. action fine-tune): weights (model + EMA)
        # come from an earlier run, but the optimizer, RNGs, step counter and schedule are new.
        ckpt_path = Path(str(cfg.init_from))
        if not ckpt_path.is_file():
            raise SystemExit("init checkpoint not found: %s" % ckpt_path)
        ckpt = load_checkpoint(ckpt_path, dev)
        want_model = config_doc(cfg)["model"]
        got_model = (ckpt.get("config") or {}).get("model")
        if got_model is not None and got_model != want_model:
            raise SystemExit("init checkpoint/config mismatch: model differs from %s" % ckpt_path)
        model.load_state_dict(ckpt["model"])
        ema = ({k: v.to(dev) for k, v in ckpt["ema"].items()} if ckpt.get("ema")
               else _ema_on_device(model))
        eval_model.load_state_dict(ema)
        start_step = 0
        append_csv = False
        print("[edm96] warm start from %s (weights only, step reset to 0)" % ckpt_path, flush=True)
    writers = CsvWriters(out, append=append_csv)
    model.train()

    t_train0 = time.time()
    loss_ema = None
    log_t0 = time.time()
    log_count = 0
    run_loss = 0.0
    run_count = 0
    last_sigma_h = 0.0
    last_seq_len = 0
    last_branch = "ordinary"
    last_gen_k = 0
    final_val = None
    try:
        for step in range(start_step + 1, int(cfg.steps) + 1):
            _lr = lr_at(step, cfg.lr, getattr(cfg, "lr_warmup_steps", 0), cfg.steps,
                        getattr(cfg, "lr_min_frac", 1.0))
            for _pg in opt.param_groups:
                _pg["lr"] = _lr
            opt.zero_grad(set_to_none=True)
            phase = "ordinary" if step <= boundary else "generated"
            if cfg.force_branch and cfg.smoke and phase == "generated":
                branch = cfg.force_branch
            elif phase == "ordinary":
                branch = "ordinary"
            else:
                branch = "generated" if gen_rng.random() < float(cfg.gen_frac) else "ordinary"
            t_step = time.time()
            if branch == "generated":
                k = int(gen_rng.integers(int(cfg.gen_k_min), int(cfg.gen_k_max) + 1))
                for _micro in range(int(cfg.gen_grad_accum)):
                    mb = generated_micro_batch(train_ds, cfg, sampler, model, rng, gen_rng,
                                               dev, k=k)
                    with autocast_ctx(dev, amp_dtype):
                        loss = model.loss_and_logs(mb["obs_seq"], mb["act"], mb["mask"],
                                                   mb["sigma_hist"])
                    scaled = loss / int(cfg.gen_grad_accum)
                    if scaler is not None:
                        scaler.scale(scaled).backward()
                    else:
                        scaled.backward()
                    run_loss += float(loss.item())
                    run_count += 1
                    last_sigma_h = 0.0
                    last_seq_len = 5
                    last_branch = "generated"
                    last_gen_k = int(k)
            else:
                for _micro in range(int(cfg.grad_accum)):
                    mb = ordinary_micro_batch(train_ds, cfg, rng, torch_gen, dev)
                    with autocast_ctx(dev, amp_dtype):
                        loss = model.loss_and_logs(mb["obs_seq"], mb["act"], mb["mask"],
                                                   mb["sigma_hist"])
                    scaled = loss / int(cfg.grad_accum)
                    if scaler is not None:
                        scaler.scale(scaled).backward()
                    else:
                        scaled.backward()
                    run_loss += float(loss.item())
                    run_count += 1
                    last_sigma_h = mb["sigma_h_mean"]
                    last_seq_len = mb["seq_len"]
                    last_branch = mb["branch"]
                    last_gen_k = 0
            if scaler is not None:
                scaler.unscale_(opt)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.clip))
            if scaler is not None:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            _ema_update(ema, model, float(cfg.ema_decay))
            dt = time.time() - t_step
            log_count += 1

            if step % int(cfg.log_every) == 0 or step == int(cfg.steps):
                loss_avg = run_loss / max(1, run_count)
                loss_ema = loss_avg if loss_ema is None else (
                    float(cfg.ema_decay) * loss_ema + (1 - float(cfg.ema_decay)) * loss_avg)
                n_logged = log_count
                s_per_step = (time.time() - log_t0) / max(1, n_logged)
                gpu_mem = 0.0
                if dev.type == "cuda":
                    gpu_mem = torch.cuda.max_memory_allocated() / 1e6
                writers.log([step, "%.6f" % loss_avg, "%.6g" % _lr, "%.4f" % s_per_step,
                             "%.3f" % float(grad_norm), "%.1f" % gpu_mem, "%.6f" % loss_ema,
                             phase, last_branch, last_seq_len, "%.5f" % last_sigma_h,
                             last_gen_k or ""])
                try:
                    (out / "runtime.json").write_text(json.dumps({
                        "step": int(step), "ts": time.time(), "s_per_step": s_per_step,
                        "mem_used_mb": int(gpu_mem),
                        "mem_reserved_mb": int(torch.cuda.max_memory_reserved() / 1e6)
                        if dev.type == "cuda" else 0,
                        "phase": phase, "branch": last_branch, "loss": loss_avg,
                        "total_steps": int(cfg.steps)}))
                except Exception:
                    pass
                _mix = getattr(train_ds, "last_strata_mix", None)
                _mix_s = ("" if _mix is None else
                          " mix(jump/noop/left/right)=%s" % "/".join(str(int(x)) for x in _mix))
                print("[edm96] step %6d/%d loss %.5f ema %.5f %s/%s seq=%d sig_h=%.4f "
                      "gn=%.2f %.3fs/step%s" % (step, cfg.steps, loss_avg, loss_ema, phase,
                                               last_branch, last_seq_len, last_sigma_h,
                                               float(grad_norm), s_per_step, _mix_s), flush=True)
                run_loss = 0.0
                run_count = 0
                log_t0 = time.time()
                log_count = 0

            if not cfg.probe and (step % int(cfg.val_every) == 0 or step == int(cfg.steps)):
                vs = evaluate(eval_model, ema, val_batch, cfg, dev, amp_dtype)
                ts = evaluate(eval_model, ema, test_batch, cfg, dev, amp_dtype)
                final_val = vs
                def _fmt(x):
                    return "" if x is None else "%.3f" % x
                h = vs["val_h"] + [None] * (4 - len(vs["val_h"]))
                th = ts["val_h"] + [None] * (4 - len(ts["val_h"]))
                _n_cf = min(16, int(val_batch["obs"].shape[0]))
                pr = (probe_action_respect(eval_model, media_sampler,
                                           val_batch["obs"][:_n_cf], val_batch["act"][:_n_cf],
                                           cfg, dev, gt_next=val_batch["targets"][:_n_cf, 0])
                      if getattr(cfg, "action_probe", True) else {})
                if getattr(cfg, "action_probe", True) and dev.type == "cuda":
                    # the probe allocates odd-shaped rollout tensors; release the cached blocks so
                    # the training allocator does not fragment and slow every later step
                    torch.cuda.empty_cache()
                writers.metric([step, "%.6f" % vs["val_loss"], "%.3f" % vs["val_psnr"],
                                "%.6f" % ts["val_loss"], "%.3f" % ts["val_psnr"],
                                _fmt(h[0]), _fmt(h[1]), _fmt(h[2]), _fmt(h[3]),
                                _fmt(th[0]), _fmt(th[1]), _fmt(th[2]), _fmt(th[3]),
                                vs["eval_steps"], "", "", "",
                                "%.3f" % pr.get("act_dx_left_1s", 0.0),
                                "%.3f" % pr.get("act_dx_right_1s", 0.0),
                                "%.3f" % pr.get("act_jump_up_1s", 0.0),
                                "%.3f" % pr.get("act_noop_dx_1s", 0.0),
                                "%.3f" % pr.get("act_effect_1s", 0.0),
                                "%.3f" % pr.get("act_respect_1s", 0.0),
                                "%.0f" % pr.get("act_dir_ok_1s", 0.0),
                                "%.4f" % pr.get("act_pair_l1_1s", 0.0),
                                "%.3f" % pr.get("act_jump1_up_1s", 0.0),
                                "%.3f" % pr.get("act_jump_effect_1s", 0.0),
                                "%.3f" % pr.get("act_jump_respect_1s", 0.0),
                                "%.0f" % pr.get("act_jump_ok_1s", 0.0),
                                "%.3f" % pr.get("act_track_left_1s", 0.0),
                                "%.3f" % pr.get("act_track_right_1s", 0.0),
                                "%.3f" % pr.get("act_track_noop_1s", 0.0),
                                "%.3f" % pr.get("act_track_jump_1s", 0.0),
                                "%.3f" % pr.get("act_cf_psnr_correct", 0.0),
                                "%.3f" % pr.get("act_cf_psnr_best_other", 0.0),
                                "%.3f" % pr.get("act_cf_match", 0.0),
                                "%.0f" % pr.get("act_track_ok_1s", 0.0),
                                "%.2f" % pr.get("act_pan_gt_1s", 0.0),
                                "%.2f" % pr.get("act_pan_left_1s", 0.0),
                                "%.2f" % pr.get("act_pan_right_1s", 0.0),
                                "%.2f" % pr.get("act_pan_noop_1s", 0.0)])
                print("[edm96] val step %d loss %.5f psnr %.2f dB | test loss %.5f psnr %.2f dB"
                      " | act L/R respect %.2f dir_ok %d | jump respect %.2f ok %d"
                      " | cf_match %+.2f dB" %
                      (step, vs["val_loss"], vs["val_psnr"], ts["val_loss"], ts["val_psnr"],
                       pr.get("act_respect_1s", 0.0), int(pr.get("act_dir_ok_1s", 0.0)),
                       pr.get("act_jump_respect_1s", 0.0), int(pr.get("act_jump_ok_1s", 0.0)),
                       pr.get("act_cf_match", 0.0)),
                      flush=True)

            if (not cfg.probe and int(cfg.media_every) > 0
                    and step % int(cfg.media_every) == 0):
                phase_now = "ordinary" if step <= boundary else "generated"
                payload_args = dict(step=step, model=model, ema=ema, opt=opt, scaler=scaler,
                                    cfg=cfg, rng=rng, gen_rng=gen_rng, torch_gen=torch_gen,
                                    phase=phase_now, amp_label=amp_label, val_stats=final_val)
                save_checkpoint(out / "last.pt", **payload_args)
                write_media(eval_model, media_sampler, test_ds, out, step, dev, cfg)

            if not cfg.probe and (step % int(cfg.ckpt_every) == 0 or step == int(cfg.steps)):
                phase_now = "ordinary" if step <= boundary else "generated"
                payload_args = dict(step=step, model=model, ema=ema, opt=opt, scaler=scaler,
                                    cfg=cfg, rng=rng, gen_rng=gen_rng, torch_gen=torch_gen,
                                    phase=phase_now, amp_label=amp_label, val_stats=final_val)
                atomic_save_paths = []
                if step % int(cfg.ckpt_every) == 0:
                    atomic_save_paths.append(out / ("ckpt_%07d.pt" % step))
                if step == int(cfg.steps):
                    atomic_save_paths.append(out / "final.pt")
                for p in atomic_save_paths:
                    save_checkpoint(p, **payload_args)
                save_checkpoint(out / "last.pt", **payload_args)
                print("[edm96] checkpoint step %d -> %s" % (step, out / "last.pt"), flush=True)
                if int(cfg.keep_last) > 0:
                    periodics = sorted(out.glob("ckpt_*.pt"))
                    for p in periodics[:-int(cfg.keep_last)]:
                        try:
                            p.unlink()
                        except OSError:
                            pass
    finally:
        writers.close()
    dt_total = time.time() - t_train0
    steps_run = max(0, int(cfg.steps) - start_step)
    peak_alloc = peak_reserved = 0.0
    if dev.type == "cuda":
        peak_alloc = torch.cuda.max_memory_allocated() / 1e6
        peak_reserved = torch.cuda.max_memory_reserved() / 1e6
    summary = {
        "out": str(out), "steps": int(cfg.steps), "start_step": int(start_step),
        "steps_run": int(steps_run), "wall_s": dt_total,
        "mean_s_per_update": (dt_total / steps_run) if steps_run else 0.0,
        "peak_alloc_mb": peak_alloc, "peak_reserved_mb": peak_reserved,
        "device": str(dev), "amp": amp_label,
        "batch_size": int(cfg.batch_size), "val": final_val,
    }
    print("[edm96] done: %d steps in %.1fs (%.3fs/update), peak alloc %.0f MB / reserved %.0f MB"
          % (int(cfg.steps), dt_total, summary["mean_s_per_update"], peak_alloc,
             peak_reserved), flush=True)
    return summary


# ---------------------------------------------------------------------------- CLI
def parse_config_file(path):
    data = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(data, dict):
        raise SystemExit("--config must be a YAML mapping")
    flat = {}
    fields = {f.name for f in TrainConfig.__dataclass_fields__.values()}
    for k, v in data.items():
        if k in fields:
            flat[k] = v
        elif k == "train" and isinstance(v, dict):
            for kk, vv in v.items():
                if kk == "batch_size":
                    continue
                if kk in fields:
                    flat[kk] = vv
        elif k == "data" and isinstance(v, dict) and "root" in v:
            flat["data_root"] = v["root"]
    unknown = [k for k in flat if k not in fields]
    if unknown:
        raise SystemExit("unknown config keys: %s" % unknown)
    return flat


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None, help="optional flat/nested YAML config file")
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--micro-batch", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--lr-warmup-steps", type=int, default=0,
                    help="linear warmup from ~0 to --lr over this many steps (0 disables)")
    ap.add_argument("--mirror-prob", type=float, default=0.0,
                    help="probability of horizontally mirroring a training window and swapping "
                         "LEFT/RIGHT; the only way to train on full-quality leftward motion")
    ap.add_argument("--lr-min-frac", type=float, default=1.0,
                    help="cosine floor as a fraction of --lr (1.0 disables the schedule)")
    ap.add_argument("--phase-frac", type=float, default=None,
                    help="fraction of steps on the ordinary phase (default 0.8); the boundary is "
                         "round(phase_frac * steps)")
    ap.add_argument("--gen-frac", type=float, default=None,
                    help="share of post-boundary updates on the generated-history branch "
                         "(default 0.25; 0.0 = ordinary-only preliminary run)")
    ap.add_argument("--log-every", type=int, default=None)
    ap.add_argument("--ckpt-every", type=int, default=None)
    ap.add_argument("--val-every", type=int, default=None)
    ap.add_argument("--media-every", type=int, default=None,
                    help="write 3s GT|model rollout videos + PNG grids every N steps (default 500)")
    ap.add_argument("--media-horizon", type=int, default=None)
    ap.add_argument("--media-contexts", type=int, default=None)
    ap.add_argument("--media-start-mode", default=None, choices=["start", "random"],
                    help="media rollout start policy: 'start' = earliest in-range window, i.e. "
                         "the beginning of the run (default, comparable across checkpoints); "
                         "'random' = fixed-seed debug windows")
    ap.add_argument("--media-mixed", default=None, choices=["allow", "require-unmixed"],
                    help="media action-slot filter: 'allow' (default) keeps the start of the run "
                         "and records the mixed-slot count; 'require-unmixed' is the old strict "
                         "fail-closed filter")
    ap.add_argument("--pair-frac", type=float, default=None,
                    help="share of micro-batches drawn as complete four-branch groups")
    ap.add_argument("--feedback-frac", type=float, default=None,
                    help="share of 6-frame windows (1.0 = DIAMOND's num_autoregressive_steps=1 "
                         "on every batch)")
    ap.add_argument("--history-corrupt-prob", type=float, default=None,
                    help="share of windows whose 4 real history frames get sigma_h noise")
    ap.add_argument("--no-action-probe", action="store_true",
                    help="skip the counterfactual action probe at validation (isolate its cost)")
    ap.add_argument("--stratified-sample", action="store_true",
                    help="draw training batches from NOOP/LEFT/RIGHT/jump-onset strata instead of"
                         " uniform-over-windows (the pool is ~91%% RIGHT, which is why LEFT and"
                         " jump impulses are ignored)")
    ap.add_argument("--strata-weights", default=None,
                    help="comma list of 4 weights in order jump_onset,noop,left,right"
                         " (default 0.25 each)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None, choices=["cuda", "cpu"])
    ap.add_argument("--amp", default=None, choices=["auto", "bf16", "fp16", "none"])
    ap.add_argument("--resume", nargs="?", const="", default=None,
                    help="resume from <path> (bare flag: <out>/last.pt)")
    ap.add_argument("--init-from", default=None,
                    help="warm-start weights (model + EMA) from <path> without resuming the"
                         " optimizer/step/schedule; used for a deliberate new stage, e.g. the"
                         " action fine-tune on top of a render run")
    ap.add_argument("--allow-config-change", action="store_true",
                    help="allow --resume to continue with a changed dataset/schedule "
                         "(deliberate new experiment only)")
    ap.add_argument("--smoke", action="store_true",
                    help="3-step smoke run (micro 2 x 1) exercising both branches and all writers")
    ap.add_argument("--probe", action="store_true",
                    help="throughput/VRAM probe: --steps 300 default, ordinary updates only, "
                         "no checkpoints/validation; prints s/update + peak VRAM")
    args = ap.parse_args(argv)
    overrides = parse_config_file(args.config) if args.config else {}
    cli = {"out": args.out, "steps": args.steps, "micro_batch": args.micro_batch,
           "grad_accum": args.grad_accum, "lr": args.lr, "log_every": args.log_every,
           "ckpt_every": args.ckpt_every, "val_every": args.val_every, "seed": args.seed,
           "media_every": args.media_every, "media_horizon": args.media_horizon,
           "media_contexts": args.media_contexts,
           "media_start_mode": args.media_start_mode, "media_mixed": args.media_mixed,
           "device": args.device, "amp": args.amp, "gen_frac": args.gen_frac,
           "phase_frac": args.phase_frac,
           "init_from": args.init_from,
           "pair_frac": args.pair_frac,
           "feedback_frac": args.feedback_frac,
           "history_corrupt_prob": args.history_corrupt_prob,
           "mirror_prob": float(args.mirror_prob),
           "lr_warmup_steps": int(args.lr_warmup_steps),
           "lr_min_frac": float(args.lr_min_frac),
           "action_probe": (False if args.no_action_probe else None),
           "stratified_sample": (True if args.stratified_sample else None),
           "strata_weights": (tuple(float(x) for x in args.strata_weights.split(","))
                                if args.strata_weights else None)}
    cli = {k: v for k, v in cli.items() if v is not None}
    overrides.update(cli)
    cfg = TrainConfig(**overrides)
    if args.smoke:
        cfg.smoke = True
    if args.resume is not None:
        cfg.resume = args.resume if args.resume else "last"
    if args.allow_config_change:
        cfg.resume_allow_config_change = True
    if args.probe:
        cfg.probe = True
        if args.steps is None and cfg.steps == 120000:
            cfg.steps = 300
        cfg.gen_frac = 0.0            # ordinary-only: isolates the mainstream update cost
        if args.log_every is None and cfg.log_every == 25:
            cfg.log_every = 10
        if args.ckpt_every is None and cfg.ckpt_every == 5000:
            cfg.ckpt_every = 10 ** 9  # probe writes no checkpoints
        if args.val_every is None and cfg.val_every == 1500:
            cfg.val_every = 10 ** 9
    try:
        summary = train(cfg)
        if args.probe and isinstance(summary, dict):
            print("[probe] device=%s amp=%s batch=%dx%d eff=%d steps=%d "
                  "mean_s_per_update=%.4f wall=%.1fs peak_alloc=%.0fMB peak_reserved=%.0fMB"
                  % (summary["device"], summary["amp"], cfg.micro_batch, cfg.grad_accum,
                     cfg.batch_size, summary["steps_run"], summary["mean_s_per_update"],
                     summary["wall_s"], summary["peak_alloc_mb"],
                     summary["peak_reserved_mb"]), flush=True)
        return summary
    except KeyboardInterrupt:
        print("[edm96] interrupted (checkpoints kept)", flush=True)
        return {"interrupted": True}


if __name__ == "__main__":
    main()
