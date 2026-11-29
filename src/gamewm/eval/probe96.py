"""Copy-vs-motion probe (goal v6 instrumentation #3).

A model can pass a pan metric while destroying the scene: after the reversal fix we measured a clip
panning +2.97 px/frame with its content at PSNR 11.3 dB against the start frame. So pan alone cannot
gate the run. This probe scores, on the same clip and the same time band:

    pan_model / pan_gt      signed camera pan over generated vs ground-truth continuation
    mse_model_gt            free-running output against the MATCHED ground truth
    mse_copy_gt             last-context-frame repeated (the trivial "copy" baseline)
    boundary_excess         |gradient| at 8-pixel patch boundaries vs interior (seam detector)
    success                 pan within tolerance of GT AND beating the copy baseline

Used every N updates by dit96_train; results go to probe.csv.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch


def mean_pan(frames):
    """Signed horizontal camera pan, px/frame, by phase correlation."""
    import cv2
    out = []
    for i in range(len(frames) - 1):
        a = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY).astype(np.float32)
        b = cv2.cvtColor(frames[i + 1], cv2.COLOR_RGB2GRAY).astype(np.float32)
        try:
            (dx, _dy), _r = cv2.phaseCorrelate(a, b)
            out.append(float(dx))
        except cv2.error:
            pass
    return float(np.mean(out)) if out else 0.0


def boundary_excess(frames, patch=8):
    """Mean |dI| across patch borders divided by mean |dI| inside patches. 1.0 = no seams."""
    import cv2
    b, ins = [], []
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)
        dx = np.abs(np.diff(g, axis=1))
        cols = np.arange(dx.shape[1])
        on = (cols % patch) == (patch - 1)
        b.append(dx[:, on].mean()); ins.append(dx[:, ~on].mean())
    mb = float(np.mean(b)); mi = float(np.mean(ins))
    return 1.0 if mi <= 1e-6 else mb / mi


def find_clip(frames, acts, kind, steps):
    """Locate a seed window: kind='stand_right' (standing, then hold RIGHT) or 'reversal'."""
    d = acts // 4
    n = len(d)
    if kind == "stand_right":
        for i in range(20, n - steps - 6):
            if (d[i - 5:i + 1] == 0).all() and (d[i + 1:i + 4] == 2).any():
                return i, 9            # RIGHT (+ACT when present)
    else:
        for i in range(20, n - steps - 6):
            if (d[i - 5:i + 1] == 2).all() and (d[i + 1:i + 4] == 1).any():
                return i, 4            # LEFT
    return None, None


def collect(root, kind, steps, limit=2):
    root = Path(root)
    out = []
    for split in ("train", "test"):
        adir, sdir = root / "actions" / split, root / "shards" / split
        if not adir.is_dir():
            continue
        for f in sorted(sdir.glob("*.npy")):
            if len(out) >= limit:
                break
            frames = np.load(f)
            acts = np.load(adir / f.name)
            raw = np.concatenate([acts[:1], acts[:-1]])
            i, cmd = find_clip(frames, raw, kind, steps)
            if i is None or i + 4 + steps >= len(frames):
                continue
            out.append({"name": f.stem, "kind": kind, "ctx": frames[i - 3:i + 1],
                        "gt": frames[i + 1:i + 1 + steps], "act": int(cmd),
                        "hist": [int(raw[i - 4 + j]) for j in range(4)]})
    return out


@torch.no_grad()
def probe(net, clips, steps=32, pan_tol=0.6):
    rows = []
    for c in clips:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        obs = torch.from_numpy(c["ctx"].astype(np.float32) / 127.5 - 1.0).permute(0, 3, 1, 2)[None].to(dev)
        hist = list(c["hist"])
        seq = []
        for k in range(steps):
            slots = torch.tensor([hist[-4:] + [c["act"]]], dtype=torch.long, device=dev)
            nxt = net.next(obs, slots, noise_seed=9000 + k)
            u8 = ((nxt.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
            seq.append(u8[0].permute(1, 2, 0).cpu().numpy())
            hist.append(c["act"])
            obs = torch.cat([obs[:, 1:], nxt[:, None]], dim=1)
        gen = np.stack(seq)
        gt = c["gt"]
        pan_m = mean_pan(gen); pan_g = mean_pan(gt)
        mse_model = float(np.mean((gen.astype(np.float32) - gt.astype(np.float32)) ** 2))
        copy = np.repeat(c["ctx"][-1:], len(gt), axis=0)
        mse_copy = float(np.mean((copy.astype(np.float32) - gt.astype(np.float32)) ** 2))
        rows.append({"name": c["name"], "kind": c["kind"], "pan_model": pan_m, "pan_gt": pan_g,
                     "pan_err": pan_m - pan_g, "mse_model": mse_model, "mse_copy": mse_copy,
                     "boundary_excess": boundary_excess(gen),
                     "success": int(abs(pan_m - pan_g) <= pan_tol and mse_model < mse_copy)})
    return rows


def summary(rows):
    if not rows:
        return {}
    a = np.array([[r["pan_err"], r["pan_model"], r["pan_gt"], r["mse_model"], r["mse_copy"],
                   r["boundary_excess"], r["success"]] for r in rows], dtype=float)
    return {"n": len(rows),
            "pan_err_med": float(np.median(a[:, 0])),
            "pan_model_med": float(np.median(a[:, 1])),
            "pan_gt_med": float(np.median(a[:, 2])),
            "mse_model_med": float(np.median(a[:, 3])),
            "mse_copy_med": float(np.median(a[:, 4])),
            "boundary_med": float(np.median(a[:, 5])),
            "success_rate": float(a[:, 6].mean())}
