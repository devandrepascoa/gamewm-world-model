"""Measure the world displacement a rollout actually performs, by tracking a static landmark.

Why not track Tux: the dataset stores Tux's *world* position but no camera position, and the
sprite is ~8x10 px against repeating snow/water textures - every sprite detector we tried
(dark-blob, motion-compensated background subtraction, band phase correlation) either latched on
signs/blocks or aliased. A static landmark (sign, block, coin row) is large, high-contrast and
fixed in the world, so its image motion **is** the camera scroll, and camera scroll is the world
displacement of the action - the quantity the action gate measures.

Validated on ground truth: walk-right segments give a very consistent -2.3 px/frame landmark
shift; jump frames leave the landmark static (the camera does not follow vertically).

Public API::

    box = pick_landmark(context_frame)          # from a real GT context
    track = track_landmark(frames, box)         # per-frame (x, y, score)
    dx = world_dx(track)                        # cumulative world px (positive = right)

Calibrate on ground truth::

    GAMEWM_ROOT=<repo> python -m gamewm.scripts.edm96_track --calibrate
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np


def _gray(frame):
    a = np.asarray(frame)
    if a.ndim == 3:
        return cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2GRAY).astype(np.float32)
    return a.astype(np.float32)


def pick_landmark(frame):
    """Pick the largest high-contrast object in the sky band (sign / block).

    Returns ``(x, y, w, h)`` or ``None``. The water band is excluded because it is a repeating
    texture and would alias any correlation.
    """
    gr = _gray(frame)
    edges = cv2.Canny(cv2.convertScaleAbs(gr), 60, 140)
    n, _lab, st, _ce = cv2.connectedComponentsWithStats(edges, connectivity=8)
    best = None
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if y < 8 or y + h > 50:
            continue
        if w < 10 or h < 8 or w > 60:
            continue
        if best is None or area > best[0]:
            best = (area, int(x), int(y), int(w), int(h))
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]


def track_landmark(frames, box, search=None, min_score=0.35):
    """Follow the landmark through ``frames``. Returns ``[(x, y, score)]`` per frame."""
    x, y, w, h = box
    frames = list(frames)
    if search is None:
        # small window: per-frame scroll is 2-3 px, and a wide search jumps to look-alike
        # snow/coin patterns. A landmark near the edge scrolls out; measure() then rates the
        # tracked prefix instead of demanding the whole rollout.
        search = 20
    tmpl = _gray(frames[0])[y:y + h, x:x + w]
    if tmpl.size < 24:
        return []
    px, py = x, y
    out = [(px, py, 1.0)]
    for f in frames[1:]:
        gr = _gray(f)
        x0 = max(0, px - search); y0 = max(0, py - search)
        win = gr[y0:y0 + h + 2 * search, x0:x0 + w + 2 * search]
        if win.shape[0] < h or win.shape[1] < w:
            out.append((px, py, 0.0))
            continue
        res = cv2.matchTemplate(win, tmpl, cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(res)
        if mv >= min_score:
            px, py = x0 + ml[0], y0 + ml[1]
        out.append((int(px), int(py), float(mv)))
    return out


def world_dx(track):
    """Cumulative world displacement in pixels from the landmark track (positive = moved right)."""
    if not track:
        return np.zeros(0, dtype=np.float32)
    x0 = track[0][0]
    return np.asarray([-(x - x0) for x, _y, _s in track], dtype=np.float32)


def world_dy(track):
    """Cumulative vertical image offset (the camera does not follow jumps, so ~0 for jumps)."""
    if not track:
        return np.zeros(0, dtype=np.float32)
    y0 = track[0][1]
    return np.asarray([-(y - y0) for _x, y, _s in track], dtype=np.float32)


def measure(frames, box=None):
    """One-call measurement: box defaults to a landmark picked from ``frames[0]``."""
    frames = list(frames)
    if not frames:
        return {"ok": False}
    box = box or pick_landmark(frames[0])
    if box is None:
        return {"ok": False, "reason": "no landmark"}
    tr = track_landmark(frames, box)
    # Rate over the tracked prefix only: a landmark near the frame edge scrolls out of view.
    first_bad = next((i for i, t in enumerate(tr) if t[2] < 0.35), len(tr))
    tr_ok = tr[:first_bad] if first_bad >= 4 else tr
    good = [t for t in tr_ok if t[2] >= 0.35]
    if len(good) < 4:
        return {"ok": False, "reason": "landmark lost", "tracked": len(good)}
    dx = world_dx(tr_ok)
    return {"ok": True, "box": list(box), "dx_end": float(dx[-1]),
            "dx_per_frame": float(dx[-1] / max(1, len(dx) - 1)),
            "tracked": len(good), "frames": len(frames),
            "mean_score": float(np.mean([t[2] for t in good]))}


# --------------------------------------------------------------------------- calibration
def calibrate(root=None, max_right=12, max_left=8):
    root = Path(root or os.environ.get("GAMEWM_ROOT")
                or Path(__file__).resolve().parents[3])
    D = root / "data" / "supertux_l1_96_16"
    man = json.loads((D / "manifest.json").read_text())
    out = {"right": [], "left": [], "noop": []}
    wanted = {"right": max_right, "left": max_left, "noop": 6}
    for e in man["levels"]:
        if all(len(v) >= wanted[k] for k, v in out.items()):
            break
        split, n = e["split"], e["name"]
        try:
            fr = np.load(D / "shards" / split / (n + ".npy"))
            ac = np.load(D / "actions" / split / (n + ".npy")).astype(int)
        except Exception:
            continue
        h = ac >> 2
        jb = (ac >> 1) & 1
        conds = {
            "right": (h[1:] == 2) & (h[:-1] == 2) & (jb[1:] == 0),
            "left": (h[1:] == 1) & (h[:-1] == 1) & (jb[1:] == 0),
            "noop": (h[1:] == 0) & (h[:-1] == 0) & (jb[1:] == 0),
        }
        for label, cond in conds.items():
            if len(out[label]) >= wanted[label]:
                continue
            idx = np.flatnonzero(cond)
            if len(idx) < 24:
                continue
            k = int(idx[len(idx) // 2])
            if k + 14 >= len(fr):
                continue
            m = measure(fr[k:k + 14])
            if m.get("ok"):
                out[label].append(round(m["dx_per_frame"], 2))
    summary = {k: {"n": len(v), "median": float(np.median(v)) if v else None, "values": v}
               for k, v in out.items()}
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--root", default=None)
    args = ap.parse_args(argv)
    if args.calibrate:
        print(json.dumps(calibrate(args.root), indent=1))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
