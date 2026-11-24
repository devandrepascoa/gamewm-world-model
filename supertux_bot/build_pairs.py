"""Counterfactual paired-branch dataset builder, anchored on the engine's own mask log.

Data model per recorded branch (``runs_pairs_v*/<seed>_<branch>/``):
  frames.npy        (T, 64, 96, 3) uint8
  capture_ticks.txt one line per frame: "<engine_frame> <applied_mask>"
  actions.csv       bot telemetry, one row per logical frame
  frame_times.npy   monotonic capture time per frame

The engine writes the mask it is applying when it captures each frame, so the intervention is
*observed*, not inferred: the first run of frames whose captured mask is the branch's key. The
four branches of a seed are then sliced from their own key start, so the stored arrays are aligned
by construction and the supervised action slots are exactly what the engine applied.

Output follows the native96 contract: shards/actions/states/valid/mixed/valid_val + manifest with
counts + groups.json, published atomically into a fresh root.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

BRANCHES = ("left", "right", "jump", "noop")
MASK_BY_BRANCH = {"left": 1, "right": 2, "jump": 4, "noop": 0}
ACT_BY_BRANCH = {"left": 4, "right": 8, "jump": 2, "noop": 0}   # 12-id space
CONTEXT = 4
MIN_HORIZON = 24
RUN_FRAMES = 6            # the key must persist this many captured frames
CTX_TOL = 6.0


def load_run(d: Path):
    """(frames, times, rows, cap_mask) or None."""
    npy = d / "frames.npy"
    tl = d / "capture_ticks.txt"
    if not npy.is_file() or not tl.is_file() or not (d / "actions.csv").is_file():
        return None
    fr = np.load(npy)
    if len(fr) < 8:
        return None
    parts = [ln.split() for ln in tl.read_text().splitlines() if ln.strip()]
    if not parts or len(parts[0]) != 2:
        return None
    # the engine can write a few frames after the reader stops; tolerate a handful and align by
    # capture order (the streams are both sequential)
    if abs(len(parts) - len(fr)) > 8:
        return None
    n = min(len(parts), len(fr))
    parts = parts[:n]
    fr = fr[:n]
    cap_mask = np.asarray([int(p[1]) for p in parts], dtype=np.int64)
    times = np.load(d / "frame_times.npy") if (d / "frame_times.npy").is_file() else None
    rows = []
    import csv
    with open(d / "actions.csv") as fh:
        for rec in csv.DictReader(fh):
            try:
                rows.append((int(rec["frame"]), int(rec["mask"]), float(rec["x"]), float(rec["y"]),
                             float(rec["vx"]), float(rec["vy"]), int(rec["on_ground"]),
                             float(rec["t"])))
            except (KeyError, ValueError):
                continue
    rows = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 8))
    return fr, times, rows, cap_mask


def key_start(cap_mask: np.ndarray, branch: str):
    """First index of a run of RUN_FRAMES frames in which the branch's key is applied."""
    m = cap_mask.astype(int)
    on = ((m & 4) == 4) if branch == "jump" else (m == MASK_BY_BRANCH[branch])
    run, start = 0, None
    for i, v in enumerate(on):
        if v:
            if start is None:
                start = i
            run += 1
            if run >= RUN_FRAMES:
                return int(start)
        else:
            start, run = None, 0
    return None


def build_group(seed, paths):
    runs = {}
    for br in BRANCHES:
        d = paths.get(br)
        r = load_run(d) if d is not None else None
        if r is None:
            return None, "unreadable branch %s" % br
        runs[br] = r

    idx = {}
    for br in ("left", "right", "jump"):
        k = key_start(runs[br][3], br)
        if k is None:
            return None, "branch never applied its key (%s)" % br
        idx[br] = k
    lo_ref = min(idx.values())
    hi_ref = max(idx.values())
    # each branch is sliced from its own key start, so a per-session phase difference is harmless;
    # only reject when the spread is so large that the sessions clearly diverged (2 s at 4 ticks)
    if hi_ref - lo_ref > 120:
        return None, "branches applied their keys %d frames apart" % (hi_ref - lo_ref)
    if lo_ref < CONTEXT + 1:
        return None, "intervention before a %d-frame context" % (CONTEXT + 1)

    # slice every branch so its own key start sits at CONTEXT+1 in the stored array
    sl, ctx = {}, {}
    for br in BRANCHES:
        fr, times, rows, cap = runs[br]
        anchor = idx.get(br, lo_ref)
        lo = anchor - (CONTEXT + 1)
        if lo < 0:
            return None, "branch %s has no room before the intervention" % br
        sl[br] = lo
        ctx[br] = fr[lo + 1: lo + 1 + CONTEXT]
    base = ctx["noop"].astype(np.int16)
    diffs = {br: float(np.abs(base - ctx[br].astype(np.int16)).mean()) for br in BRANCHES}
    if max(diffs.values()) > CTX_TOL:
        return None, "context differs %s" % {k: round(v, 2) for k, v in diffs.items()}

    horizon = min(len(runs[br][0]) - idx.get(br, lo_ref) - 1 for br in BRANCHES)
    if horizon < MIN_HORIZON:
        return None, "common horizon too short (%d)" % horizon

    # MEASURED: the first moving frame is the first key-masked frame itself (telemetry dx starts at
    # the same index), i.e. the mask logged WITH frame k is what produced frame k. The loader's
    # convention is slot[j] = actions[start-1+j] for target frame start+j, so the stored action
    # array must be shifted by one (act[i] = mask[i+1]) to line the key up with its frame.
    group = {"seed": seed, "anchor": 0, "first_affected_frame": CONTEXT + 1,
             "key_start": {br: int(idx.get(br, lo_ref)) for br in BRANCHES},
             "horizon": int(horizon), "ctx_diffs": {k: round(v, 3) for k, v in diffs.items()}}
    outs = {}
    for br in BRANCHES:
        fr, times, rows, cap = runs[br]
        lo = sl[br]
        hi = lo + (CONTEXT + 1) + horizon
        frames = fr[lo:hi]
        masks = cap[lo:hi]
        # shift by one: the mask logged with frame i produced frame i, while the loader assumes
        # action slot j produced frame start+j
        shifted = np.concatenate([masks[1:], masks[-1:]]) if len(masks) else masks
        act = np.asarray([(1 if int(m) & 1 else (2 if int(m) & 2 else 0)) * 4
                          + (1 if int(m) & 4 else 0) * 2
                          + (1 if int(m) & 8 else 0) for m in shifted], dtype=np.int64)
        if times is not None and len(times) >= hi:
            ft = times[lo:hi]
        else:
            ft = np.arange(len(frames), dtype=np.float64)
        st = np.stack([np.interp(ft, rows[:, 7], rows[:, c]) for c in (2, 3, 4, 5, 6)],
                      axis=1).astype(np.float32) if len(rows) else np.zeros((len(frames), 5), np.float32)
        valid = np.ones(len(frames), bool)
        bad = (st[:, 0] < -100.0) | (st[:, 1] > 2000.0)
        if bad.any():
            valid[int(np.argmax(bad)):] = False
        outs[br] = (frames.astype(np.uint8), act, st, valid)
    return (group, outs), None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default="runs_pairs_v6")
    ap.add_argument("--out", default="data/supertux_l1_96_pairs_v6")
    args = ap.parse_args(argv)
    root = Path(args.runs).resolve()
    out = Path(args.out).resolve()
    if out.exists():
        raise SystemExit("%s exists; choose a fresh root" % out)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    for sub in ("shards", "actions", "states", "valid", "mixed", "valid_val"):
        (tmp / sub / "train").mkdir(parents=True, exist_ok=True)

    seeds = {}
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        br = d.name.rsplit("_", 1)[-1]
        if br in BRANCHES:
            seeds.setdefault(d.name[: -(len(br) + 1)], {})[br] = d

    groups, report = [], []
    for seed, paths in sorted(seeds.items()):
        res, why = build_group(seed, paths)
        if res is None:
            report.append({"seed": seed, "kept": False, "why": why})
            continue
        g, outs = res
        for br, (fr, act, st, valid) in outs.items():
            name = "%s__%s" % (seed, br)
            np.save(tmp / "shards/train" / (name + ".npy"), fr)
            np.save(tmp / "actions/train" / (name + ".npy"), act)
            np.save(tmp / "states/train" / (name + ".npy"), st)
            np.save(tmp / "valid/train" / (name + ".npy"), valid)
            np.save(tmp / "mixed/train" / (name + ".npy"), np.zeros(len(act), bool))
            np.save(tmp / "valid_val/train" / (name + ".npy"), np.zeros(len(act), bool))
        groups.append(g)
        report.append({"seed": seed, "kept": True, "horizon": g["horizon"]})

    names = sorted(p.stem for p in (tmp / "shards/train").glob("*.npy"))
    if not groups:
        shutil.rmtree(tmp, ignore_errors=True)
        print("pairs built: 0 groups kept; refusing to publish")
        for r in report[:5]:
            print("  drop %s: %s" % (r["seed"], r.get("why")))
        return 1
    man = {"width": 96, "height": 64, "fps": 16, "capture_every_ticks": 45,
           "source": "supertux_bot/build_pairs.py (mask-anchored)",
           "levels": [{"name": n, "split": "train"} for n in names],
           "counts": {"train": len(names), "val": 0, "test": 0}}
    (tmp / "manifest.json").write_text(json.dumps(man, indent=1))
    (tmp / "groups.json").write_text(json.dumps(groups, indent=1))
    (tmp / "pairs_report.json").write_text(json.dumps(report, indent=1))
    tmp.rename(out)
    print("pairs built: %d groups, %d run files -> %s" % (len(groups), len(names), out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
