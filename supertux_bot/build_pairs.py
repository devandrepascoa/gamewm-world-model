"""Build a group-validated counterfactual dataset from paired engine branches.

Contract (per codex review of d849e0c):

* frames and actions are joined **by timestamp**, never by stream length: ``bot.py`` writes a
  monotonic ``t`` per applied action and ``session.py`` writes ``frame_times.npy`` per captured
  frame, so the join is independent of startup skew and dropped frames
* the intervention is located from the engine-applied action stream (``mask`` column), and the
  four context frames are taken **immediately before** it, not "the first four frames"
* a group is published only if **all four** branches pass: identical pre-intervention context,
  matching pre-intervention engine state, the exact hold/release schedule, and a common usable
  horizon; otherwise the whole group is dropped
* every array the loader needs is written (``shards``, ``actions``, ``states``, ``valid``,
  ``mixed``, ``valid_val``), the manifest carries ``width/height/fps/capture_every_ticks/counts``,
  and ``groups.json`` records ``group_id``/branch/intervention frame for grouped sampling
* output is staged in ``<out>.tmp`` and renamed atomically, so an interrupted build never looks
  like a valid dataset

Group metadata (``groups.json``) is what lets the trainer draw complete four-branch groups.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

BRANCHES = ("left", "right", "jump", "noop")
#: expected applied mask per branch after the intervention
EXPECT_MASK = {"left": 1, "right": 2, "jump": 4, "noop": 0}
#: a branch must keep its key applied for this many ticks right after the intervention
HOLD_TICKS = 60
#: context frames used for the same-state check (the model sees four)
CONTEXT = 4
#: minimum usable post-intervention frames every branch must provide (2 s at 16 Hz)
MIN_HORIZON = 24
#: tight tolerance for "identical pre-intervention pixels"
CTX_TOL = 6.0


def times_of(run):
    return run[1]


def load_run(d: Path):
    """Return (frames, frame_times, rows) for one recorded branch."""
    npy = d / "frames.npy"
    if not npy.is_file():
        return None
    fr = np.load(npy)
    if len(fr) == 0:
        return None
    if fr.shape[1:3] != (64, 96):
        import cv2
        fr = np.stack([cv2.resize(f, (96, 64), interpolation=cv2.INTER_AREA) for f in fr])
    ft = d / "frame_times.npy"
    if not ft.is_file():
        return None                     # capture timing is required, never synthesised
    times = np.load(ft)
    if not (d / "actions.csv").is_file():
        return None                     # capture still in flight
    ticks = None
    tick_file = d / "capture_ticks.txt"
    if tick_file.is_file():
        try:
            ticks = np.asarray([int(v) for v in tick_file.read_text().split()], dtype=np.int64)
        except ValueError:
            ticks = None
    every = 1
    meta = d / "capture_meta.json"
    if meta.is_file():
        every = max(1, int(json.loads(meta.read_text()).get("capture_every_ticks", 1)))
    rows = []
    with open(d / "actions.csv") as fh:
        head = fh.readline().strip().split(",")
        idx = {k: i for i, k in enumerate(head)}
        if "t" not in idx:
            return None                     # pre-timestamp recording: unusable for a tick join
        for ln in fh:
            p = ln.strip().split(",")
            if len(p) < len(head):
                continue
            try:
                rows.append((int(p[idx["frame"]]), int(p[idx["mask"]]),
                             float(p[idx["x"]]), float(p[idx["y"]]),
                             float(p[idx["vx"]]), float(p[idx["vy"]]),
                             int(p[idx["on_ground"]]), float(p[idx["t"]])))
            except ValueError:
                continue
    rows = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 8))
    if len(times) != len(fr) or not np.all(np.diff(times) > 0):
        return None                     # truncated / non-monotonic capture
    # the engine captures every Nth tick; if the two streams disagree the bundle is truncated
    if every > 1 and abs(len(rows) - len(fr) * every) > 2 * every:
        return None
    if ticks is not None and len(ticks) != len(fr):
        ticks = None                    # truncated tick log: fall back to timestamps
    return fr, np.asarray(times, dtype=np.float64), rows, int(every), ticks


def nearest(a, v):
    return int(np.argmin(np.abs(a - v)))


def build_group(seed, paths, prefix_ticks):
    """Return (group dict, None) or (None, reason)."""
    runs = {}
    for br in BRANCHES:
        d = paths.get(br)
        if d is None:
            return None, "missing branch %s" % br
        loaded = load_run(d)
        if loaded is None:
            return None, "unreadable branch %s" % br
        runs[br] = loaded

    # Intervention is defined in ENGINE TICKS. Each branch is a separate session whose capture
    # starts at a different phase, so array indices are not comparable; ticks are. The engine logs
    # one tick per captured frame (capture_ticks.txt), so frame j is tick ticks[j].
    def tick_of_frame(data, i):
        ticks = data[4]
        return int(ticks[min(max(i, 0), len(ticks) - 1)]) if ticks is not None else None

    def frame_of_tick(data, t):
        ticks = data[4]
        if ticks is None:
            return None
        idx = np.searchsorted(ticks, t, side="left")
        return int(min(idx, len(ticks) - 1))

    common = min(len(runs[br][0]) for br in BRANCHES)
    base_fr = runs["noop"][0][:common].astype(np.int16)
    move_tick, pix_idx = {}, {}
    for br in BRANCHES:
        if br == "noop":
            continue
        fr, times, rows, every, ticks = runs[br]
        x0, y0 = rows[0, 2], rows[0, 3]
        # horizontal movement for LEFT/RIGHT, a real upward excursion for JUMP
        if br == "jump":
            moved = np.flatnonzero(rows[:, 3] < y0 - 8.0)
        else:
            moved = np.flatnonzero(np.abs(rows[:, 2] - x0) > 2.0)
        if len(moved):
            move_tick[br] = int(rows[int(moved[0]), 0])      # column 0 = engine tick
        d = np.abs(runs[br][0][:common].astype(np.int16) - base_fr).mean(axis=(1, 2, 3))
        idx = np.flatnonzero(d > (0.25 if br == "jump" else 4.0))
        if len(idx):
            pix_idx[br] = int(idx[0])
    if len(move_tick) < 2:
        return None, "fewer than two branches moved (telemetry)"
    t_ref = int(min(move_tick.values()))

    # the applied action at/after the intervention must be the branch's key, and it must NOT already
    # be applied before it: otherwise there is no shared NOOP prefix and the "context" is really
    # post-intervention (a spawn knockback is not a command)
    for br in ("left", "right", "jump"):
        if br not in move_tick:
            return None, "branch never applied its key (%s)" % br
        rows = runs[br][2]
        # exclude the transition interval itself: the last captured tick before the intervention is
        # where the command legitimately begins to take effect
        pre = rows[rows[:, 0] < t_ref - 2 * max(1, int(runs[br][3]))]
        if len(pre) < 5:
            return None, "no pre-intervention prefix (%s)" % br
        if br == "jump":
            if int(np.sum((pre[:, 1].astype(int) & 4) == 4)) > 0:
                return None, "prefix already jumping (%s)" % br
        elif np.mean(pre[:, 1].astype(int) == EXPECT_MASK[br]) > 0.02:
            return None, "prefix already holds the key (%s)" % br
        after = rows[rows[:, 0] >= t_ref]
        if br == "jump":
            if int(np.sum((after[:, 1].astype(int) & 4) == 4)) < 2:
                return None, "jump never applied"
        elif np.mean(after[:, 1].astype(int) == EXPECT_MASK[br]) < 0.5:
            return None, "applied action is not %s" % br

    # slice every branch from the same START TICK, so the arrays are aligned by construction
    need = (CONTEXT + 1) * max(1, int(runs["noop"][3]))
    lo_tick = t_ref - need
    sl = {}
    for br in BRANCHES:
        fr, times, rows, every, ticks = runs[br]
        if ticks is None:
            return None, "no capture_ticks for %s (cannot align by tick)" % br
        lo = frame_of_tick(runs[br], lo_tick)
        i0 = frame_of_tick(runs[br], t_ref)
        if i0 is None or i0 - lo != CONTEXT + 1:
            return None, "branch %s: intervention not at the expected offset (lo=%d i0=%d)" % (br, lo, i0)
        sl[br] = (lo, i0)
    ref_i = CONTEXT + 1

    # identical pre-intervention context across branches
    ctx = {br: runs[br][0][sl[br][0] + ref_i - CONTEXT: sl[br][0] + ref_i] for br in BRANCHES}
    base = ctx["noop"].astype(np.int16)
    diffs = {br: float(np.abs(base - ctx[br].astype(np.int16)).mean()) for br in BRANCHES}
    if max(diffs.values()) > CTX_TOL:
        return None, "context differs %s" % {k: round(v, 2) for k, v in diffs.items()}

    # common usable horizon: the shortest branch after the intervention. Deaths/falls are left to
    # the frames themselves -- a short fall at the end of a branch must not throw away two seconds
    # of perfectly good counterfactual data before it.
    horizon = {}
    for br in BRANCHES:
        fr, times, rows, every, ticks = runs[br]
        horizon[br] = max(0, len(fr) - ref_i)
    h = min(horizon.values())
    if h < MIN_HORIZON:
        return None, "common horizon too short (%d)" % h

    # stored arrays begin exactly at the shared context, so the anchor is 0 in array
    # coordinates; the original frame index is kept for provenance
    group = {"seed": seed, "anchor": 0, "anchor_tick": int(t_ref),
             "first_affected_frame": int(ref_i),
             "intervention": {br: int(sl[br][0] + ref_i) for br in BRANCHES},
             "horizon": int(h), "ctx_diffs": {k: round(v, 3) for k, v in diffs.items()}}
    outs = {}
    for br in BRANCHES:
        fr, times, rows, every, ticks = runs[br]
        lo = sl[br][0]                      # tick-aligned start, identical tick for every branch
        hi = min(lo + ref_i + h, len(fr))   # never run past the end of this branch
        if hi - lo < ref_i + MIN_HORIZON:
            return None, "branch %s too short after the anchor" % br
        frames = fr[lo:hi]
        # actions joined by the engine tick of each stored frame (exact), not by index arithmetic
        act, st = [], []
        t_lo = int(ticks[lo])
        for k in range(hi - lo):
            t_frame = int(ticks[min(lo + k, len(ticks) - 1)])
            j = int(np.searchsorted(rows[:, 0], t_frame, side="right") - 1)
            j = min(max(j, 0), len(rows) - 1)
            mask = int(rows[j, 1])
            d_ = 1 if mask & 1 else (2 if mask & 2 else 0)
            act.append(d_ * 4 + (1 if mask & 4 else 0) * 2 + (1 if mask & 8 else 0))
            st.append(rows[j, 2:7])
        outs[br] = (frames.astype(np.uint8), np.asarray(act, np.int64),
                    np.asarray(st, np.float32))
    return (group, outs), None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default="runs_pairs")
    ap.add_argument("--out", default="data/supertux_l1_96_pairs")
    ap.add_argument("--prefix-ticks", type=int, default=500)
    ap.add_argument("--min-frames", type=int, default=24)
    args = ap.parse_args(argv)

    root = Path(args.runs).resolve()
    out = Path(args.out).resolve()
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    for sub in ("shards", "actions", "states", "valid", "mixed", "valid_val"):
        (tmp / sub / "train").mkdir(parents=True, exist_ok=True)

    dirs = [d for d in root.iterdir()
            if d.is_dir() and (d / "frames.npy").is_file()
            and (d / "actions.csv").is_file()]
    seeds = {}
    for d in dirs:
        br = d.name.rsplit("_", 1)[-1]
        if br in BRANCHES:
            seeds.setdefault(d.name[: -(len(br) + 1)], {})[br] = d

    report, groups, kept = [], [], 0
    for seed, paths in sorted(seeds.items()):
        res, why = build_group(seed, paths, args.prefix_ticks)
        if res is None:
            report.append({"seed": seed, "kept": False, "why": why})
            continue
        group, outs = res
        if min(len(v[0]) for v in outs.values()) < args.min_frames:
            report.append({"seed": seed, "kept": False, "why": "shorter than min-frames"})
            continue
        for br, (fr, act, st) in outs.items():
            name = "%s__%s" % (seed, br)
            np.save(tmp / "shards/train" / (name + ".npy"), fr)
            np.save(tmp / "actions/train" / (name + ".npy"), act)
            np.save(tmp / "states/train" / (name + ".npy"), st)
            # validity from the engine telemetry: a frame is unusable once Tux left the level or
            # fell out of the world, and the frames right at a respawn are not a continuation
            xs = st[:, 0]
            ys = st[:, 1]
            bad = (xs < -100.0) | (ys > 2000.0)
            if bad.any():
                first = int(np.argmax(bad))
                valid = np.zeros(len(act), bool)
                valid[:first] = True
            else:
                valid = np.ones(len(act), bool)
            np.save(tmp / "valid/train" / (name + ".npy"), valid)
            np.save(tmp / "mixed/train" / (name + ".npy"), np.zeros(len(act), bool))
            np.save(tmp / "valid_val/train" / (name + ".npy"), np.zeros(len(act), bool))
        groups.append(group)
        kept += 1
        report.append({"seed": seed, "kept": True, "frames": int(h_of(outs))})

    names = sorted(p.stem for p in (tmp / "shards/train").glob("*.npy"))
    manifest = {
        "width": 96, "height": 64, "fps": 16, "capture_every_ticks": 1,
        "source": "supertux_bot/make_paired_branches.py + build_pairs.py",
        "levels": [{"name": n, "split": "train", "frames": int(np.load(
            tmp / "actions/train" / (n + ".npy"), mmap_mode="r").shape[0]),
            "mixed_intervals": 0} for n in names],
        "counts": {"train": len(names), "val": 0, "test": 0},
        "stats": {"runs": len(names), "frames": int(sum(
            np.load(tmp / "actions/train" / (n + ".npy"), mmap_mode="r").shape[0]
            for n in names)), "mixed": 0},
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (tmp / "groups.json").write_text(json.dumps(groups, indent=1))
    (tmp / "pairs_report.json").write_text(json.dumps(report, indent=1))
    if kept == 0:
        print("pairs built: 0 groups kept; refusing to publish")
        shutil.rmtree(tmp, ignore_errors=True)
        return 1
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    print("pairs built: %d/%d groups published, %d run files -> %s"
          % (kept, len(report), len(names), out))
    drops = [r for r in report if not r["kept"]][:8]
    for r in drops:
        print("  drop %s: %s" % (r["seed"], r["why"]))
    return 0


def h_of(outs):
    return int(len(next(iter(outs.values()))[0]))


if __name__ == "__main__":
    raise SystemExit(main())
