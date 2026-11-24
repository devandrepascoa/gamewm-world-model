"""Tick-exact counterfactual fixtures.

Physical model used throughout: the command applied at engine tick t produces the frame captured at
tick t+E (E = capture stride). So the first *visibly* affected frame is E ticks after telemetry
first moves, and the window that predicts it starts CONTEXT frames before that frame.
"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "supertux_bot"))
import build_pairs as BP  # noqa: E402

W, H, E = 96, 64, 1
T0 = 20                       # tick where the command is applied
N_TICKS = 60
MASK = {"left": 1, "right": 2, "jump": 4, "noop": 0}


def _base_frames(n):
    rng = np.random.default_rng(3)
    base = rng.integers(40, 120, size=(H, W, 3), dtype=np.uint8)
    return np.repeat(base[None], n, axis=0)


def _write(d: Path, mask: int, *, move_from=None, silent=False):
    d.mkdir(parents=True, exist_ok=True)
    n_frames = N_TICKS // E
    frames = _base_frames(n_frames)
    if not silent and mask:
        shift_from = (T0 + E) // E - 1          # first captured frame after the command takes effect
        frames[shift_from:] = np.clip(frames[shift_from:].astype(np.int16) + 50, 0, 255)
    np.save(d / "frames.npy", frames)
    times = 1000.0 + np.arange(n_frames) * E / 16.0
    np.save(d / "frame_times.npy", times)
    (d / "capture_meta.json").write_text(json.dumps({"capture_every_ticks": E}))
    (d / "capture_ticks.txt").write_text("".join("%d\n" % ((i + 1) * E) for i in range(n_frames)))
    rows = ["frame,mask,x,y,vx,vy,on_ground,t"]
    for k in range(1, N_TICKS + 1):
        applied = mask if k >= T0 else 0
        if silent:
            applied = 0
        x = 4000.0 + (140.0 * (k - T0) / 16.0 if applied == 2 and k >= T0 else 0.0)
        x = x - (140.0 * (k - T0) / 16.0 if applied == 1 and k >= T0 else 0.0)
        y = 577.0 - (30.0 * min((k - T0) / 16.0, 0.6) if applied == 4 and k >= T0 else 0.0)
        rows.append("%d,%d,%.2f,%d.00,0.00,0.00,1,%.6f" % (k, applied, x, int(y), times[0] + k / 16.0))
    (d / "actions.csv").write_text("\n".join(rows) + "\n")


def _group(root, seed, silent_branch=None):
    paths = {}
    for br in BP.BRANCHES:
        _write(root / ("%s_%s" % (seed, br)), MASK[br], silent=(br == silent_branch))
        paths[br] = root / ("%s_%s" % (seed, br))
    return paths


def test_accepts_tick_aligned_group(tmp_path):
    res, why = BP.build_group("g", _group(tmp_path, "g"), 0)
    assert res is not None, why
    group, outs = res
    assert group["first_affected_frame"] == 5
    ref = outs["noop"][0][:4]
    for br, (fr, act, st) in outs.items():
        np.testing.assert_array_equal(fr[:4], ref, err_msg="context must be shared (%s)" % br)
    first = group["first_affected_frame"]
    for br, (fr, act, st) in outs.items():
        start = first - 4
        slots = act[start - 1:start - 1 + 5]
        assert np.all(slots[:4] == 0), "%s context slots %s" % (br, slots)
        if br == "jump":
            assert int(slots[4]) & 2 == 2, "jump outgoing slot %s" % slots
        else:
            want = {"left": 4, "right": 8, "jump": 2, "noop": 0}[br]   # 12-id space
            assert int(slots[4]) == want, "%s outgoing slot %s" % (br, slots)


def test_rejects_silent_branch(tmp_path):
    res, why = BP.build_group("s", _group(tmp_path, "s", silent_branch="right"), 0)
    assert res is None and why, "a NOOP-logged RIGHT must never be accepted"
