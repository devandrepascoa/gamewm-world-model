"""96x64 / 16 Hz / 12-ID adapter over the EXISTING data/supertux_l1_48 dataset.

L0 rule (plan v7): output frame k -> source frame i(k)=floor((4k+1)/3); interval [lo,hi];
validity AND on [lo,hi]; outgoing mapped labels constant on [lo,hi); predecessor required.
Training windows use 4 seed frames + H predictions + clean predecessor => H+4 clean intervals.
Evaluation/render use the same eligibility predicate but validity-only (GT actions per frame).
"""
import numpy as np

SRC_SPLIT = {"train": "train", "val": "train", "test": "test"}
EXPECTED_INVENTORY = {"train": 851, "val": 851, "test": 109}


def out_frames(n_src):
    return (3 * n_src + 2) // 4


def map_frames(n_src):
    return (4 * np.arange(out_frames(n_src)) + 1) // 3


def map_action_ids(raw_masks):
    m = np.asarray(raw_masks).astype(np.int64)
    left = (m & 1) != 0
    right = (m & 2) != 0
    h = np.where(left & ~right, 1, np.where(right & ~left, 2, 0))
    jump = (m & 4) != 0
    action = (m & 8) != 0
    return h.astype(np.int64) * 4 + jump.astype(np.int64) * 2 + action.astype(np.int64)


def interval_flags(valid, ids):
    """Return (clean L0, validity-only) interval flags and source map i."""
    n = len(valid)
    i = map_frames(n)
    lo, hi = i[:-1], i[1:]
    bad = np.r_[0, np.cumsum(~np.asarray(valid, bool))]
    valid_span = (bad[hi + 1] - bad[lo]) == 0
    id_span = np.array([np.all(ids[a:b] == ids[a]) for a, b in zip(lo, hi)])
    clean = valid_span & id_span
    if len(clean):
        clean[0] = False  # predecessor action required
    return clean, valid_span, i, lo, hi


def max_streak(flags):
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def run_horizon_support(flags, horizon):
    """Four seeds + H predictions + clean predecessor => need H+4 clean intervals."""
    return bool(max_streak(flags) >= horizon + 4)
