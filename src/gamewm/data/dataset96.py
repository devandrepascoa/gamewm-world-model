"""96x64 / 16 Hz / 12-ID adapter over the EXISTING data/supertux_l1_48 dataset.

Evidence contract (L0): output frame k maps to source frame i(k) = floor((4k+1)/3).
`a[t]` is the outgoing action applied from frame t to t+1 (frame-sampled masks).
A 16 Hz interval [k, k+1] is L0-clean iff every source frame in [i(k), i(k+1)] is valid
and the mapped 12-ID action is constant over that span.

This module contains the mapping helpers + audit logic used by supertux_bot/build_96_16.py.
"""
import numpy as np

SRC_SPLIT = {"train": "train", "val": "train", "test": "test"}  # val reuses train shards


def out_frames(n_src):
    """number of 16 Hz output frames fully coverable by n_src source frames"""
    return (3 * n_src + 2) // 4


def map_frames(n_src):
    """source frame count -> output frame indices k=0..n_out-1 (i(k) < n_src)"""
    n_out = out_frames(n_src)
    return (4 * np.arange(n_out) + 1) // 3


def map_action_ids(raw_masks):
    """6-bit masks -> the plan's 12 action IDs (h in {none,left,right} x jump x action)."""
    m = np.asarray(raw_masks).astype(np.int64)
    left = (m & 1) != 0
    right = (m & 2) != 0
    h = np.where(left & ~right, 1, np.where(right & ~left, 2, 0))
    jump = (m & 4) != 0
    action = (m & 8) != 0
    return h.astype(np.int64) * 4 + jump.astype(np.int64) * 2 + action.astype(np.int64)


def interval_clean(valid, ids):
    """Return (n_intervals,) bool L0-clean flags for 16 Hz intervals between output frames."""
    n = len(valid)
    i = map_frames(n)
    k = np.arange(len(i) - 1)
    lo, hi = i[k], i[k + 1]
    bad = np.r_[0, np.cumsum(~np.asarray(valid, bool))]
    valid_span = (bad[hi + 1] - bad[lo]) == 0          # every source frame in [lo, hi] valid
    # mapped ID constant over [lo, hi+?]: compare all ids[lo:hi+1] to ids[lo]
    id_span = np.array([np.all(ids[lo_j:hi_j + 1] == ids[lo_j]) for lo_j, hi_j in zip(lo, hi)])
    clean = valid_span & id_span
    if len(clean):
        clean[0] = False  # no predecessor interval for the first output frame
    return clean, i


def run_horizon_support(clean, horizon):
    """Max number of output frames with a fully clean interval chain covering horizon predictions."""
    if len(clean) == 0:
        return 0
    need = horizon + 3  # H predictions need H+3 clean intervals (H+4 frames)
    best = run = 0
    for c in clean:
        run = run + 1 if c else 0
        best = max(best, run)
    return int(best >= need)


def audit_run(valid, raw_actions):
    ids = map_action_ids(raw_actions)
    clean, i = interval_clean(valid, ids)
    interval_ids = ids[i[:-1]] if len(clean) else np.zeros(0, np.int64)
    res = {"clean_intervals": int(clean.sum()),
           "valid_intervals": int(len(clean)),
           "ids": set(int(x) for x in interval_ids[clean])}
    for tag, h in (("1s", 16), ("3s", 48), ("5s", 80), ("30s", 480)):
        res[tag] = bool(run_horizon_support(clean, h))
    return res, clean, ids, i


def validity_only_support(valid, horizon):
    """Evaluation/render support: only validity+prehistory required (actions are GT per frame)."""
    n = len(valid)
    i = map_frames(n)
    if len(i) < horizon + 4:
        return False
    ok = np.asarray(valid, bool)[i]
    bad = np.r_[0, np.cumsum(~ok)]
    # need horizon+4 consecutive valid output frames
    win = horizon + 4
    for start in range(0, len(i) - win + 1):
        if bad[start + win] - bad[start] == 0:
            return True
    return False
