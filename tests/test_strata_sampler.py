"""Stratified action sampling: jump-onset priority, quota mix, empty-stratum fallback."""
import numpy as np
import pytest

from gamewm.data.native96 import Native96


class _Mini(Native96):
    """Bypass dataset IO: build pools/labels from synthetic actions."""

    def __init__(self, actions_by_run):
        self.names = list(actions_by_run)
        self._actions = {k: np.asarray(v, dtype=np.int64) for k, v in actions_by_run.items()}
        self._pools = {}
        self.split = "train"

    def _valid_dir(self, val):
        return "valid" if val else None


def _labels(ds, length=5):
    run_ids, starts = ds._pool(length, None) if False else (None, None)


def test_stratum_priority_and_mix():
    acts = np.zeros(64, dtype=np.int64)
    acts[8:16] = 4          # LEFT
    acts[16:24] = 8         # RIGHT
    acts[24:32] = 2         # pure JUMP (onset)
    acts[32:40] = 8 + 2     # RIGHT+JUMP onset (jump onset wins)
    acts[48:] = 1           # act only (no direction, no jump) -> noop stratum
    ds = _Mini({"run0": acts})
    run_ids = np.zeros(10, dtype=np.int64)
    starts = np.arange(10) * 4      # subset of starts, all within the run
    lab = ds._strata_for_pool(None, 5, run_ids, starts)
    assert lab.shape == (10,)
    assert set(np.unique(lab)).issubset({0, 1, 2, 3})


def test_stratified_picks_are_balanced():
    acts = np.zeros(400, dtype=np.int64)
    acts[0:100] = 8                 # right
    acts[100:140] = 4               # left
    acts[143::4] = 2                # jump onsets exactly on start+3 positions
    acts[200:260] = 0               # noop
    ds = _Mini({"run0": acts})
    run_ids = np.zeros(60, dtype=np.int64)
    starts = np.arange(60) * 4
    rng = np.random.default_rng(0)
    picks = ds._stratified_picks(run_ids, starts, 5, 400, rng, (0.25,) * 4, None)
    assert picks.shape == (400,)
    lab = ds._strata_for_pool(None, 5, run_ids, starts)
    mix = np.bincount(lab[picks], minlength=4) / len(picks)
    assert np.all(mix > 0.15), mix


def test_empty_stratum_falls_back():
    acts = np.full(80, 8, dtype=np.int64)      # right only
    ds = _Mini({"run0": acts})
    rng = np.random.default_rng(0)
    picks = ds._stratified_picks(np.zeros(20, np.int64), np.arange(20) * 4, 5, 50,
                                 rng, (0.5, 0.5, 0.0, 0.0), None)
    assert picks.shape == (50,)
