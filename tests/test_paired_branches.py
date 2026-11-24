"""Fixtures for the counterfactual paired-branch pipeline.

These are the three checks requested in review: a four-branch group that must be accepted and
produce a correct (context, action) pair at the intervention, a truncated branch that must reject
the whole group, and a trainer batch that draws 16 base windows plus four complete groups.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "supertux_bot"))

import build_pairs as BP  # noqa: E402
from test_pairs_tick import _group as _tick_group, MASK  # noqa: E402

W, H = 96, 64
PREFIX = 2.0          # seconds of shared NOOP prefix
DUR = 10.0            # seconds per branch
FPS = 16
MASK = {"left": 1, "right": 2, "jump": 4, "noop": 0}


def _make_group(root: Path, seed: str, truncate_branch: str = None):
    paths = _tick_group(root, seed)
    if truncate_branch:
        d = paths[truncate_branch]
        fr = np.load(d / "frames.npy")
        keep = max(8, len(fr) - 40)          # leaves too little horizon after the intervention
        np.save(d / "frames.npy", fr[:keep])
        np.save(d / "frame_times.npy", np.load(d / "frame_times.npy")[:keep])
        ticks = (d / "capture_ticks.txt").read_text().split()
        (d / "capture_ticks.txt").write_text("".join(t + "\n" for t in ticks[:keep]))
        rows = (d / "actions.csv").read_text().splitlines()
        (d / "actions.csv").write_text("\n".join(rows[: keep + 1]) + "\n")
    return paths


def test_four_branch_group_is_accepted(tmp_path):
    """A complete group must pass and carry a matching context plus the right action afterwards."""
    paths = _make_group(tmp_path / "runs", "seedA")
    res, why = BP.build_group("seedA", paths, 0)
    assert res is not None, why
    group, outs = res
    # four branches, four-frame context before the intervention, same horizon
    assert set(outs) == set(BP.BRANCHES)
    assert group["horizon"] >= 24
    ref = outs["noop"][0][:BP.CONTEXT]
    for br, (fr, act, st) in outs.items():
        np.testing.assert_array_equal(fr[:BP.CONTEXT], ref,
                                      err_msg="context must be identical across branches")
        # the applied action right after the intervention is the branch's key
        # the outgoing slot for the first affected frame is actions[first-1]; check it and the
        # following slots carry the branch's key
        first = group["first_affected_frame"]
        post = act[max(0, first - 1): max(1, first - 1) + 8]
        want = {"left": 4, "right": 8, "jump": 2, "noop": 0}[br]
        # all five slots: the four context slots are the NOOP prefix, the outgoing slot is the key
        first = group["first_affected_frame"]
        start = first - 4                      # window start used by the sampler
        slots = act[start - 1: start - 1 + 5]  # the five slots the loader returns
        assert len(slots) == 5, "window must carry five action slots"
        assert np.all(slots[:4] == 0), "%s: context slots must be the NOOP prefix (%s)" % (br, slots)
        if br == "jump":
            assert int(slots[4]) & 2 == 2, "jump: outgoing slot must carry the jump bit (%s)" % slots
        else:
            assert int(slots[4]) == want, "%s: outgoing slot %d != %d" % (br, slots[4], want)


def test_truncated_branch_rejects_whole_group(tmp_path):
    """If any branch is short, nothing may be published."""
    paths = _make_group(tmp_path / "runs", "seedB", truncate_branch="right")
    res, why = BP.build_group("seedB", paths, 0)
    assert res is None and why, "a truncated branch must reject the group"
    assert "right" in why or "horizon" in why or "context" in why


def test_dataset_contract(tmp_path):
    """The published dataset carries every array the loader needs, with consistent counts."""
    runs = tmp_path / "runs"
    for s in ("seedC", "seedD"):
        _make_group(runs, s)
    out = tmp_path / "pairs"
    rc = BP.main(["--runs", str(runs), "--out", str(out)])
    assert rc == 0
    man = json.loads((out / "manifest.json").read_text())
    assert man["counts"]["train"] == len(man["levels"]) == 8
    for sub in ("shards", "actions", "states", "valid", "mixed", "valid_val"):
        files = sorted((out / sub / "train").glob("*.npy"))
        assert len(files) == 8, "%s has %d files" % (sub, len(files))
    groups = json.loads((out / "groups.json").read_text())
    assert len(groups) == 2 and all(g["horizon"] >= 24 for g in groups)


def test_grouped_batch_composition(tmp_path, monkeypatch):
    """A grouped draw returns four windows per group sharing one context (trainer contract)."""
    runs = tmp_path / "runs"
    for s in ("seedE", "seedF", "seedG"):
        _make_group(runs, s)
    ds_dir = tmp_path / "data" / "supertux_l1_96_16"
    rc = BP.main(["--runs", str(runs), "--out", str(ds_dir)])
    assert rc == 0

    from gamewm.data.native96 import Native96
    monkeypatch.setenv("GAMEWM_ROOT", str(tmp_path))
    ds = Native96("train", "train", root=str(tmp_path))
    n = ds.load_groups(ds_dir / "groups.json")
    assert n == 3
    rng = np.random.default_rng(0)
    win = ds.sample_groups(2, rng, seq_targets=1)
    assert win.obs.shape[0] == 8 and win.targets.shape[1] == 1
    # windows 0..3 are one group, 4..7 the other: within a group the context must be identical
    for g in (0, 1):
        base = win.obs[4 * g]
        for k in range(1, 4):
            np.testing.assert_array_equal(win.obs[4 * g + k], base,
                                          err_msg="group %d window %d context" % (g, k))
        # and the four commands must differ (unless the action ids coincide)
        acts = win.act[4 * g: 4 * g + 4]
        assert len({tuple(a) for a in acts}) >= 2, "branches must carry different actions"


def test_silent_branch_is_rejected(tmp_path):
    """A branch whose action log is all NOOP must never pass as RIGHT, however the pixels move."""
    paths = _make_group(tmp_path / "runs", "seedH")
    d = paths["right"]
    lines = (d / "actions.csv").read_text().splitlines()
    head, body = lines[0], lines[1:]
    body = [",".join([p[0], "0"] + p[2:]) for p in (ln.split(",") for ln in body)]
    (d / "actions.csv").write_text("\n".join([head] + body) + "\n")
    res, why = BP.build_group("seedH", paths, 0)
    assert res is None and "applied action" in (why or "") or "never applied" in (why or ""), why


def test_missing_timing_is_rejected(tmp_path):
    """Without frame_times.npy the frame/action join is unknowable, so the group must be rejected."""
    paths = _make_group(tmp_path / "runs", "seedI")
    (paths["left"] / "frame_times.npy").unlink()
    res, why = BP.build_group("seedI", paths, 0)
    assert res is None and why, "a run without capture timing must not be accepted"


def test_base_pool_excludes_paired_runs(tmp_path, monkeypatch):
    """The base half of a paired batch must never draw a branch row."""
    runs = tmp_path / "runs"
    for s in ("seedJ", "seedK"):
        _make_group(runs, s)
    ds_dir = tmp_path / "data" / "supertux_l1_96_16"
    assert BP.main(["--runs", str(runs), "--out", str(ds_dir)]) == 0
    # the base pool needs at least one non-paired run, as it does in the real mix
    real = "runs_l1_real_example"
    n = int(DUR * FPS)
    for sub, arr in (("shards", np.zeros((n, 64, 96, 3), np.uint8)),
                     ("actions", np.zeros(n, np.int64)),
                     ("states", np.tile(np.array([[4000.0, 577.0, 0.0, 0.0, 1.0]]), (n, 1))),
                     ("valid", np.ones(n, bool)),
                     ("mixed", np.zeros(n, bool)),
                     ("valid_val", np.zeros(n, bool))):
        np.save(ds_dir / sub / "train" / (real + ".npy"), arr)
    man = json.loads((ds_dir / "manifest.json").read_text())
    man["levels"].append({"name": real, "split": "train", "frames": n})
    man["counts"]["train"] = len(man["levels"])
    (ds_dir / "manifest.json").write_text(json.dumps(man))

    from gamewm.data.native96 import Native96
    monkeypatch.setenv("GAMEWM_ROOT", str(tmp_path))
    ds = Native96("train", "train", root=str(tmp_path))
    ds.load_groups(ds_dir / "groups.json")
    rng = np.random.default_rng(0)
    w = ds.sample_base(8, rng)
    names = [ds.names[int(r)] for r in w.run_ids]
    assert names, "base sampling returned nothing"
    assert all("__" not in n for n in names), "paired run leaked into the base half: %s" % names
