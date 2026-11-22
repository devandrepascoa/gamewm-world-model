"""Numbered frame/action fixture: one synthetic clip whose frame values encode their index and
whose action values encode their ID, threaded through the loader, the evaluator rollout and the
playable demo's key mapping.

The point is that the five-slot convention (``act = a[s-1 .. s+3]`` produces context frames
``f[s..s+3]`` plus the outgoing action) must be identical in all three places; two misalignments
(four frames early in media, absolute reset indices in stability) already slipped through once.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from gamewm.data.native96 import Native96
from gamewm.scripts import edm96_eval, edm_play

H, W = 64, 96
DATA_SUB = Path("data") / "supertux_l1_96_16"
FRAME_VALUE = lambda i: (7 * i + 3) % 256       # numbered frame encoding


def _write_run(base, split, name, n, val_block=None):
    for sub in ("shards", "actions", "mixed", "valid", "valid_val"):
        (base / sub / split).mkdir(parents=True, exist_ok=True)
    frames = np.empty((n, H, W, 3), np.uint8)
    for i in range(n):
        frames[i] = np.uint8(FRAME_VALUE(i))
    actions = (np.arange(n) % 12).astype(np.uint8)
    mixed = np.zeros(n, bool)
    valid = np.ones(n, bool)
    valid_val = np.zeros(n, bool)
    if val_block is not None:
        valid_val[val_block[0]:val_block[1]] = True
    np.save(base / "shards" / split / f"{name}.npy", frames)
    np.save(base / "actions" / split / f"{name}.npy", actions)
    np.save(base / "mixed" / split / f"{name}.npy", mixed)
    np.save(base / "valid" / split / f"{name}.npy", valid)
    np.save(base / "valid_val" / split / f"{name}.npy", valid_val)
    return {"name": name, "split": split, "frames": n, "source_dir": ""}


def _root(tmp_path):
    root = tmp_path / "root"
    base = root / DATA_SUB
    levels = [_write_run(base, "train", "train_run_a", 120, (60, 90)),
              _write_run(base, "test", "test_run_a", 120)]
    (base / "manifest.json").write_text(json.dumps(
        {"width": W, "height": H, "fps": 16, "capture_every_ticks": 4,
         "levels": levels, "skipped": [], "counts": {"train": 1, "test": 1}}))
    return root


def _px(t):
    """(3,H,W) tensor/array in [-1,1] -> the numbered frame index it encodes."""
    v = int(round(float(t[0, 0, 0]) * 127.5 + 127.5)) % 256
    return next(i for i in range(256) if FRAME_VALUE(i) == v)


def test_loader_and_trainer_use_a_s1_to_s3(tmp_path):
    root = _root(tmp_path)
    ds = Native96("train", "train", root=root)
    w = ds.sample(4, np.random.default_rng(0), seq_targets=1)
    assert bool(w.ok.all())
    assert w.act.shape == (4, 5)
    for b in range(4):
        s = int(w.starts[b])
        acts = ds.actions(int(w.run_ids[b]))
        np.testing.assert_array_equal(w.act[b], acts[s - 1:s + 4])
        for j in range(4):                      # obs = f[s .. s+3]
            assert _px(w.obs[b, j]) == s + j
        assert _px(w.targets[b, 0]) == s + 4    # target = f[s+4]


def test_evaluator_rollout_uses_the_same_window(tmp_path, monkeypatch):
    root = _root(tmp_path)
    frames = np.load(root / DATA_SUB / "shards" / "test" / "test_run_a.npy")
    acts = np.load(root / DATA_SUB / "actions" / "test" / "test_run_a.npy")
    seen = []

    def fake(model, sampler, obs, act, noise_seed=None):
        seen.append({"act": act.detach().cpu().numpy().copy(),
                     "obs": obs.detach().cpu().numpy().copy()})
        return obs[:, -1].clone()

    monkeypatch.setattr(edm96_eval, "sample_next_frame", fake)
    start, horizon = 10, 6
    out = edm96_eval.run_rollout(torch.nn.Linear(1, 1), None, frames, acts, start, horizon, 3)
    assert out.shape == (horizon, 3, H, W)
    for i in range(horizon):
        np.testing.assert_array_equal(
            seen[i]["act"][0], acts[start - 5 + i:start + i].astype(np.int64))
        if i == 0:   # the stub repeats its last frame, so only the first context advances
            assert _px(seen[i]["obs"][0, -1]) == start - 1


def test_player_key_mapping_matches_dataset_id_encoding():
    # ID = h*4 + jump*2 + action  (h: 1 LEFT, 2 RIGHT, 0 none/both)
    cases = [({"left"}, 4), ({"right"}, 8), ({"jump"}, 2), ({"left", "jump"}, 6),
             ({"right", "jump"}, 10), (set(), 0), ({"left", "right"}, 0),
             ({"action"}, 1), ({"left", "action"}, 5)]
    for held, want in cases:
        assert edm_play.held_to_action_id(held) == want, (held, want)
    # every ID round-trips through the engine mask and back
    for i in range(12):
        m = edm_play.action_id_to_mask(i)
        left = m & 1
        right = m & 2
        jump = m & 4
        action = m & 8
        h = 1 if (left and not right) else (2 if (right and not left) else 0)
        assert h * 4 + (1 if jump else 0) * 2 + (1 if action else 0) == i, i
