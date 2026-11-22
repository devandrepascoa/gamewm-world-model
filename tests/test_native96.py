"""Unit tests for the native 96x64/16 Hz window sampler (src/gamewm/data/native96.py)."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from gamewm.data.native96 import DataFrameError, Native96, HEIGHT, WIDTH

T = 14
RUNS = [("run_a", "train"), ("run_b", "train"), ("run_t", "test")]


def _save(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)


def make_mini_dataset(root, t=T):
    """Synthetic native dataset with a mixed interval, an invalid frame and differing val mask.

    * run_a: all valid, ``mixed[2] = True`` (sharp 5-frame transitions around it are mixed)
    * run_b: ``valid[6] = False`` (train masks), ``valid_val[3] = False`` (validation masks)
    * run_t: test split, all valid / unmixed
    """
    data = Path(root) / "data" / "supertux_l1_96_16"
    rng = np.random.default_rng(1234)
    levels = []
    for name, split in RUNS:
        frames = rng.integers(0, 256, size=(t, HEIGHT, WIDTH, 3), dtype=np.uint8)
        actions = rng.integers(0, 12, size=(t,), dtype=np.uint8)
        valid = np.ones(t, dtype=bool)
        valid_val = np.ones(t, dtype=bool)
        mixed = np.zeros(t, dtype=bool)
        if name == "run_a":
            mixed[2] = True
        if name == "run_b":
            valid[6] = False
            valid_val[3] = False
        _save(data / "shards" / split / (name + ".npy"), frames)
        _save(data / "actions" / split / (name + ".npy"), actions)
        _save(data / "valid" / split / (name + ".npy"), valid)
        _save(data / "valid_val" / split / (name + ".npy"), valid_val)
        _save(data / "mixed" / split / (name + ".npy"), mixed)
        levels.append({"name": name, "split": split, "frames": int(t)})
    counts = {"train": sum(1 for _, s in RUNS if s == "train"),
              "test": sum(1 for _, s in RUNS if s == "test")}
    (data / "manifest.json").write_text(json.dumps({
        "width": WIDTH, "height": HEIGHT, "fps": 16, "capture_every_ticks": 4,
        "levels": levels, "counts": counts,
    }))
    return Path(root)


def test_pools_and_len(tmp_path):
    root = make_mini_dataset(tmp_path)
    ds = Native96("train", "train", root=root)
    st = ds.stats()
    # run_a (mixed@2 => starts>=4, <=9) + run_b (invalid@6 => starts 1 and 7..9)
    assert st["pool_size"] == {5: 10, 6: 7, 7: 5}
    assert len(ds) == 10
    assert st["runs"] == 2
    assert st["valid_fraction"] == pytest.approx((2 * T - 1) / (2 * T))
    assert st["mixed_fraction"] == pytest.approx(1 / (2 * T))
    # validation masks on the same train shards give a different eligible pool
    dsv = Native96("train", "val", root=root)
    assert dsv.stats()["pool_size"] == {5: 12, 6: 10, 7: 8}


def test_sample_shapes_range_and_predecessor(tmp_path):
    root = make_mini_dataset(tmp_path)
    ds = Native96("train", "train", root=root)
    rng = np.random.default_rng(0)
    w = ds.sample(4, rng, seq_targets=1)
    assert w.obs.shape == (4, 4, 3, HEIGHT, WIDTH)
    assert w.obs.dtype == np.float32
    assert w.targets.shape == (4, 1, 3, HEIGHT, WIDTH)
    assert w.act.shape == (4, 5)
    assert w.ok.shape == (4,) and bool(w.ok.all())
    assert w.obs.min() >= -1.0 and w.obs.max() <= 1.0
    for i in range(4):
        r, s = int(w.run_ids[i]), int(w.starts[i])
        acts = ds.actions(r)
        # slots are a[s-1..s+3]: predecessor + the four producing actions of the history
        assert np.array_equal(w.act[i], acts[s - 1:s + 4].astype(np.int64))
        # target frame is exactly dataset frame s+4
        shard = np.asarray(ds.shard(r))
        expect = shard[s + 4].transpose(2, 0, 1).astype(np.float32) / 127.5 - 1.0
        assert np.allclose(w.targets[i, 0], expect, atol=1e-5)


def test_feedback_window_six_slots(tmp_path):
    root = make_mini_dataset(tmp_path)
    ds = Native96("train", "train", root=root)
    rng = np.random.default_rng(3)
    w = ds.sample(3, rng, seq_targets=2)
    assert w.obs.shape == (3, 4, 3, HEIGHT, WIDTH)
    assert w.targets.shape == (3, 2, 3, HEIGHT, WIDTH)
    assert w.act.shape == (3, 6)
    for i in range(3):
        r, s = int(w.run_ids[i]), int(w.starts[i])
        acts = ds.actions(r)
        assert np.array_equal(w.act[i], acts[s - 1:s + 5].astype(np.int64))
        shard = np.asarray(ds.shard(r))
        for j in range(2):
            expect = shard[s + 4 + j].transpose(2, 0, 1).astype(np.float32) / 127.5 - 1.0
            assert np.allclose(w.targets[i, j], expect, atol=1e-5)


def test_sample_clip_seven_frames(tmp_path):
    root = make_mini_dataset(tmp_path)
    ds = Native96("train", "train", root=root)
    clip = ds.sample_clip(2, np.random.default_rng(4), length=7)
    assert clip.frames.shape == (2, 7, 3, HEIGHT, WIDTH)
    assert clip.act.shape == (2, 7)
    for i in range(2):
        r, s = int(clip.run_ids[i]), int(clip.starts[i])
        assert np.array_equal(clip.act[i], ds.actions(r)[s - 1:s + 6].astype(np.int64))


def test_eligibility_rejects_mixed_invalid_and_missing_predecessor(tmp_path):
    root = make_mini_dataset(tmp_path)
    ds = Native96("train", "train", root=root)
    # run_a: mixed interval 2 poisons every window whose slots a[s-1..s+3] include it
    assert not ds.is_eligible(0, 2, 5)
    assert not ds.is_eligible(0, 3, 5)
    assert ds.is_eligible(0, 4, 5)
    assert ds.is_eligible(0, 9, 5)
    # run_b: frame 6 invalid under train masks; start=1 and 7..9 are clean windows
    assert not ds.is_eligible(1, 3, 5)
    assert not ds.is_eligible(1, 6, 5)
    assert ds.is_eligible(1, 1, 5)
    assert ds.is_eligible(1, 7, 5)
    # predecessor action required
    assert not ds.is_eligible(0, 0, 5)
    assert not ds.is_eligible(0, 0, 6)
    # exact fit: needs frames start..start+length-1
    assert not ds.is_eligible(0, T - 4, 5)
    assert not ds.is_eligible(0, T - 5, 6)
    # unsupported length
    assert not ds.is_eligible(0, 4, 4)


def test_validity_mask_modes(tmp_path):
    root = make_mini_dataset(tmp_path)
    ds_train = Native96("train", "train", root=root)
    ds_val = Native96("train", "val", root=root)
    # run_b frame 3 is invalid only in the validation masks
    assert ds_train.is_eligible(1, 1, 5, val=False)
    assert not ds_val.is_eligible(1, 1, 5, val=True)
    # explicit val override wins over the dataset's default mode
    assert ds_train.is_eligible(1, 1, 5, val=False)
    assert not ds_train.is_eligible(1, 1, 5, val=True)
    # pool sizes follow the override
    assert ds_train.pool_size(5, val=False) != ds_train.pool_size(5, val=True)


def test_deterministic_with_fixed_rng(tmp_path):
    root = make_mini_dataset(tmp_path)
    ds = Native96("train", "train", root=root)
    a = ds.sample(4, np.random.default_rng(7), seq_targets=1)
    b = ds.sample(4, np.random.default_rng(7), seq_targets=1)
    assert np.array_equal(a.obs, b.obs)
    assert np.array_equal(a.targets, b.targets)
    assert np.array_equal(a.act, b.act)
    assert np.array_equal(a.starts, b.starts)
    c = ds.sample(4, np.random.default_rng(8), seq_targets=1)
    assert not np.array_equal(a.starts, c.starts)


def test_missing_files_fail_closed(tmp_path):
    root = make_mini_dataset(tmp_path)
    os.remove(root / "data" / "supertux_l1_96_16" / "shards" / "train" / "run_b.npy")
    with pytest.raises(DataFrameError):
        Native96("train", "train", root=root)


def test_inventory_mismatch_fail_closed(tmp_path):
    root = make_mini_dataset(tmp_path)
    manifest = json.loads((root / "data" / "supertux_l1_96_16" / "manifest.json").read_text())
    manifest["counts"]["train"] = 99
    (root / "data" / "supertux_l1_96_16" / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(DataFrameError):
        Native96("train", "train", root=root)


def _real_root():
    root = os.environ.get("GAMEWM_ROOT")
    if not root:
        return None
    data = Path(root) / "data" / "supertux_l1_96_16" / "manifest.json"
    return Path(root) if data.is_file() else None


def _real_data_ready():
    """True when the native dataset loads cleanly (skip while it is being rebuilt)."""
    root = _real_root()
    if root is None:
        return False
    try:
        Native96("train", "train", root=root)
        Native96("test", "train", root=root)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _real_data_ready(),
                    reason="native dataset not available/consistent (set GAMEWM_ROOT)")
def test_real_native_dataset_smoke():
    root = _real_root()
    ds = Native96("train", "train", root=root)
    st = ds.stats()
    # inventory is authoritative from the manifest (the capture has been extended before);
    # keep a conservative floor instead of baking in one particular run count.
    assert st["runs"] >= 800
    assert st["pool_size"][5] > 100_000
    assert st["pool_size"][6] > 50_000
    assert st["pool_size"][7] > 20_000
    w = ds.sample(2, np.random.default_rng(0), seq_targets=1)
    assert w.obs.shape == (2, 4, 3, HEIGHT, WIDTH)
    assert bool(w.ok.all())
    r, s = int(w.run_ids[0]), int(w.starts[0])
    assert np.array_equal(w.act[0], ds.actions(r)[s - 1:s + 4].astype(np.int64))
    dsv = Native96("train", "val", root=root)
    # validation masks are a real, disjoint held-out subset: strictly smaller, non-empty
    assert 0 < dsv.pool_size(5) < ds.pool_size(5)
    dst = Native96("test", "train", root=root)
    assert dst.pool_size(5) > 10_000
