"""Tests for the playable/headless EDM-96 demo (src/gamewm/scripts/edm_play.py)."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from gamewm.scripts import edm_play
from gamewm.scripts.edm_play import (
    ActionBuffer,
    HeldState,
    LatencyStats,
    action_id_to_mask,
    frame_seed,
    held_to_action_id,
    held_to_mask,
    load_checkpoint_model,
    sample_frame,
    seed_from_clip,
    seed_from_dataset,
)
from gamewm.train import edm96_train
from gamewm.data.native96 import Native96
from gamewm.models import edm96


def _real_root():
    root = os.environ.get("GAMEWM_ROOT")
    if not root:
        return None
    ok = (Path(root) / "data" / "supertux_l1_96_16" / "manifest.json").is_file()
    return Path(root) if ok else None


def _real_data_ready():
    """True when the native dataset loads cleanly (skip while it is being rebuilt)."""
    root = _real_root()
    if root is None:
        return False
    try:
        Native96("train", "train", root=root)
        return True
    except Exception:
        return False


needs_data = pytest.mark.skipif(not _real_data_ready(),
                                reason="native dataset not available/consistent (set GAMEWM_ROOT)")


def test_held_state_maps_to_12_id_action_space():
    assert held_to_action_id(set()) == 0
    assert held_to_action_id({"left"}) == 4
    assert held_to_action_id({"right"}) == 8
    assert held_to_action_id({"left", "jump"}) == 6
    assert held_to_action_id({"right", "jump", "action"}) == 11
    assert held_to_action_id({"left", "right"}) == 0          # both directions -> none
    assert held_to_action_id({"jump", "action"}) == 3
    assert held_to_action_id({"up", "down"}) == 0             # aliases only, never applied
    assert held_to_mask({"left", "jump"}) == (1 | 4)
    h = HeldState()
    h.press("left")
    h.press("jump")
    assert h.action_id() == 6 and h.mask() == 5
    h.release("jump")
    assert h.action_id() == 4
    h.clear()
    assert h.action_id() == 0


def test_action_id_to_mask_roundtrip():
    assert action_id_to_mask(0) == 0
    assert action_id_to_mask(4) == 1
    assert action_id_to_mask(8) == 2
    assert action_id_to_mask(2) == 4
    assert action_id_to_mask(1) == 8
    assert action_id_to_mask(11) == (2 | 4 | 8)


def test_action_buffer_shifts_like_a_sliding_window():
    buf = ActionBuffer([1, 2, 3, 4, 5])
    assert buf.act.tolist() == [1, 2, 3, 4, 5]
    buf.set_outgoing(7)
    assert buf.act.tolist() == [1, 2, 3, 4, 7]
    buf.slide()
    assert buf.act.tolist() == [2, 3, 4, 7, 7]
    buf.set_outgoing(9)
    assert buf.act.tolist() == [2, 3, 4, 7, 9]
    assert buf.tensor(torch.device("cpu")).shape == (1, 5)


def test_latency_stats_and_frame_seed():
    st = LatencyStats()
    for i in range(1, 101):
        st.add(i, i + 1.0, float(i) * 0.0625)
    assert st.snapshot_p(50) == pytest.approx(50.5, abs=1.0)
    assert st.snapshot_p(95) == pytest.approx(95.05, abs=1.0)
    assert st.snapshot_p(99) == pytest.approx(99.01, abs=1.0)
    assert st.miss_pct() == 0.0
    st.add(100, 100, 200.0, miss=True)
    assert st.miss_pct() > 0.0
    assert frame_seed(3, 5) == frame_seed(3, 5)
    assert frame_seed(3, 5) != frame_seed(3, 6)


def _random_model(dev="cpu"):
    model = edm96.build_denoiser(edm96.make_denoiser_config(), torch.device(dev))
    model.eval()
    return model


def _save_random_ckpt(path, step=123, config=None):
    model = _random_model()
    doc = config if config is not None else edm96_train.config_doc(
        edm96_train.TrainConfig(steps=100))
    torch.save({"model": model.state_dict(), "ema": None, "step": step, "config": doc,
                "amp": "none"}, path)
    return model


def test_load_checkpoint_model_ema_and_config(tmp_path):
    model = _save_random_ckpt(tmp_path / "last.pt", step=123)
    loaded, meta = load_checkpoint_model(tmp_path / "last.pt", device="cpu")
    assert meta["step"] == 123 and meta["name"] == "last"
    ref = model.state_dict()
    got = loaded.state_dict()
    assert list(ref.keys()) == list(got.keys())
    assert torch.allclose(ref["inner_model.conv_in.weight"], got["inner_model.conv_in.weight"])


def test_load_checkpoint_config_mismatch_is_clear(tmp_path):
    _save_random_ckpt(tmp_path / "last.pt")
    bad = {"model": {"channels": [16, 32, 48, 64]}}
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(bad))
    with pytest.raises(SystemExit) as exc:
        load_checkpoint_model(tmp_path / "last.pt", tmp_path / "bad.yaml", device="cpu")
    assert "mismatch" in str(exc.value).lower()
    # incompatible architecture inside the checkpoint itself also fails clearly
    doc = edm96_train.config_doc(edm96_train.TrainConfig(steps=10))
    doc["model"]["num_steps_conditioning"] = 2
    _save_random_ckpt(tmp_path / "bad.pt", config=doc)
    with pytest.raises(SystemExit) as exc2:
        load_checkpoint_model(tmp_path / "bad.pt", device="cpu")
    assert "mismatch" in str(exc2.value).lower()


def test_sample_frame_fixed_noise_is_deterministic():
    model = _random_model()
    sampler = edm96.build_sampler(model, steps=2)
    hist = np.random.default_rng(0).integers(0, 256, (4, 64, 96, 3), dtype=np.uint8)
    act = np.asarray([0, 4, 4, 4, 4], dtype=np.int64)
    f1, ms1 = sample_frame(model, sampler, hist, act, 42, torch.device("cpu"))
    f2, ms2 = sample_frame(model, sampler, hist, act, 42, torch.device("cpu"))
    f3, _ = sample_frame(model, sampler, hist, act, 43, torch.device("cpu"))
    assert f1.shape == (64, 96, 3) and f1.dtype == np.uint8
    assert np.array_equal(f1, f2)
    assert not np.array_equal(f1, f3)
    assert ms1 >= 0.0 and ms2 >= 0.0


def test_headless_random_model_writes_mp4(tmp_path):
    model = _random_model()
    sampler = edm96.build_sampler(model, steps=2)
    frames = np.random.default_rng(1).integers(0, 256, (4, 64, 96, 3), dtype=np.uint8)
    out = tmp_path / "play.mp4"
    res = edm_play.run_headless(model, sampler, frames, np.zeros(5, dtype=np.int64), out,
                                seconds=0.5, scale=2, pace=False, measure=True,
                                checkpoint_step=7, checkpoint_name="testckpt", steps=2,
                                seed=0, device=torch.device("cpu"), max_ticks=4)
    assert out.is_file() and out.stat().st_size > 0
    assert res["frames"] == 4 and res["presented"] >= 4
    assert res["snapshot_p50_ms"] is not None and res["warm_p50_ms"] is not None
    assert np.isfinite(res["warm_p95_ms"])


def test_headless_cli_smoke(tmp_path):
    out = tmp_path / "cli.mp4"
    res = edm_play.main(["--headless", "--random-init", "--random-context", "--steps", "2",
                         "--seconds", "0.25", "--scale", "2", "--no-pace", "--measure",
                         "--device", "cpu", "--out", str(out)])
    assert res["frames"] == 4 and out.is_file() and out.stat().st_size > 0
    assert res["ckpt"] is None


def test_seed_from_clip_missing_predecessor_warns(tmp_path):
    frames = np.random.default_rng(0).integers(0, 256, (12, 64, 96, 3), dtype=np.uint8)
    actions = np.arange(12, dtype=np.uint8)
    (tmp_path / "shards").mkdir()
    (tmp_path / "actions").mkdir()
    np.save(tmp_path / "shards" / "clip.npy", frames)
    np.save(tmp_path / "actions" / "clip.npy", actions)
    f, act, meta = seed_from_clip(tmp_path / "shards" / "clip.npy", start=0)
    assert f.shape == (4, 64, 96, 3) and f.dtype == np.uint8
    assert act.shape == (5,)
    assert act[0] == 0 and meta["warning"] is not None       # neutral predecessor
    f2, act2, meta2 = seed_from_clip(tmp_path / "shards" / "clip.npy", start=3)
    assert np.array_equal(act2, np.asarray([2, 3, 4, 5, 6]))
    assert meta2["warning"] is None


@needs_data
def test_seed_from_dataset_alignment():
    frames, act, meta = seed_from_dataset(_real_root(), "train", seed=0)
    assert frames.shape == (4, 64, 96, 3) and frames.dtype == np.uint8
    assert act.shape == (5,)
    ds = edm96_train.Native96("train", "train", root=_real_root())
    run = ds.names.index(meta["run"])
    start = meta["start"]
    assert np.array_equal(act, ds.actions(run)[start - 1:start + 4].astype(np.int64))
    shard = np.asarray(ds.shard(run))
    assert np.array_equal(frames[0], shard[start])
