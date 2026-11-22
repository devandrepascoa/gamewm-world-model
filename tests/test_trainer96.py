"""Tests for the native96 EDM trainer (src/gamewm/train/edm96_train.py).

All tests run on CPU (``--device cpu`` / ``GAMEWM_ALLOW_CPU=1``); the smoke + resume tests use the
real native dataset via ``GAMEWM_ROOT`` and are skipped when it is unavailable.
"""
import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from gamewm.train import edm96_train
from gamewm.train.edm96_train import TrainConfig, config_doc, apply_smoke_defaults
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


def test_config_doc_has_dashboard_keys():
    cfg = TrainConfig(steps=1000, micro_batch=8, grad_accum=4)
    doc = config_doc(cfg)
    assert doc["train"]["steps"] == 1000
    assert doc["train"]["batch_size"] == 32
    assert doc["train"]["phase_boundary"] == 800
    assert doc["data"]["context"] == 4 and doc["data"]["target"] == 1
    assert doc["data"]["dataset"] == "supertux_l1_96_16"
    # model section is exactly the shared 96x64 five-slot config
    for k, v in edm96.DEFAULT_MODEL.items():
        assert doc["model"][k] == v
    assert doc["model"]["sigma_data"] == 0.5
    assert "train" in doc and "sigma" in doc and "sampler" in doc


def test_smoke_defaults_exercise_both_branches():
    cfg = apply_smoke_defaults(TrainConfig())
    assert cfg.steps == 3 and cfg.micro_batch == 2 and cfg.grad_accum == 1
    assert cfg.gen_micro_batch == 2 and cfg.gen_grad_accum == 1
    assert cfg.ckpt_every <= cfg.steps and cfg.val_every <= cfg.steps
    assert cfg.force_branch == "generated"


def test_history_corruption_rule():
    cfg = TrainConfig(history_sigma_max=0.06)
    rng = np.random.default_rng(0)
    torch_gen = torch.Generator().manual_seed(1)
    obs = torch.zeros(6, 4, 3, 2, 2)
    seen_corrupt = seen_clean = False
    for _ in range(20):
        corrupted, sh = edm96_train.history_corruption(obs, rng, torch_gen, cfg,
                                                       torch.device("cpu"))
        sh = sh.numpy()
        assert sh.shape == (6,)
        assert np.all(sh >= 0.0) and np.all(sh <= 0.06 + 1e-6)
        assert torch.equal(corrupted[:, 4:], obs[:, 4:])
        clean = sh == 0.0
        if clean.any():
            seen_clean = True
            assert torch.equal(corrupted[torch.from_numpy(clean)], obs[torch.from_numpy(clean)])
        if (~clean).any():
            seen_corrupt = True
            assert not torch.equal(corrupted[torch.from_numpy(~clean)],
                                   obs[torch.from_numpy(~clean)])
    assert seen_clean and seen_corrupt


@needs_data
def test_ordinary_micro_batch_contract():
    cfg = TrainConfig(micro_batch=2)
    ds = Native96("train", "train", root=_real_root())
    rng = np.random.default_rng(0)
    torch_gen = torch.Generator().manual_seed(0)
    dev = torch.device("cpu")
    seen = set()
    for _ in range(12):
        mb = edm96_train.ordinary_micro_batch(ds, cfg, rng, torch_gen, dev)
        seq = mb["seq_len"] - 4
        seen.add(seq)
        assert mb["obs_seq"].shape == (2, 4 + seq, 3, 64, 96)
        assert mb["act"].shape == (2, 4 + seq)
        assert mb["mask"].dtype == torch.bool and bool(mb["mask"].all())
        assert mb["sigma_hist"].shape == (2, seq)
        if seq == 2:
            # any window containing feedback uses sigma_h = 0 and no Gaussian corruption
            assert torch.all(mb["sigma_hist"] == 0)
            assert mb["branch"] == "feedback"
        else:
            assert bool((mb["sigma_hist"] >= 0).all())
            assert bool((mb["sigma_hist"] <= cfg.history_sigma_max + 1e-6).all())
            assert mb["branch"] == "ordinary"
    assert seen == {1, 2}


@needs_data
def test_generated_history_micro_batch():
    cfg = TrainConfig(gen_micro_batch=2)
    ds = Native96("train", "train", root=_real_root())
    model = edm96.build_denoiser(edm96.make_denoiser_config(), torch.device("cpu"))
    model.setup_training(edm96.make_sigma_training_config())
    sampler = edm96.build_sampler(model, steps=2)
    rng = np.random.default_rng(0)
    gen_rng = np.random.default_rng(1)
    dev = torch.device("cpu")
    for k in (1, 2):
        mb = edm96_train.generated_micro_batch(ds, cfg, sampler, model, rng, gen_rng, dev, k=k)
        assert mb["obs_seq"].shape == (2, 5, 3, 64, 96)
        assert mb["act"].shape == (2, 5)
        assert mb["sigma_hist"].shape == (2, 1)
        assert torch.all(mb["sigma_hist"] == 0)
        assert mb["branch"] == "generated" and mb["gen_k"] == k
        assert torch.isfinite(mb["obs_seq"]).all()


@needs_data
def test_smoke_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("GAMEWM_ALLOW_CPU", "1")
    out = tmp_path / "run"
    config = ["--smoke", "--device", "cpu", "--out", str(out)]
    edm96_train.main(config)
    for name in ("config.yaml", "log.csv", "metrics.csv", "runtime.json",
                 "last.pt", "final.pt", "ckpt_0000002.pt"):
        assert (out / name).is_file(), name
    doc = yaml.safe_load((out / "config.yaml").read_text())
    assert doc["train"]["steps"] == 3
    assert doc["model"]["num_steps_conditioning"] == 4
    rows = list(csv.DictReader(open(out / "log.csv")))
    assert len(rows) == 3
    assert [int(r["step"]) for r in rows] == [1, 2, 3]
    phases = {r["phase"] for r in rows}
    assert "generated" in phases  # smoke forces the post-boundary branch
    assert all(np.isfinite(float(r["loss"])) for r in rows)
    mrows = list(csv.DictReader(open(out / "metrics.csv")))
    assert len(mrows) >= 1
    assert all(np.isfinite(float(r["val_loss"])) for r in mrows)
    assert all(np.isfinite(float(r["val_psnr"])) for r in mrows)
    rt = json.loads((out / "runtime.json").read_text())
    assert rt["step"] == 3 and "s_per_step" in rt
    ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    assert ck["step"] == 3
    for key in ("model", "ema", "optimizer", "scaler", "rng", "config", "phase"):
        assert key in ck
    # EMA weights are loadable into a fresh model
    fresh = edm96.build_denoiser(edm96.make_denoiser_config())
    fresh.load_state_dict(ck["ema"])


@needs_data
def test_resume_continues_from_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("GAMEWM_ALLOW_CPU", "1")
    out = tmp_path / "resume"
    common = ["--device", "cpu", "--out", str(out), "--micro-batch", "1",
              "--grad-accum", "1", "--log-every", "1", "--ckpt-every", "1",
              "--val-every", "1000"]
    edm96_train.main(common + ["--steps", "2"])
    ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    assert ck["step"] == 2
    edm96_train.main(common + ["--steps", "4", "--resume"])
    ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    assert ck["step"] == 4
    rows = list(csv.DictReader(open(out / "log.csv")))
    assert [int(r["step"]) for r in rows] == [1, 2, 3, 4]
    assert np.isfinite(float(rows[-1]["loss"]))
    assert Path(out / "final.pt").is_file()


@needs_data
def test_probe_mode_prints_throughput_without_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setenv("GAMEWM_ALLOW_CPU", "1")
    out = tmp_path / "probe"
    summary = edm96_train.main(["--probe", "--steps", "2", "--micro-batch", "1",
                                "--grad-accum", "1", "--device", "cpu", "--out", str(out)])
    assert summary["steps_run"] == 2
    assert summary["mean_s_per_update"] > 0
    assert summary["peak_alloc_mb"] == 0.0 and summary["peak_reserved_mb"] == 0.0
    assert not list(Path(out).glob("ckpt_*.pt"))
    assert not (Path(out) / "last.pt").exists()
    # probe forces ordinary-only updates
    rows = list(csv.DictReader(open(Path(out) / "log.csv")))
    assert {r["branch"] for r in rows} == {"ordinary"}
