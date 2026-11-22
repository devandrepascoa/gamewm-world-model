"""CPU regression tests for trainer/eval correctness fixes."""
from collections import deque

import numpy as np
import pytest
import torch


def _mk(tmp_path, name):
    p = tmp_path / name
    p.write_bytes(b"x")
    return p


def test_rotate_checkpoints_deletes_oldest(tmp_path):
    from gamewm.train.loop import _rotate_checkpoints
    files = [_mk(tmp_path, f"ckpt_{i:07d}.pt") for i in range(1, 6)]
    recent = deque(files)
    removed = _rotate_checkpoints(recent, 3)
    assert len(recent) == 3
    assert [p.name for p in recent] == [f"ckpt_{i:07d}.pt" for i in (3, 4, 5)]
    assert len(removed) == 2
    assert not files[0].exists() and not files[1].exists()
    assert files[2].exists() and files[4].exists()


def test_resume_requires_checkpoint(tmp_path):
    from gamewm.train.loop import _require_resume_ckpt
    missing = tmp_path / "last.pt"
    with pytest.raises(SystemExit):
        _require_resume_ckpt(True, missing)
    _require_resume_ckpt(False, missing)
    _mk(tmp_path, "last.pt")
    _require_resume_ckpt(True, missing)


def test_repeat_baseline_identical_frame_mse_zero():
    from gamewm.scripts.evaluate import repeat_prediction
    ctx = torch.randn(1, 3, 16, 4, 4)
    last = repeat_prediction(ctx)
    assert last.shape == (1, 3, 4, 4)
    gt = last.unsqueeze(2).expand(-1, -1, 4, -1, -1)
    rep = last.unsqueeze(2).expand(-1, -1, 4, -1, -1)
    mse = ((rep - gt) ** 2).mean().item()
    assert mse < 1e-12


def test_psnr_has_no_30db_cap():
    from gamewm.scripts.quality_eval import psnr_mse, psnr_unit
    assert psnr_unit(1e-6) > 30.0
    assert abs(psnr_unit(1e-6) - 60.0) < 1e-6
    assert psnr_mse(1e-6) > 30.0


def test_summary_uses_5s_band_keys():
    from gamewm.scripts.report_summary import lookup_band
    agg = {"bands": {
        "drift": {"free_mse": 0.05, "reset_mse": 0.01, "free_over_reset": 5.0,
                  "horizons": list(range(40, 61))},
        "h40_h60": {"gain_ci": [0.1, 0.2]},
        "drift_5s": {"free_mse": 0.09, "reset_mse": 0.02, "free_over_reset": 4.5,
                     "horizons": list(range(80, 101))},
        "h80_h100": {"gain_ci": [0.03, 0.05]},
    }}
    s5 = lookup_band(agg, "5s")
    s3 = lookup_band(agg, "3s")
    assert s5["evaluated"] and s5["free_mse"] == pytest.approx(0.09)
    assert s5["horizons"] == list(range(80, 101))
    assert s3["free_mse"] == pytest.approx(0.05)
    missing = lookup_band({"bands": {}}, "5s")
    assert missing["evaluated"] is False


def test_control_gate_passes_steps(monkeypatch):
    from gamewm.scripts import control_gate as cg
    rec = {}

    def fake_sample(model, ctx, steps=1, actions=None, eps=None):
        rec["steps"] = steps
        rec["eps"] = eps
        return torch.zeros(ctx.shape[0], 3, 4, ctx.shape[-2], ctx.shape[-1])

    monkeypatch.setattr(cg, "sample_chunk", fake_sample)
    ctx = torch.zeros(1, 3, 16, 4, 4)
    actions = torch.zeros(4, dtype=torch.long)
    out = cg.branch_rollout(None, ctx, actions, 1, 4, torch.device("cpu"),
                            seed=1, steps=7)
    assert rec["steps"] == 7
    assert rec["eps"] is not None
    assert out.shape[0] == 1


def test_rng_isolate_preserves_global_state():
    from gamewm.train.loop import _rng_isolate
    torch.manual_seed(0)
    before = torch.get_rng_state().clone()
    _rng_isolate(lambda: torch.randn(16))
    assert torch.equal(torch.get_rng_state(), before)
    np.random.seed(0)
    np_before = np.random.get_state()[1].copy()
    _rng_isolate(lambda: np.random.rand(8))
    assert np.array_equal(np.random.get_state()[1], np_before)


def test_short_manifest_is_representative():
    import json
    from pathlib import Path
    man = json.loads(Path("reports/clips_short_12.json").read_text())
    assert man["need"] == 20
    assert len(man["clips"]) == 12
    fams = set()
    for c in man["clips"]:
        toks = Path(c["run"]).stem.split("_")
        fams.add(toks[2] if len(toks) > 2 and toks[0] == "runs" else toks[0])
    assert len(fams) >= 8, fams
