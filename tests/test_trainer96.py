"""Tests for the native96 EDM trainer (src/gamewm/train/edm96_train.py).

All tests run on CPU (``--device cpu`` / ``GAMEWM_ALLOW_CPU=1``); the smoke + resume tests use the
real native dataset via ``GAMEWM_ROOT`` and are skipped when it is unavailable.
"""
import copy
import csv
import json
import os
import shutil
from pathlib import Path

import cv2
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
    edm96_train.main(common + ["--steps", "4", "--resume", "--allow-config-change"])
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


# ------------------------------------------------------------------ media artifacts (start policy)
_MEDIA_H = 8   # short horizon keeps the regression test fast (48 frames = 3 s in production)
MEDIA_DATA_SUBDIR = Path("data") / "supertux_l1_96_16"


def _synthetic_media_root(tmp_path):
    """Tiny 3-run native96-shaped test split: per-frame constant colours + sequential actions."""
    root = tmp_path / "synthetic_root"
    base = root / MEDIA_DATA_SUBDIR
    runs = {"a_run": 120, "b_run": 40, "c_run": 60}
    for name, n in runs.items():
        for sub in ("shards", "actions", "mixed"):
            (base / sub / "test").mkdir(parents=True, exist_ok=True)
        frames = np.empty((n, 64, 96, 3), np.uint8)
        for i in range(n):
            frames[i] = np.uint8((7 * i + 3) % 256)      # constant colour per frame index
        actions = (np.arange(n) % 12).astype(np.uint8)
        mixed = np.zeros(n, bool)
        mixed[2] = True                                  # inside the s0=1 window of every run
        mixed[30] = True
        np.save(base / "shards" / "test" / f"{name}.npy", frames)
        np.save(base / "actions" / "test" / f"{name}.npy", actions)
        np.save(base / "mixed" / "test" / f"{name}.npy", mixed)
    (base / "manifest.json").write_text(json.dumps(
        {"levels": [{"name": name, "split": "test", "frames": n} for name, n in runs.items()]}))
    return root


def _media_cfg(root, **kw):
    cfg = TrainConfig(data_root=str(root), media_horizon=_MEDIA_H, media_contexts=2)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _stub_sampler(monkeypatch, calls):
    """Record the (obs, act, noise_seed) each rollout step sends to the adapter."""
    def fake_sample(model, sampler, obs, act, noise_seed=None):
        calls.append({"act": act.detach().cpu().numpy().copy(), "noise_seed": noise_seed,
                      "obs": obs.detach().cpu().numpy().copy()})
        return obs[:, -1].clone()                        # deterministic "next frame"
    monkeypatch.setattr(edm96_train.edm96, "sample_next_frame", fake_sample)


def _require_ffmpeg():
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is required to write the media videos")


def test_write_media_starts_at_run_start_with_aligned_slots(tmp_path, monkeypatch):
    _require_ffmpeg()
    root = _synthetic_media_root(tmp_path)
    calls = []
    _stub_sampler(monkeypatch, calls)
    out = tmp_path / "run"
    edm96_train.write_media(torch.nn.Identity(), None, None, out, 500,
                            torch.device("cpu"), _media_cfg(root))
    man = json.loads((out / "samples" / "media_manifest.json").read_text())
    assert [c["name"] for c in man["contexts"]] == ["a_run", "b_run"]   # sorted, first eligible
    assert [c["s0"] for c in man["contexts"]] == [1, 1]                 # start of the run
    first = man["contexts"][0]
    assert first["frame_range"] == [1, 4 + _MEDIA_H]
    assert first["slot_range"] == [0, _MEDIA_H + 3]   # a[s0-1 .. s0+H+2]
    assert first["mixed_slots"] == 1                                    # mixed[2] only
    assert man["policy"]["start_mode"] == "start" and man["policy"]["mixed"] == "allow"
    # exact in-range guard (frames f[s0..s0+3+H], slots a[s0-1..s0+H+2])
    assert edm96_train._media_bounds_ok(1, _MEDIA_H, 5 + _MEDIA_H, 4 + _MEDIA_H)
    assert not edm96_train._media_bounds_ok(1, _MEDIA_H, 4 + _MEDIA_H, 4 + _MEDIA_H)
    # five-slot alignment: step j must send a[s0-1+j .. s0+3+j] (context slots + outgoing
    # action). The old bug sent a[s0-5+j .. s0-1+j], i.e. four frames too early.
    for ctx, entry in enumerate(man["contexts"]):
        ac = np.load(root / MEDIA_DATA_SUBDIR / "actions" / "test" / f"{entry['name']}.npy")
        s0 = entry["s0"]
        for j in range(_MEDIA_H):
            call = calls[ctx * _MEDIA_H + j]
            np.testing.assert_array_equal(
                call["act"][0], ac[s0 - 1 + j:s0 + 4 + j].astype(np.int64))
            assert call["noise_seed"] == 90000 + 500 + j + 17 * ctx
    # GT tiles are pixel-exact capture frames and generated frame j maps to frames[s0+4+j]
    grid = cv2.imread(str(out / "samples" / "step0000500_ctx0_3s_grid.png"))[:, :, ::-1]
    frames = np.load(root / MEDIA_DATA_SUBDIR / "shards" / "test" / "a_run.npy")
    idxs = [0, _MEDIA_H // 3, 2 * _MEDIA_H // 3, _MEDIA_H - 1]

    def _gt_tile(k):
        return grid[k * 128:(k + 1) * 128:2, 0:192:2]   # 4 GT|MODEL rows, 2x nearest

    for row, i in enumerate(idxs):
        np.testing.assert_array_equal(_gt_tile(row), frames[1 + 4 + i])
    # generated frame 0 is compared to GT frames[s0+4]; the context itself starts at frames[s0]
    np.testing.assert_array_equal(_gt_tile(0), frames[1 + 4])
    assert not np.array_equal(_gt_tile(0), frames[1 + 5])              # ... not the next frame
    obs0 = edm96.to_uint8(torch.from_numpy(calls[0]["obs"][0, 0])).permute(1, 2, 0).numpy()
    assert np.abs(obs0.astype(int) - frames[1].astype(int)).max() <= 1   # dataset frame at s0
    for suffix in ("compare_step0000500_ctx0_3s.mp4", "long_0000500_ctx0_3s.mp4",
                   "compare_step0000500_ctx1_3s.mp4", "long_0000500_ctx1_3s.mp4"):
        assert (out / "samples" / suffix).stat().st_size > 0, suffix


def test_write_media_contexts_are_checkpoint_independent(tmp_path, monkeypatch):
    _require_ffmpeg()
    root = _synthetic_media_root(tmp_path)
    calls = []
    _stub_sampler(monkeypatch, calls)
    seen = []
    for step in (500, 1500):
        out = tmp_path / f"run{step}"
        edm96_train.write_media(torch.nn.Identity(), None, None, out, step,
                                torch.device("cpu"), _media_cfg(root))
        man = json.loads((out / "samples" / "media_manifest.json").read_text())
        seen.append([(c["name"], c["s0"], c["mixed_slots"], c["frame_range"], c["slot_range"])
                     for c in man["contexts"]])
        assert (out / "samples" / f"compare_step{step:07d}_ctx0_3s.mp4").is_file()
    # same runs + frames + GT actions for both "checkpoints"
    assert seen[0] == seen[1]
    for a, b in zip(calls[:_MEDIA_H], calls[2 * _MEDIA_H:3 * _MEDIA_H]):
        np.testing.assert_array_equal(a["act"], b["act"])
        assert a["noise_seed"] != b["noise_seed"]         # only the sampler noise moves with step


def test_write_media_strict_and_random_modes(tmp_path, monkeypatch):
    _require_ffmpeg()
    root = _synthetic_media_root(tmp_path)
    calls = []
    _stub_sampler(monkeypatch, calls)
    out = tmp_path / "strict"
    edm96_train.write_media(torch.nn.Identity(), None, None, out, 500, torch.device("cpu"),
                            _media_cfg(root, media_contexts=1, media_mixed="require-unmixed"))
    strict = json.loads((out / "samples" / "media_manifest.json").read_text())["contexts"][0]
    # mixed[2] sits inside the window until s0-1 > 2 -> lowest unmixed start is s0 = 4
    assert strict["s0"] == 4 and strict["mixed_slots"] == 0
    # random mode is fixed-seed: identical clip/start at different steps (still comparable)
    picks = []
    for step in (500, 1500):
        out = tmp_path / f"rand{step}"
        edm96_train.write_media(torch.nn.Identity(), None, None, out, step, torch.device("cpu"),
                                _media_cfg(root, media_contexts=1, media_start_mode="random"))
        ctx = json.loads((out / "samples" / "media_manifest.json").read_text())["contexts"][0]
        picks.append((ctx["name"], ctx["s0"]))
        assert ctx["s0"] >= 1
    assert picks[0] == picks[1]


def test_resume_config_tuple_binds_dataset_and_schedule():
    cfg = edm96_train.TrainConfig(steps=100, out="/tmp/enforce")
    doc = edm96_train.config_doc(cfg)
    assert edm96_train._resume_config_diff(doc, copy.deepcopy(doc)) == []
    bad = copy.deepcopy(doc)
    bad["train"]["steps"] = 200
    assert "train.steps" in edm96_train._resume_config_diff(doc, bad)
    bad = copy.deepcopy(doc)
    bad["data"]["manifest_sha256"] = "0" * 64
    assert "data" in edm96_train._resume_config_diff(doc, bad)
    bad = copy.deepcopy(doc)
    bad["seed"] = 12345
    assert "seed" in edm96_train._resume_config_diff(doc, bad)
    bad = copy.deepcopy(doc)
    bad["train"]["gen_frac"] = 0.0
    assert "train.gen_frac" in edm96_train._resume_config_diff(doc, bad)
    ok = copy.deepcopy(doc)
    ok["train"]["ckpt_every"] = 999
    ok["train"]["media_horizon"] = 16
    ok["train"]["out"] = "/tmp/elsewhere"
    assert edm96_train._resume_config_diff(doc, ok) == []   # operational knobs stay free


@needs_data
def test_resume_refuses_schedule_change_without_flag(tmp_path, monkeypatch):
    monkeypatch.setenv("GAMEWM_ALLOW_CPU", "1")
    out = tmp_path / "refuse"
    common = ["--device", "cpu", "--out", str(out), "--micro-batch", "1",
              "--grad-accum", "1", "--log-every", "1", "--ckpt-every", "1",
              "--val-every", "1000"]
    edm96_train.main(common + ["--steps", "2"])
    with pytest.raises(SystemExit) as ei:
        edm96_train.main(common + ["--steps", "4", "--resume"])
    assert "resume refused" in str(ei.value)
    assert "train.steps" in str(ei.value)
    edm96_train.main(common + ["--steps", "4", "--resume", "--allow-config-change"])
    ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    assert ck["step"] == 4


@needs_data
def test_resume_parity_across_the_generated_boundary(tmp_path, monkeypatch):
    """Resuming from the last ordinary checkpoint must reproduce the uninterrupted run.

    Both runs use the same schedule (steps 4, phase_frac 0.5 -> boundary 2, gen_frac 1.0). The
    split run is seeded from the *step-2 checkpoint of the same run*, so no schedule field changes
    and no --allow-config-change is needed; steps 3-4 are generated-branch in both.
    """
    monkeypatch.setenv("GAMEWM_ALLOW_CPU", "1")
    common = ["--device", "cpu", "--micro-batch", "1", "--grad-accum", "1", "--log-every", "1",
              "--ckpt-every", "1", "--val-every", "1000", "--media-every", "1000",
              "--phase-frac", "0.5", "--gen-frac", "1.0", "--steps", "4"]
    full = tmp_path / "full"
    split = tmp_path / "split"
    split.mkdir()
    edm96_train.main(common + ["--out", str(full)])
    shutil.copy(full / "ckpt_0000002.pt", split / "last.pt")
    edm96_train.main(common + ["--out", str(split), "--resume"])

    def rows(d):
        return {int(r["step"]): (float(r["loss"]), r["phase"], r["branch"])
                for r in csv.DictReader(open(d / "log.csv"))}

    a, b = rows(full), rows(split)
    assert sorted(b) == [3, 4]
    assert a[3][1] == a[4][1] == "generated" and b[3][1] == b[4][1] == "generated"
    for step in (3, 4):
        assert b[step][0] == pytest.approx(a[step][0], abs=1e-6), (step, a[step], b[step])
        assert b[step][2] == a[step][2]


def test_write_media_emits_gt_and_short_clip(tmp_path, monkeypatch):
    """write_media also writes gt_* and a 2x GT|MODEL short loop (ctx0 only)."""
    _require_ffmpeg()
    root = _synthetic_media_root(tmp_path)
    _stub_sampler(monkeypatch, [])
    out = tmp_path / "run"
    edm96_train.write_media(torch.nn.Identity(), None, None, out, 500,
                            torch.device("cpu"), _media_cfg(root))
    smp = out / "samples"
    man = json.loads((smp / "media_manifest.json").read_text())
    n_short = min(12, _MEDIA_H)
    assert man["contexts"][0]["files"]["short"] == "short_0000500_ctx0_%df.mp4" % n_short
    assert man["contexts"][1]["files"]["short"] is None
    assert (smp / "gt_0000500_ctx0_3s.mp4").exists()
    assert (smp / "gt_0000500_ctx1_3s.mp4").exists()
    cap = cv2.VideoCapture(str(smp / man["contexts"][0]["files"]["short"]))
    try:
        assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 384
        assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 152
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == n_short
        assert abs(cap.get(cv2.CAP_PROP_FPS) - 16.0) < 0.01
    finally:
        cap.release()

    # unit: write_short_clip alone, head vs tail
    head = smp / "head_12f.mp4"
    edm96_train.write_short_clip(smp / man["contexts"][0]["files"]["compare"], head, n_frames=n_short)
    tail = smp / "tail_12f.mp4"
    edm96_train.write_short_clip(smp / man["contexts"][0]["files"]["compare"], tail,
                                 n_frames=n_short, from_end=True)
    for p in (head, tail):
        cap = cv2.VideoCapture(str(p))
        try:
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == n_short
            assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 384
        finally:
            cap.release()
