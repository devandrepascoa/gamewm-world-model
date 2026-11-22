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


def test_final_eval_runs_when_not_multiple_of_eval_every():
    from gamewm.train.loop import _should_eval, _should_test
    assert _should_eval(2500, 4001, 2500)
    assert _should_eval(4001, 4001, 2500)      # final step always evaluated
    assert not _should_eval(2400, 4001, 2500)
    assert _should_test(4001, 4001, 0)         # final test always
    assert not _should_test(2500, 4001, 0)     # no routine test by default
    assert _should_test(5000, 6000, 5000)
    assert not _should_test(2500, 6000, 5000)


def test_quality_repeat_last_identical_frame_mse_zero():
    from gamewm.scripts.quality_eval import repeat_last_mse
    ctx = torch.randn(1, 3, 16, 4, 4)
    gt = ctx[:, :, -1]
    assert repeat_last_mse(ctx, gt) < 1e-12
    with pytest.raises(AssertionError):
        repeat_last_mse(ctx, gt.unsqueeze(2))


def _committed_manifest():
    import json
    from pathlib import Path
    return json.loads(Path("reports/clips_short_12.json").read_text())


def _write_manifest(path, data):
    import json
    from pathlib import Path
    Path(path).write_text(json.dumps(data))


def test_quality_render_manifest_good_loads_all():
    from gamewm.scripts.quality_eval import _load_render_clips
    clips = _load_render_clips("reports/clips_short_12.json", split="val",
                               need=20, span=20)
    assert len(clips) == 12


def test_quality_render_manifest_wrong_split_rejected(tmp_path):
    from gamewm.scripts.quality_eval import _load_render_clips
    data = _committed_manifest()
    data["split"] = "test"
    path = tmp_path / "wrong_split.json"
    _write_manifest(path, data)
    with pytest.raises(SystemExit):
        _load_render_clips(str(path), split="val", need=20, span=20)


def test_quality_render_manifest_wrong_need_rejected(tmp_path):
    from gamewm.scripts.quality_eval import _load_render_clips
    data = _committed_manifest()
    data["need"] = 76
    path = tmp_path / "wrong_need.json"
    _write_manifest(path, data)
    with pytest.raises(SystemExit):
        _load_render_clips(str(path), split="val", need=20, span=20)


def test_quality_render_manifest_out_of_bounds_rejected(tmp_path):
    from gamewm.scripts.quality_eval import _load_render_clips
    data = _committed_manifest()
    data["clips"][0]["start"] = 999999999
    path = tmp_path / "oob.json"
    _write_manifest(path, data)
    with pytest.raises(SystemExit):
        _load_render_clips(str(path), split="val", need=20, span=20)


def test_quality_render_manifest_mask_violation_rejected(tmp_path):
    import numpy as np
    from pathlib import Path
    from gamewm.scripts.quality_eval import _load_render_clips
    data = _committed_manifest()
    clip = data["clips"][0]
    f = Path(clip["file"])
    root = Path(*f.parts[:f.parts.index("shards")])
    valid = np.load(root / "valid" / "val" / f.name, mmap_mode="r")
    span = 20
    bad = [s0 for s0 in range(0, max(1, len(valid) - span + 1))
           if not bool(valid[s0:s0 + span].all())]
    if not bad:
        pytest.skip("no mask-invalid start available in first clip")
    data["clips"] = [{"file": clip["file"], "start": int(bad[0]),
                      "run": clip.get("run", f.stem)}]
    path = tmp_path / "mask_bad.json"
    _write_manifest(path, data)
    with pytest.raises(SystemExit):
        _load_render_clips(str(path), split="val", need=20, span=20)


def test_seeded_shuffle_is_deterministic():
    from gamewm.scripts.evaluate import shuffle_actions
    a0 = torch.arange(8).view(1, 8)
    s1, p1 = shuffle_actions(a0, 7)
    s2, p2 = shuffle_actions(a0, 7)
    assert torch.equal(p1, p2) and torch.equal(s1, s2)
    _s3, p3 = shuffle_actions(a0, 8)
    assert not torch.equal(p1, p3)


def test_chunk_zero_reuses_shared_eps():
    from gamewm.scripts.evaluate import _chunk_eps
    gen = torch.Generator(device="cpu").manual_seed(3)
    eps0 = torch.full((1, 3, 4, 2, 2), 0.5)
    assert _chunk_eps(gen, 0, eps0, (1, 3, 4, 2, 2)) is eps0
    a = _chunk_eps(gen, 1, eps0, (1, 3, 4, 2, 2))
    gen2 = torch.Generator(device="cpu").manual_seed(3)
    b = _chunk_eps(gen2, 1, eps0, (1, 3, 4, 2, 2))
    assert torch.equal(a, b) and a.shape == (1, 3, 4, 2, 2)


def _mini_root(tmp_path):
    import numpy as np
    from pathlib import Path
    root = Path(tmp_path) / "data"
    for sub in ("shards/train", "valid/train", "valid/val", "actions/train"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    frames = np.random.randint(0, 255, (60, 36, 48, 3), np.uint8)
    np.save(root / "shards/train/run_idle.npy", frames)
    np.save(root / "valid/train/run_idle.npy", np.ones(60, np.int8))
    np.save(root / "valid/val/run_idle.npy", np.ones(60, np.int8))
    np.save(root / "actions/train/run_idle.npy", np.zeros(60, np.int8))
    frames2 = np.random.randint(0, 255, (60, 36, 48, 3), np.uint8)
    np.save(root / "shards/train/run_active.npy", frames2)
    np.save(root / "valid/train/run_active.npy", np.ones(60, np.int8))
    np.save(root / "actions/train/run_active.npy", np.ones(60, np.int8))
    return root


def _mini_dataset(root):
    from gamewm.data.dataset import WindowDataset
    return WindowDataset(str(root / "shards"), context=16, target=4,
                         files_split="train", valid_root=str(root / "valid"),
                         valid_split="train", actions_root=str(root / "actions"),
                         use_event_weights=False, use_dedup=False)


def test_periodic_test_schedule_is_independent_of_eval_grid():
    from gamewm.train.loop import _periodic_test_due, _should_eval
    end, ev, te = 6000, 2500, 1000
    due = {s: _periodic_test_due(s, end, te, _should_eval(s, end, ev))
           for s in range(1000, 7001, 1000)}
    assert due[1000] and due[2000] and due[3000] and due[4000]
    assert not due[5000]   # eval grid step handles the test
    assert not due[6000]   # final step handled by the eval branch


def test_manifest_action_offbyone_and_same_action_file(tmp_path):
    import json
    import numpy as np
    from pathlib import Path
    from gamewm.scripts.quality_eval import _load_render_clips
    root = _mini_root(tmp_path)
    clip = root / "shards/train/run_idle.npy"
    act = root / "actions/train/run_idle.npy"
    man = Path(tmp_path) / "man.json"
    man.write_text(json.dumps({"need": 20, "split": "val",
                               "clips": [{"file": str(clip), "start": 0,
                                          "run": "run_idle"}]}))
    np.save(act, np.zeros(19, np.int8))  # start0, C16,T4 -> exactly 19 rows needed
    clips = _load_render_clips(str(man), split="val", need=20, span=20)
    assert len(clips) == 1
    assert Path(clips[0]["actions"]) == act
    np.save(act, np.zeros(18, np.int8))
    with pytest.raises(SystemExit):
        _load_render_clips(str(man), split="val", need=20, span=20)


def test_idle_sampler_deterministic_and_resume_skip(tmp_path):
    from gamewm.data.dataset import WeightedWindowSampler
    ds = _mini_dataset(_mini_root(tmp_path))
    assert len(ds.idle_shard) > 0
    s1 = WeightedWindowSampler(ds, 8, 10, seed=0, idle_frac=0.25)
    b1 = list(s1)
    s2 = WeightedWindowSampler(ds, 8, 10, seed=0, idle_frac=0.25)
    assert list(s2) == b1
    n = len(ds.weights)
    assert any(i >= n for batch in b1 for i in batch)
    long = WeightedWindowSampler(ds, 8, 15, seed=0, idle_frac=0.25)
    b_long = list(long)
    s3 = WeightedWindowSampler(ds, 8, 10, seed=0, idle_frac=0.25, skip=5)
    assert list(s3) == b_long[5:15]  # resume replays the skipped batch/idle draws


def test_idle_sampler_survives_workers(tmp_path):
    from torch.utils.data import DataLoader
    from gamewm.data.dataset import WeightedWindowSampler
    ds = _mini_dataset(_mini_root(tmp_path))
    def collect():
        s = WeightedWindowSampler(ds, 8, 10, seed=0, idle_frac=0.25)
        dl = DataLoader(ds, batch_sampler=s, num_workers=2)
        out = []
        for x, a in dl:
            out.append((x.clone(), a.clone()))
            if len(out) == 3:
                break
        return out
    a = collect()
    b = collect()
    assert len(a) == len(b) == 3
    for (xa, aa), (xb, ab) in zip(a, b):
        assert torch.equal(xa, xb) and torch.equal(aa, ab)


def test_pipelines_pass_render_manifest():
    from pathlib import Path
    for name in ("scripts/pipeline_after_60k.sh", "scripts/pipeline_long5s.sh"):
        text = Path(name).read_text()
        assert "--render-clips-file reports/clips_short_12.json" in text, name


def test_idle_index_bounds_and_iteration(tmp_path):
    ds = _mini_dataset(_mini_root(tmp_path))
    n = len(ds.weights)
    m = len(ds.idle_shard)
    assert m > 0
    x, a = ds[0]
    assert a.dim() == 1
    ds[n - 1]
    ds[n]  # boundary high index is a valid idle row
    with pytest.raises(IndexError):
        ds[n + m]
    with pytest.raises(IndexError):
        ds[n + m + 5]
    assert sum(1 for _ in ds) == n + m  # iteration terminates at encoded bound


def test_flush_csv_row_is_durable_immediately(tmp_path):
    from gamewm.train.loop import _flush_csv_row
    pth = tmp_path / "test_metrics.csv"
    f = open(pth, "w", newline="")
    f.write("step,test_psnr\n")
    _flush_csv_row(f, [1000, "9.5"])
    assert "1000,9.5" in pth.read_text()  # visible before close
    f.close()


def test_periodic_test_row_written_before_checkpoint_save():
    from pathlib import Path
    src = Path("src/gamewm/train/loop.py").read_text()
    i_ckpt = src.index('if step % tn["ckpt_every"] == 0 or step >= end_step:')
    i_marker = src.index("periodic test row is written")
    i_periodic_write = src.index("_write_test_row(step, tl, tp, thh)")
    assert i_marker < i_ckpt
    assert i_periodic_write < i_ckpt
    # eval-driven test rows are written before the eval block's last.pt save
    i_eval_write = src.index("_write_test_row(step, tloss, tpsnr, th)")
    i_eval_save = src.index('_save(out / "last.pt"')
    assert i_eval_write < i_eval_save


def test_failed_fsync_propagates_and_blocks_checkpoint(monkeypatch, tmp_path):
    import errno
    from gamewm.train import loop as lp
    pth = tmp_path / "test_metrics.csv"
    f = open(pth, "w", newline="")
    f.write("step,test_psnr\n")
    def boom(fd):
        raise OSError(errno.EIO, "injected fsync failure")
    monkeypatch.setattr(lp.os, "fsync", boom)
    saved = []
    def checkpoint():
        saved.append(True)
    with pytest.raises(OSError):
        lp._flush_csv_row(f, [1000, "9.5"])
        checkpoint()
    assert saved == []
    f.close()


def test_failed_flush_propagates():
    import errno
    from gamewm.train.loop import _flush_csv_row
    class BadFile:
        def write(self, s):
            return len(s)
        def flush(self):
            raise OSError(errno.EIO, "injected flush failure")
        def fileno(self):
            return 1
    with pytest.raises(OSError):
        _flush_csv_row(BadFile(), [1, "x"])


def test_atomic_trim_preserves_original_on_crash(monkeypatch, tmp_path):
    import errno
    import csv
    from gamewm.train import loop as lp
    path = tmp_path / "metrics.csv"
    with path.open("w", newline="") as fh:
        cw = csv.writer(fh)
        cw.writerow(["step", "v"])
        for i in range(1, 11):
            cw.writerow([i, i * 2])
    original = path.read_text()
    def boom(src, dst):
        raise OSError(errno.EIO, "injected replace failure")
    monkeypatch.setattr(lp.os, "replace", boom)
    with pytest.raises(OSError):
        lp._trim_csv_to_step(path, 5)
    assert path.read_text() == original
    assert not path.with_name(path.name + ".tmp").exists()


def test_atomic_trim_normal(tmp_path):
    import csv
    from gamewm.train.loop import _trim_csv_to_step
    path = tmp_path / "metrics.csv"
    with path.open("w", newline="") as fh:
        cw = csv.writer(fh)
        cw.writerow(["step", "v"])
        for i in range(1, 11):
            cw.writerow([i, i * 2])
    _trim_csv_to_step(path, 5)
    rows = list(csv.reader(path.open()))
    assert rows[0] == ["step", "v"]
    assert [int(r[0]) for r in rows[1:]] == [1, 2, 3, 4, 5]


def test_no_dead_duplicate_dataset_len():
    from pathlib import Path
    import re
    src = Path("src/gamewm/data/dataset.py").read_text()
    class_block = src[src.index("class WindowDataset"):src.index("class WeightedWindowSampler")]
    assert len(re.findall(r"def __len__", class_block)) == 1


def _write_rows(path, rows, final_newline=True):
    lines = [",".join(str(x) for x in r) for r in rows]
    text = "\n".join(lines) + ("\n" if final_newline else "")
    path.write_text(text)


def test_trim_drops_interrupted_trailing_fragment(tmp_path):
    import csv
    from gamewm.train.loop import _trim_csv_to_step
    path = tmp_path / "metrics.csv"
    header = ["step", "val_psnr", "test_psnr"]
    rows = [header] + [[s, 1.0, 2.0] for s in range(1000, 10000, 1000)]
    _write_rows(path, rows)
    with path.open("a") as fh:
        fh.write("10000")  # half-written next row, no newline
    _trim_csv_to_step(path, 9000)
    out = list(csv.reader(path.open()))
    assert out[0] == header
    assert [int(r[0]) for r in out[1:]] == [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000]
    assert all(len(r) == 3 for r in out)


def test_trim_handles_final_line_without_newline(tmp_path):
    import csv
    from gamewm.train.loop import _trim_csv_to_step
    path = tmp_path / "test_metrics.csv"
    header = ["step", "test_psnr", "test_h1"]
    _write_rows(path, [header, [1000, 9.0, 9.1]], final_newline=False)
    _trim_csv_to_step(path, 2000)
    out = list(csv.reader(path.open()))
    assert out[0] == header and out[1][0] == "1000"


def test_trim_keeps_complete_boundary_row_and_drops_after(tmp_path):
    import csv
    from gamewm.train.loop import _trim_csv_to_step
    path = tmp_path / "log.csv"
    header = ["step", "loss", "lr"]
    rows = [header] + [[s, 0.5, 1e-4] for s in range(1000, 11000, 1000)]
    _write_rows(path, rows)
    _trim_csv_to_step(path, 9000)
    out = list(csv.reader(path.open()))
    assert [int(r[0]) for r in out[1:]] == [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000]
    assert out[-1][0] == "9000"  # boundary row kept


def test_trim_is_idempotent(tmp_path):
    from gamewm.train.loop import _trim_csv_to_step
    path = tmp_path / "metrics.csv"
    header = ["step", "v"]
    rows = [header] + [[s, s] for s in range(1000, 6000, 1000)]
    _write_rows(path, rows)
    _trim_csv_to_step(path, 3000)
    first = path.read_bytes()
    _trim_csv_to_step(path, 3000)
    assert path.read_bytes() == first


LEGACY_LOG_HEADER = ["step", "loss", "lr", "s_per_step", "grad_norm", "gpu_mem_mb",
                     "loss_ema"]
NEW_LOG_HEADER = LEGACY_LOG_HEADER + ["aux_loss", "aux_n", "depth_max"]


def _write_lines(path, lines):
    path.write_text("\n".join(lines) + "\n")


def test_trim_keeps_mixed_legacy_and_upgraded_rows(tmp_path):
    import csv
    from gamewm.train.loop import _trim_csv_to_step
    path = tmp_path / "log.csv"
    lines = [",".join(LEGACY_LOG_HEADER)]
    for s0 in range(1000, 6000, 1000):
        lines.append(",".join(str(x) for x in [s0] + [0.5] * 6))
    for s0 in range(6000, 10000, 1000):
        lines.append(",".join(str(x) for x in [s0] + [0.5] * 9))
    _write_lines(path, lines)
    _trim_csv_to_step(path, 9000)
    rows = list(csv.reader(path.open()))
    assert rows[0] == LEGACY_LOG_HEADER
    assert [int(r[0]) for r in rows[1:]] == list(range(1000, 10000, 1000))
    widths = {len(r) for r in rows[1:]}
    assert widths == {7, 10}
    assert rows[-1][0] == "9000"


def test_trim_mixed_schema_boundary(tmp_path):
    import csv
    from gamewm.train.loop import _trim_csv_to_step
    path = tmp_path / "log.csv"
    lines = [",".join(LEGACY_LOG_HEADER)]
    for s0 in range(1000, 6000, 1000):
        lines.append(",".join(str(x) for x in [s0] + [0.5] * 6))
    for s0 in range(6000, 10000, 1000):
        lines.append(",".join(str(x) for x in [s0] + [0.5] * 9))
    _write_lines(path, lines)
    _trim_csv_to_step(path, 7000)
    rows = list(csv.reader(path.open()))
    assert [int(r[0]) for r in rows[1:]] == [1000, 2000, 3000, 4000, 5000, 6000, 7000]


def test_trim_pure_new_schema(tmp_path):
    import csv
    from gamewm.train.loop import _trim_csv_to_step
    path = tmp_path / "log.csv"
    lines = [",".join(NEW_LOG_HEADER)]
    for s0 in range(1000, 6000, 1000):
        lines.append(",".join(str(x) for x in [s0] + [0.5] * 9))
    _write_lines(path, lines)
    _trim_csv_to_step(path, 5000)
    rows = list(csv.reader(path.open()))
    assert rows[0] == NEW_LOG_HEADER
    assert [int(r[0]) for r in rows[1:]] == [1000, 2000, 3000, 4000, 5000]


def test_trim_survives_unparseable_steps(tmp_path):
    import csv
    from gamewm.train.loop import _trim_csv_to_step
    path = tmp_path / "log.csv"
    lines = [",".join(LEGACY_LOG_HEADER),
             ",".join(str(x) for x in [1000] + [0.5] * 6),
             ",".join(str(x) for x in ["1e999"] + [0.5] * 6),
             ",".join(str(x) for x in ["nan"] + [0.5] * 6),
             ",".join([""] + ["0.5"] * 6),
             ",".join(str(x) for x in ["abc"] + [0.5] * 6),
             ",".join(str(x) for x in [2000] + [0.5] * 6)]
    _write_lines(path, lines)
    _trim_csv_to_step(path, 9000)  # must not raise
    rows = list(csv.reader(path.open()))
    assert [r[0] for r in rows[1:]] == ["1000", "2000"]


def test_trim_drops_unterminated_quoted_tail(tmp_path):
    import csv
    from gamewm.train.loop import _trim_csv_to_step
    path = tmp_path / "log.csv"
    lines = [",".join(LEGACY_LOG_HEADER)]
    for s0 in range(1000, 3000, 1000):
        lines.append(",".join(str(x) for x in [s0] + [0.5] * 6))
    path.write_text("\n".join(lines) + "\n3000,\"unterminated")
    _trim_csv_to_step(path, 9000)
    rows = list(csv.reader(path.open()))
    assert [r[0] for r in rows[1:]] == ["1000", "2000"]
    assert rows[0] == LEGACY_LOG_HEADER


def test_trim_removes_stale_tmp(tmp_path):
    import csv
    from gamewm.train.loop import _trim_csv_to_step
    path = tmp_path / "metrics.csv"
    header = ["step", "v"]
    _write_lines(path, [",".join(header)] + [f"{s0},1" for s0 in (1000, 2000)])
    stale = path.with_name(path.name + ".tmp")
    stale.write_text("garbage from a hard kill")
    _trim_csv_to_step(path, 1000)
    assert not stale.exists()
    rows = list(csv.reader(path.open()))
    assert [r[0] for r in rows[1:]] == ["1000"]
