"""Tests for the live dashboard media layout (src/gamewm/scripts/dashboard.py)."""
from pathlib import Path

from gamewm.scripts import dashboard


def _run_with_media(ckpt: Path, name="run_a", step=500):
    run = ckpt / name
    smp = run / "samples"
    smp.mkdir(parents=True)
    (run / "log.csv").write_text("step,loss,loss_ema,lr,s_per_step\n%d,1.0,1.0,1e-4,0.1\n" % step)
    names = [
        "compare_step%07d_ctx0_3s.mp4" % step,
        "long_%07d_ctx0_3s.mp4" % step,
        "gt_%07d_ctx0_3s.mp4" % step,
        "short_%07d_ctx0_12f.mp4" % step,
        "step%07d_ctx0_3s_grid.png" % step,
        "compare_step%07d_ctx1_3s.mp4" % step,
        "long_%07d_ctx1_3s.mp4" % step,
        "train_gt_%07d_ctx0_3s.mp4" % step,
        "step%07d_ctx0_3s_grid.png" % 100,
    ]
    for n in names:
        (smp / n).write_bytes(b"x")
    return run, smp


def test_discover_latest_pairing_and_short(tmp_path, monkeypatch):
    ckpt = tmp_path / "ckpt"
    _, smp = _run_with_media(ckpt, step=500)
    # an older step must lose to the newest compare step
    for n in ["compare_step0000100_ctx0_3s.mp4", "long_0000100_ctx0_3s.mp4",
              "gt_0000100_ctx0_3s.mp4", "short_0000100_ctx0_12f.mp4"]:
        (smp / n).write_bytes(b"x")
    monkeypatch.setattr(dashboard, "CKPT", ckpt)
    runs = dashboard.discover()
    assert [r["name"] for r in runs] == ["run_a"]
    r = runs[0]
    assert r["latest"]["step"] == 500
    assert r["latest"]["gt"] == "gt_0000500_ctx0_3s.mp4"
    assert r["latest"]["long"] == "long_0000500_ctx0_3s.mp4"
    assert r["latest"]["compare"] == "compare_step0000500_ctx0_3s.mp4"
    assert r["latest"]["short"] == "short_0000500_ctx0_12f.mp4"
    assert r["latest"]["grid"] == "step0000500_ctx0_3s_grid.png"
    assert r["short"] == "short_0000500_ctx0_12f.mp4"
    # shorts never leak into the comparison history row; counts stay capped
    assert not any(v.startswith("short_") for v in r["videos"])
    assert len(r["videos"]) <= 6 and len(r["longs"]) <= 6 and len(r["samples"]) <= 8
    # media_sig tracks every rendered name (incl. the short + latest trio)
    for n in ("short_0000500_ctx0_12f.mp4", "gt_0000500_ctx0_3s.mp4",
              "long_0000500_ctx0_3s.mp4", "compare_step0000500_ctx0_3s.mp4"):
        assert n in r["media_sig"]


def test_media_index_ctx0_only(tmp_path):
    for n in ["compare_step0000200_ctx0_3s.mp4", "compare_step0000200_ctx1_3s.mp4",
              "short_0000200_ctx0_16f.mp4", "long_0000200_ctx0_3s.mp4"]:
        (tmp_path / n).write_bytes(b"")
    idx = dashboard._media_index(tmp_path)
    assert idx[200]["compare"] == "compare_step0000200_ctx0_3s.mp4"
    assert idx[200]["short"] == "short_0000200_ctx0_16f.mp4"
    assert idx[200]["gt"] is None
    assert idx[200]["grid"] is None
    assert sorted(idx) == [200]


def test_page_has_latest_and_short_layout():
    page = dashboard.PAGE
    for marker in ('id="latest"', 'id="short"', 'id="latestep"', 'class="hist"',
                   "GT reference (3 s)", "GT (left) v model (right)"):
        assert marker in page
    # the old standalone GT gallery is gone
    assert 'id="gts"' not in page


def test_dashboard_keeps_heun_history_separate_from_deployment(tmp_path, monkeypatch):
    run = tmp_path / "vae96_world"
    run.mkdir()
    (run / "config.yaml").write_text("model: vae96_world\n")
    (run / "metrics.csv").write_text(
        "step,rollout_psnr,rollout_deploy_psnr,rollout_heun_psnr\n500,20.0,,\n1000,21.0,27.0,21.0\n"
    )
    monkeypatch.setattr(dashboard, "CKPT", tmp_path)
    found, = dashboard.discover()
    assert found["deploy_roll_series"] == [[1000, 27.0]]
    assert found["heun_roll_series"] == [[500, 20.0], [1000, 21.0]]
