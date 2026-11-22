"""CPU regression tests for the action-control measurement system.

Covers the adversarial-review fixes:
  * same-observable player tracker (synthetic ground truth, camera compensation)
  * real-vs-shuffled positive control
  * UNEVALUATED propagation when the tracker/eligibility is not trustworthy
  * per-branch onset alignment verification (no LEFT-onset slicing)
  * bank_audit round-trip: scalar meta, filtered metadata counts, audit groups
  * shared per-chunk noise across actions
  * group-level (not row-level) accuracy

Run:  GAMEWM_ALLOW_CPU=1 python -m pytest tests/test_bank_scorer.py -q
or:   GAMEWM_ALLOW_CPU=1 python -m tests.test_bank_scorer
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gamewm.eval.action_observables import (  # noqa: E402
    StateObs, gate_decision, player_metrics, positive_control, shared_noise,
)
from gamewm.scripts.engine_bank import onset_check  # noqa: E402

H, W = 36, 48


def _bg(seed):
    # blocky high-contrast texture so camera phase-correlation is well posed
    rng = np.random.default_rng(seed)
    blocks = rng.integers(30, 220, (H // 4, W // 4, 3), dtype=np.uint8)
    return np.kron(blocks, np.ones((4, 4, 1), np.uint8))


def _draw_player(frame, cx, cy, color=(15, 15, 15), w=6, h=8):
    x0 = int(round(cx - w / 2))
    y0 = int(round(cy - h / 2))
    x0 = max(0, min(W - w, x0))
    y0 = max(0, min(H - h, y0))
    frame = frame.copy()
    frame[y0:y0 + h, x0:x0 + w] = color
    return frame


def make_clip(seed, dx_per_frame=0.0, dy_path=None, cam_dx=0.0, n=60):
    """Smooth background + black player; camera shift optional (background only)."""
    bg = _bg(seed)
    frames = []
    for k in range(n):
        shift = int(round(cam_dx * k))
        canvas = np.roll(bg, -shift, axis=1) if shift else bg.copy()
        if shift:
            canvas[:, -abs(shift):] = bg[:, :abs(shift)]
        dy = dy_path[k] if dy_path is not None else 0.0
        x = W / 2.0 + dx_per_frame * k - cam_dx * k
        y = 18.0 + dy
        frames.append(_draw_player(canvas, x, y))
    return np.stack(frames)


def _jump_path(n=60, up=0.35, hold=18):
    path = []
    for k in range(n):
        if k < hold:
            path.append(-up * k)
        elif k < 2 * hold:
            path.append(-up * hold + up * (k - hold))
        else:
            path.append(0.0)
    return path


def test_tracker_returns_well_formed_metrics():
    clip = make_clip(1, dx_per_frame=2.0)
    m = player_metrics(clip)
    for key in ("coverage", "valid", "camera_dx", "world_dx", "peak_up"):
        assert key in m
    assert 0.0 <= m["coverage"] <= 1.0
    if m["valid"]:
        assert np.isfinite(m["world_dx"]) and np.isfinite(m["peak_up"])


def test_lr_rule_requires_direction_and_amplitude():
    from gamewm.eval.action_observables import _lr_ok
    good_l = {"valid": True, "world_dx": -20.0}
    good_r = {"valid": True, "world_dx": 20.0}
    assert _lr_ok(good_l, good_r, -150.0, 150.0, 0.15) is True
    assert _lr_ok({"valid": True, "world_dx": 20.0}, good_r, -150.0, 150.0, 0.15) is False
    assert _lr_ok({"valid": True, "world_dx": -0.2}, good_r, -150.0, 150.0, 0.15) is False
    assert _lr_ok({"valid": False, "world_dx": 0.0}, good_r, -150.0, 150.0, 0.15) is None


def test_jump_rule_requires_excursion_above_noop():
    from gamewm.eval.action_observables import _jump_ok
    assert _jump_ok({"valid": True, "peak_up": 8.0, "peak_idx": 8},
                    {"valid": True, "peak_up": 0.5, "peak_idx": 3},
                    50.0, 0.0, 0.15) is True
    assert _jump_ok({"valid": True, "peak_up": 0.6, "peak_idx": 8},
                    {"valid": True, "peak_up": 0.5, "peak_idx": 3},
                    50.0, 0.0, 0.15) is False
    assert _jump_ok({"valid": True, "peak_up": 8.0, "peak_idx": 8},
                    {"valid": True, "peak_up": 7.0, "peak_idx": 3},
                    50.0, 0.0, 0.15) is False


def test_positive_control_rejects_inverted_footage(tmp_path):
    # real footage moves opposite to what telemetry implies: the tracker must NOT
    # be accepted as ground truth, and the probe must be UNEVALUATED.
    bank = _synthetic_bank(invert=True)
    p = _save(tmp_path, bank)
    pc, _ = positive_control(np.load(p, allow_pickle=True))
    assert pc["status"] == "UNEVALUATED", pc


def _synthetic_bank(n_states=58, swap_lr=False, noise_only=False, invert=False):
    ctx = np.zeros((n_states, 16, H, W, 3), np.uint8)
    left = np.zeros((n_states, 60, H, W, 3), np.uint8)
    right = np.zeros_like(left)
    jump = np.zeros_like(left)
    noop = np.zeros_like(left)
    for i in range(n_states):
        seed = 100 + i
        for k in range(16):
            ctx[i, k] = make_clip(seed, n=1)[0]
        if noise_only:
            rng = np.random.default_rng(seed)
            left[i] = rng.integers(0, 255, (60, H, W, 3), np.uint8)
            right[i] = left[i]
            jump[i] = left[i]
            noop[i] = left[i]
        else:
            left[i] = make_clip(seed, dx_per_frame=(0.4 if invert else -0.4))
            right[i] = make_clip(seed, dx_per_frame=(-0.4 if invert else 0.4))
            jump[i] = make_clip(seed, dy_path=_jump_path())
            noop[i] = make_clip(seed)
    if swap_lr:
        left, right = right, left
    n = n_states
    meta = {"states": n, "branch_len": 60, "context": 16, "px_per_unit": 0.15}
    return {
        "ctx": ctx, "prefix": np.arange(n) + 60, "branch": np.full(n, 20),
        "gt_dx_left": np.full(n, -150.0, np.float32),
        "gt_dx_right": np.full(n, 150.0, np.float32),
        "gt_jump": np.full(n, 50.0, np.float32),
        "gt_noop": np.zeros(n, np.float32),
        "state_x": np.arange(n, dtype=np.float32) * 10,
        "state_y": np.zeros(n, np.float32), "on_ground": np.ones(n, np.float32),
        "vel_x": np.zeros(n, np.float32),
        "frames_left": left, "frames_right": right,
        "frames_jump": jump, "frames_noop": noop,
        "audit_group": np.arange(n, dtype=np.int64),
        "audit_eligible": np.array([n], np.int64),
        "meta": np.array(json.dumps(meta)),
    }


def _save(tmp_path, payload, name="bank.npz"):
    p = tmp_path / name
    np.savez_compressed(p, **payload)
    return p


def test_positive_control_fails_on_shuffled_labels(tmp_path):
    bank = _synthetic_bank(swap_lr=True)
    p = _save(tmp_path, bank)
    pc, _ = positive_control(np.load(p, allow_pickle=True))
    assert pc["lr_real_pass_rate"] < 0.8, pc
    assert pc["status"] == "UNEVALUATED", pc


def test_positive_control_fails_when_tracker_cannot_see_player(tmp_path):
    bank = _synthetic_bank(noise_only=True)
    p = _save(tmp_path, bank)
    pc, _ = positive_control(np.load(p, allow_pickle=True))
    assert pc["status"] == "UNEVALUATED", pc


def test_gate_decision_unevaluated_without_positive_control():
    pc = {"status": "UNEVALUATED", "reason": "real positive control failed"}
    rows = [StateObs(i, i, -100, 100, 50, 0, 0.15, {}, lr_correct=True,
                     jump_correct=True) for i in range(60)]
    d = gate_decision(rows, pc)
    assert d["status"] == "UNEVALUATED"


def test_gate_decision_group_level_evaluated():
    pc = {"status": "OK", "reason": ""}
    rows = []
    for i in range(60):
        for dup in range(4):  # duplicate rows must not inflate confidence
            rows.append(StateObs(i * 10 + dup, i, -100, 100, 50, 0, 0.15,
                                 {}, lr_correct=True, jump_correct=True))
    d = gate_decision(rows, pc)
    assert d["status"] == "EVALUATED", d
    assert d["pass"] is True
    assert d["probes"]["left_right"]["n_groups"] == 60


def test_gate_decision_unevaluated_below_min_groups():
    pc = {"status": "OK", "reason": ""}
    rows = [StateObs(i, i, -100, 100, 50, 0, 0.15, {}, lr_correct=True,
                     jump_correct=True) for i in range(20)]
    d = gate_decision(rows, pc)
    assert d["status"] == "UNEVALUATED"


def _teles(P=20, starts=None, prefix_jitter=None, n=122):
    """Build four telemetry arrays with prefix RIGHT->NOOP then a branch mask.

    Convention matches the engine: the action logged at frame f drives f -> f+1,
    so the first frame whose logged action is the branch mask is the onset.
    """
    starts = starts or {"left": P + 1, "right": P + 1, "jump": P + 1}
    xs = [i * 2.0 for i in range(n)]
    teles = {}
    for tag, mask in (("left", 1), ("right", 2), ("jump", 4), ("noop", 0)):
        acts = [0] * n
        for f in range(1, P + 1):
            acts[f] = 2 if f <= P - 20 else 0
        if tag != "noop":
            for f in range(starts[tag], min(n, starts[tag] + 45)):
                acts[f] = mask
        x = list(xs)
        if prefix_jitter and tag in prefix_jitter:
            x[prefix_jitter[tag]] += 25.0
        t = np.zeros((n, 4), np.float32)
        t[:, 0] = x
        t[:, 1] = 18.0
        t[:, 2] = 1.0
        t[1:, 3] = acts[:n - 1]
        teles[tag] = t
    return teles


def test_onset_check_accepts_aligned_branches():
    teles = _teles()
    res = onset_check(teles, 60, 20)
    assert res is not None
    assert res["left"] == 22 and res["right"] == 22 and res["jump"] == 22
    assert res["noop"] == res["left"]


def test_onset_check_rejects_prefix_divergence():
    teles = _teles(prefix_jitter={"right": 10})
    assert onset_check(teles, 60, 20) is None


def test_onset_check_rejects_misaligned_onsets():
    teles = _teles(starts={"left": 21, "right": 27, "jump": 21})
    assert onset_check(teles, 60, 20) is None


def _run_audit(tmp_path, bank_path, out_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    env["GAMEWM_ALLOW_CPU"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "gamewm.scripts.bank_audit",
         "--bank", str(bank_path), "--write-distinct", str(out_path)],
        capture_output=True, text=True, env=env, cwd=str(ROOT))


def test_bank_audit_roundtrip_updates_metadata(tmp_path):
    bank = _synthetic_bank(n_states=58)
    p = _save(tmp_path, bank)
    out = tmp_path / "distinct.npz"
    r = _run_audit(tmp_path, p, out)
    assert r.returncode == 0, r.stderr
    z = np.load(out, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    assert int(meta["states"]) == int(z["ctx"].shape[0])
    assert int(meta["source_states"]) == 58
    assert int(z["audit_group"].shape[0]) == 58
    assert int(z["audit_eligible"][0]) == int(z["ctx"].shape[0])
    for tag in ("left", "right", "jump", "noop"):
        assert int(z[f"frames_{tag}"].shape[0]) == int(z["ctx"].shape[0])


def test_bank_audit_crash_on_scalar_meta_is_fixed(tmp_path):
    bank = _synthetic_bank(n_states=58)
    assert np.asarray(bank["meta"]).shape == ()  # the former crash case
    p = _save(tmp_path, bank)
    out = tmp_path / "distinct2.npz"
    r = _run_audit(tmp_path, p, out)
    assert r.returncode == 0, r.stderr
    assert out.exists()


def test_bank_audit_flags_insufficient_distinct(tmp_path):
    bank = _synthetic_bank(n_states=58)
    for key in ("frames_left", "frames_right", "frames_jump", "frames_noop"):
        bank[key] = np.repeat(bank[key][:1], 58, axis=0)
    bank["ctx"] = np.repeat(bank["ctx"][:1], 58, axis=0)
    bank["state_x"] = np.zeros(58, np.float32)
    p = _save(tmp_path, bank)
    out = tmp_path / "distinct3.npz"
    r = _run_audit(tmp_path, p, out)
    assert r.returncode == 2, (r.returncode, r.stdout[-500:], r.stderr[-500:])
    z = np.load(out, allow_pickle=True)
    assert int(json.loads(str(z["meta"]))["states"]) == 1


def test_shared_noise_same_for_all_actions_and_seeded():
    import torch
    eps = shared_noise(4, 5, (1, 3, 4, 8, 8), seed=11)
    assert len(eps) == 5
    eps2 = shared_noise(4, 5, (1, 3, 4, 8, 8), seed=11)
    for a, b in zip(eps, eps2):
        assert torch.equal(a, b)
    eps3 = shared_noise(4, 5, (1, 3, 4, 8, 8), seed=12)
    assert not torch.equal(eps[0], eps3[0])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_camera_sign_convention():
    from gamewm.eval.action_observables import world_coords
    import numpy as np
    # rightward camera pan => image content shift is NEGATIVE (content moves left)
    xs = np.array([10.0, 8.0, 6.0])          # player image x moving left
    cam = np.array([0.0, -2.0, -4.0])        # cumulative content shift
    wx, _ = world_coords(xs, np.zeros(3), cam, np.zeros(3))
    assert np.allclose(wx, [10.0, 10.0, 10.0])  # fixed in the world
    # adding (old bug) would give [10,6,2] -> false world motion
    assert not np.allclose(xs + cam, wx)


def test_jump_timing_and_amplitude_bounds():
    from gamewm.eval.action_observables import _jump_ok
    good = {"valid": True, "peak_up": 8.0, "peak_idx": 10}
    noop = {"valid": True, "peak_up": 0.5, "peak_idx": 3}
    assert _jump_ok(good, noop, 50.0, 0.0, 0.15) is True
    assert _jump_ok({"valid": True, "peak_up": 8.0, "peak_idx": 40}, noop,
                    50.0, 0.0, 0.15) is False
    assert _jump_ok({"valid": True, "peak_up": 80.0, "peak_idx": 5}, noop,
                    50.0, 0.0, 0.15) is False


def test_positive_control_requires_audit_groups_and_measurable_groups(tmp_path):
    bank = _synthetic_bank(n_states=58)
    del bank["audit_group"]
    p = _save(tmp_path, bank, "nogroup.npz")
    pc, _ = positive_control(np.load(p, allow_pickle=True))
    assert pc["status"] == "UNEVALUATED"
    assert "audit_group" in pc.get("reason", "")
    # audited bank but only one group's branches carry trackable motion
    bank2 = _synthetic_bank(n_states=58)
    for key in ("frames_left", "frames_right", "frames_jump", "frames_noop"):
        bank2[key][1:] = bank2[key][:1]
    bank2["gt_dx_left"][1:] = -1000.0
    p2 = _save(tmp_path, bank2, "onegroup.npz")
    pc2, _ = positive_control(np.load(p2, allow_pickle=True))
    assert pc2["status"] == "UNEVALUATED", pc2
    assert pc2["measurable_lr_groups"] < 50


def test_audit_group_aligned_to_filtered_rows(tmp_path):
    bank = _synthetic_bank(n_states=58)
    p = _save(tmp_path, bank)
    out = tmp_path / "distinct_group.npz"
    r = _run_audit(tmp_path, p, out)
    assert r.returncode == 0, r.stderr
    z = np.load(out, allow_pickle=True)
    n_rows = int(z["ctx"].shape[0])
    assert int(z["audit_group"].shape[0]) == n_rows
    assert int(z["audit_group_source"].shape[0]) == 58
    man = json.loads((tmp_path / "distinct_group.npz.frozen.json").read_text())
    assert man["states"] == n_rows
    assert "sha256" in man


def test_action_bank_rejects_empty_train_split():
    from gamewm.data.action_bank import ActionBankDataset
    import tempfile
    bank = _synthetic_bank(n_states=10)
    bank["audit_group"] = np.zeros(10, dtype=np.int64)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "b.npz"
        np.savez_compressed(path, **bank)
        try:
            ActionBankDataset(str(path), context=16, target=4,
                              holdout_groups=[0])
        except ValueError:
            return
        raise AssertionError("empty training split must raise")


def test_certified_scoring_path_uses_masks_and_reports_evaluated(tmp_path, monkeypatch):
    import gamewm.scripts.engine_bank as eb
    from gamewm.eval import action_observables as ao

    bank = _synthetic_bank(n_states=58)
    path = tmp_path / "certified.npz"
    np.savez_compressed(path, **bank)
    import hashlib, json
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "certified.npz.frozen.json").write_text(json.dumps(
        {"sha256": sha, "states": 58, "n_groups": 58,
         "positive_control": {"status": "OK"}}))

    real_metrics = {"left": {"valid": True, "world_dx": -20.0,
                             "peak_up": 0.0, "coverage": 0.9, "peak_idx": 0,
                             "camera_dx": 0.0, "camera_dy": 0.0},
                    "right": {"valid": True, "world_dx": 20.0,
                              "peak_up": 0.0, "coverage": 0.9, "peak_idx": 0,
                              "camera_dx": 0.0, "camera_dy": 0.0},
                    "jump": {"valid": True, "world_dx": 0.0,
                             "peak_up": 8.0, "coverage": 0.9, "peak_idx": 10,
                             "camera_dx": 0.0, "camera_dy": 0.0},
                    "noop": {"valid": True, "world_dx": 0.0,
                             "peak_up": 0.5, "coverage": 0.9, "peak_idx": 2,
                             "camera_dx": 0.0, "camera_dy": 0.0}}
    rows_real = [ao.StateObs(state_id=i, group=i, gt_dx_left=-150.0,
                             gt_dx_right=150.0, gt_jump=50.0, gt_noop=0.0,
                             scale=0.15, real=real_metrics, eligible_lr=True,
                             eligible_jump=True, lr_correct=True,
                             jump_correct=True) for i in range(58)]
    pc_ok = {"status": "OK", "reason": "", "eligible_lr_groups": 58,
             "eligible_jump_groups": 58, "measurable_lr_groups": 58,
             "measurable_jump_groups": 58}
    def fake_pc(_bank):
        return pc_ok, rows_real
    monkeypatch.setattr(eb, "positive_control", fake_pc)

    class FakeModel:
        def __init__(self): pass
        def to(self, d): return self
        def load_state_dict(self, sd): return None
        def eval(self): return self
    import gamewm.train.loop as loop
    monkeypatch.setattr(loop, "build_model", lambda cfg: FakeModel())
    monkeypatch.setattr(eb, "require_accelerator", lambda name="x": __import__("torch").device("cpu"))
    monkeypatch.setattr(eb.torch, "load", lambda *a, **k: {
        "ema": {"x": 1}, "model": None,
        "cfg": {"data": {"context": 16, "target": 4},
                "model": {"res": [36, 48], "patch": [4, 6, 6], "dim": 64,
                          "depth": 2, "heads": 2, "in_ch": 9,
                          "action_embed": True}}})
    left = make_clip(11, dx_per_frame=-3.0)
    right = make_clip(12, dx_per_frame=3.0)
    jump = make_clip(13, dy_path=[-1.2 * min(k, 15) for k in range(60)])
    noop = make_clip(14)
    frames = {"left": left, "right": right, "jump": jump, "noop": noop}
    monkeypatch.setattr(eb, "probe_rollouts",
                        lambda model, ctx, actions, chunks, T, dev, eps: frames[
                            "left" if int(actions[0, 0]) == 1 else
                            "right" if int(actions[0, 0]) == 2 else
                            "jump" if int(actions[0, 0]) == 4 else "noop"])
    outp = tmp_path / "gate.md"
    class A:
        bank = str(path); ckpt = "unused.pt"; out = str(outp)
    eb.score(A)
    md = outp.read_text()
    assert "UNEVALUATED" not in md
    assert "gate status: **EVALUATED**" in md


def _fake_repo(tmp_path, audit_rc="2"):
    import shutil
    import pathlib
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / ".venv/bin").mkdir(parents=True)
    (repo / "reports").mkdir(parents=True)
    repo.joinpath(".venv/bin/python").write_text(
        "#!/bin/bash\n"
        "args=\"$*\"\n"
        "case \"$args\" in\n"
        "  *engine_bank*build*) exit 0;;\n"
        f"  *bank_audit*) exit {audit_rc};;\n"
        "  *) mkdir -p reports; echo \"harness UNEVALUATED\" > reports/action_gate_UNEVALUATED.txt; exit 3;;\n"
        "esac\n")
    repo.joinpath(".venv/bin/python").chmod(0o755)
    build = pathlib.Path(ROOT / "scripts/build_banks_v10.sh").read_text()
    build = build.replace("G=/home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm",
                          f"G={repo}")
    (repo / "scripts/build_banks_v10.sh").write_text(build)
    pipeline = pathlib.Path(ROOT / "scripts/pipeline3_action.sh").read_text()
    pipeline = pipeline.replace("/home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm",
                                str(repo))
    pipeline = pipeline.replace("bash /tmp/build_banks_v10.sh",
                                f"bash {repo}/scripts/build_ok.sh")
    (repo / "scripts/pipeline3_action.sh").write_text(pipeline)
    (repo / "scripts/build_ok.sh").write_text("#!/bin/bash\nexit 0\n")
    (repo / "scripts/build_ok.sh").chmod(0o755)
    return repo


def test_build_banks_insufficient_marker_survives_set_e(tmp_path):
    import subprocess
    repo = _fake_repo(tmp_path, audit_rc="2")
    r = subprocess.run(["bash", str(repo / "scripts/build_banks_v10.sh")],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode != 0
    assert (repo / "reports/bank_train_INSUFFICIENT.txt").exists(), r.stdout + r.stderr


def test_pipeline3_rc3_writes_marker_and_done(tmp_path):
    import subprocess, os, pathlib
    repo = _fake_repo(tmp_path, audit_rc="2")
    env = dict(os.environ)
    log = pathlib.Path("/tmp/pipeline_after_60k.log")
    if not log.exists() or "PIPELINE_DONE" not in log.read_text(errors="ignore"):
        log.write_text("PIPELINE_DONE\n")
    r = subprocess.run(["bash", str(repo / "scripts/pipeline3_action.sh")],
                       capture_output=True, text=True, timeout=180, env=env,
                       cwd=str(repo))
    out = r.stdout + r.stderr
    assert (repo / "reports/action_gate_UNEVALUATED.txt").exists(), out
    assert "PIPELINE3_DONE" in out, out
    assert r.returncode == 0, out
