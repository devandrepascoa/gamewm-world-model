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
import torch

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
    assert _jump_ok({"valid": True, "apex_ok": True, "peak_up": 8.0, "peak_up_abs": 8.0, "peak_idx": 8},
                    {"valid": True, "peak_up": 0.5, "peak_idx": 3},
                    50.0, 0.0, 0.15) is True
    assert _jump_ok({"valid": True, "apex_ok": True, "peak_up": 0.6, "peak_up_abs": 0.6, "peak_idx": 8},
                    {"valid": True, "peak_up": 0.5, "peak_idx": 3},
                    50.0, 0.0, 0.15) is False
    assert _jump_ok({"valid": True, "apex_ok": True, "peak_up": 8.0, "peak_up_abs": 8.0, "peak_idx": 8},
                    {"valid": True, "peak_up": 7.0, "peak_up_abs": 7.0, "peak_idx": 3},
                    50.0, 0.0, 0.15) is False


def test_positive_control_rejects_inverted_footage(tmp_path):
    # real footage moves opposite to what telemetry implies: the tracker must NOT
    # be accepted as ground truth, and the probe must be UNEVALUATED.
    bank = _synthetic_bank(invert=True)
    p = _save(tmp_path, bank)
    pc, _ = positive_control(np.load(p, allow_pickle=True))
    assert pc["status"] == "UNEVALUATED", pc


def _synthetic_bank(n_states=58, swap_lr=False, noise_only=False, invert=False, pan_only=False):
    ctx = np.zeros((n_states, 16, H, W, 3), np.uint8)
    left = np.zeros((n_states, 60, H, W, 3), np.uint8)
    right = np.zeros_like(left)
    jump = np.zeros_like(left)
    noop = np.zeros_like(left)
    for i in range(n_states):
        seed = 100 + i
        for k in range(16):
            ctx[i, k] = make_clip(seed, n=1)[0]
        if pan_only:
            left[i] = make_clip(seed, cam_dx=2.0)
            right[i] = make_clip(seed + 1, cam_dx=2.0)
            jump[i] = make_clip(seed + 2, cam_dx=2.0)
            noop[i] = make_clip(seed + 3, cam_dx=2.0)
            continue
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
    env["TMPDIR"] = str(tmp_path)
    env["GAMEWM_BANK_LOCK"] = str(tmp_path / "bank.lock")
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
    good = {"valid": True, "apex_ok": True, "peak_up": 8.0, "peak_up_abs": 8.0, "peak_idx": 10}
    noop = {"valid": True, "peak_up": 0.5, "peak_up_abs": 0.5, "peak_idx": 3}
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
    env = {**os.environ, "GAMEWM_BANK_LOCK": str(tmp_path / "bank.lock"),
           "TMPDIR": str(tmp_path)}
    r = subprocess.run(["bash", str(repo / "scripts/build_banks_v10.sh")],
                       capture_output=True, text=True, timeout=120, env=env,
                       cwd=str(repo))
    assert r.returncode != 0
    assert (repo / "reports/bank_train_INSUFFICIENT.txt").exists(), r.stdout + r.stderr


def test_build_banks_insufficient_marker_survives_set_e(tmp_path):
    import subprocess
    repo = _fake_repo(tmp_path, audit_rc="2")
    env = {**os.environ, "GAMEWM_BANK_LOCK": str(tmp_path / "bank.lock"),
           "TMPDIR": str(tmp_path)}
    r = subprocess.run(["bash", str(repo / "scripts/build_banks_v10.sh")],
                       capture_output=True, text=True, timeout=120, env=env,
                       cwd=str(repo))
    assert r.returncode != 0
    assert (repo / "reports/bank_train_INSUFFICIENT.txt").exists(), r.stdout + r.stderr


def _obs(group, lr=True, jump=True):
    real = {"left": {"valid": True, "world_dx": -20.0, "peak_up": 0.0,
                     "peak_idx": 0},
            "right": {"valid": True, "world_dx": 20.0, "peak_up": 0.0,
                      "peak_idx": 0},
            "jump": {"valid": True, "peak_up": 8.0, "peak_idx": 10},
            "noop": {"valid": True, "peak_up": 0.5, "peak_idx": 2}}
    return StateObs(group, group, -150.0, 150.0, 50.0, 0.0, 0.15, real,
                    eligible_lr=True, eligible_jump=True,
                    lr_correct=lr, jump_correct=jump)


def test_group_shuffled_rate_is_group_weighted():
    from gamewm.eval.action_observables import group_shuffled_rate
    rows = [_obs(i, lr=(i != 0), jump=(i != 0)) for i in range(50)]
    # duplicate the reversed group 300x: row averaging would be ~86%,
    # group averaging must stay ~1/50.
    rows += [_obs(0, lr=False, jump=False) for _ in range(300)]
    rate = group_shuffled_rate(rows, "lr")
    assert rate <= 0.2, rate


def test_scorer_requires_certified_pc_verdict(tmp_path, monkeypatch):
    import gamewm.scripts.engine_bank as eb
    bank = _synthetic_bank(n_states=5)
    path = tmp_path / "bank.npz"
    np.savez_compressed(path, **bank)
    import hashlib, json
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    outp = tmp_path / "gate.md"
    class A:
        bank = str(path); ckpt = "x.pt"; out = str(outp)
    # SHA-only manifest (no positive-control verdict) must be UNEVALUATED
    (tmp_path / "bank.npz.frozen.json").write_text(json.dumps({"sha256": sha}))
    monkeypatch.setattr(eb, "require_accelerator", lambda name="x": 1 / 0)
    eb.score(A)
    assert "UNEVALUATED" in outp.read_text()
    # explicitly UNEVALUATED PC verdict must not pass either
    (tmp_path / "bank.npz.frozen.json").write_text(json.dumps(
        {"sha256": sha, "positive_control": {"status": "UNEVALUATED"}}))
    eb.score(A)
    assert "UNEVALUATED" in outp.read_text()


def test_jump_same_rule_for_model_requires_timing_and_bounds():
    from gamewm.eval.action_observables import _jump_ok
    # controller-style spikes at frame zero are not a jump
    assert _jump_ok({"valid": True, "apex_ok": False, "peak_up": 100.0, "peak_up_abs": 100.0, "peak_idx": 0},
                    {"valid": True, "peak_up": 66.0, "peak_up_abs": 66.0, "peak_idx": 0},
                    50.0, 0.0, 0.15) is False
    # same peak one frame later but 100px vs 7.5px expected -> out of bounds
    assert _jump_ok({"valid": True, "apex_ok": True, "peak_up": 100.0, "peak_up_abs": 100.0, "peak_idx": 10},
                    {"valid": True, "peak_up": 0.0, "peak_up_abs": 0.0, "peak_idx": 0},
                    50.0, 0.0, 0.15) is False


def test_jump_window_anchored_to_onset_not_acquisition():
    late = [0.0] * 25 + [-1.0 * min(k, 15) for k in range(35)]
    clip = make_clip(21, dy_path=late)
    m = player_metrics(clip)
    # apex is outside the telemetry window (or tracking is insufficient): never
    # reported as a valid in-window jump
    assert (not m["valid"]) or m["peak_idx"] >= 30, m


def test_positive_control_rejects_pan_only_footage(tmp_path):
    bank = _synthetic_bank(n_states=58, pan_only=True)
    p = _save(tmp_path, bank, "pan.npz")
    pc, _ = positive_control(np.load(p, allow_pickle=True))
    assert pc["status"] == "UNEVALUATED", pc


def test_onset_check_rejects_reviewer_counterexample():
    # LEFT31 / RIGHT22 / JUMP22 with a 100-unit prefix-y mismatch
    teles = _teles(starts={"left": 31, "right": 22, "jump": 22},
                   prefix_jitter={"left": 10})
    for t in teles.values():
        t[:, 1] += 0.0
    teles["right"][10, 1] += 100.0
    assert onset_check(teles, 60, 20) is None


def test_audit_group_source_unknown_for_overlap_only_row(tmp_path):
    import hashlib, json
    bank = _synthetic_bank(n_states=52)
    p = _save(tmp_path, bank, "src.npz")
    import hashlib as _hl
    (tmp_path / "src.npz.frozen.json").write_text(json.dumps(
        {"sha256": _hl.sha256(p.read_bytes()).hexdigest(),
         "positive_control": {"status": "UNEVALUATED"}}))
    ref = {k: (v[:1].copy() if hasattr(v, "shape") and v.shape[:1] == (52,) else v)
           for k, v in bank.items()}
    ref["ctx"] = bank["ctx"][5:6].copy()
    for tag in ("left", "right", "jump", "noop"):
        ref[f"frames_{tag}"] = bank[f"frames_{tag}"][5:6].copy()
    ref["state_x"] = bank["state_x"][5:6].copy()
    ref["state_y"] = bank["state_y"][5:6].copy()
    ref["on_ground"] = bank["on_ground"][5:6].copy()
    ref["vel_x"] = bank["vel_x"][5:6].copy()
    ref_path = tmp_path / "ref.npz"
    np.savez_compressed(ref_path, **ref)
    out = tmp_path / "distinct.npz"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    import subprocess, sys as _sys
    r = subprocess.run([_sys.executable, "-m", "gamewm.scripts.bank_audit",
                        "--bank", str(p), "--ref", str(ref_path),
                        "--write-distinct", str(out)],
                       capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert r.returncode in (0, 2), r.stderr
    z = np.load(out, allow_pickle=True)
    src_group = z["audit_group_source"]
    assert int(src_group[5]) == -1
    man = json.loads((tmp_path / "distinct.npz.frozen.json").read_text())
    assert "positive_control" in man and "sha256" in man
    assert man.get("source_sha_verified") is True


def test_settled_state_layout():
    from gamewm.scripts.engine_bank import settled_state
    f = settled_state([11.0, 22.0, 3.5, -1.0, 1.0])
    assert f["state_x"] == 11.0 and f["state_y"] == 22.0
    assert f["vel_x"] == 3.5 and f["on_ground"] == 1.0


def _obs(group, lr=True, jump=True):
    real = {"left": {"valid": True, "world_dx": -20.0, "peak_up": 0.0,
                     "peak_idx": 0},
            "right": {"valid": True, "world_dx": 20.0, "peak_up": 0.0,
                      "peak_idx": 0},
            "jump": {"valid": True, "peak_up": 8.0, "peak_idx": 10},
            "noop": {"valid": True, "peak_up": 0.5, "peak_idx": 2}}
    return StateObs(group, group, -150.0, 150.0, 50.0, 0.0, 0.15, real,
                    eligible_lr=True, eligible_jump=True,
                    lr_correct=lr, jump_correct=jump)


def test_group_shuffled_rate_is_group_weighted():
    from gamewm.eval.action_observables import group_shuffled_rate
    rows = [_obs(i, lr=(i != 0), jump=(i != 0)) for i in range(50)]
    # duplicate the reversed group 300x: row averaging would be ~86%,
    # group averaging must stay ~1/50.
    rows += [_obs(0, lr=False, jump=False) for _ in range(300)]
    rate = group_shuffled_rate(rows, "lr")
    assert rate <= 0.2, rate


def test_scorer_requires_certified_pc_verdict(tmp_path, monkeypatch):
    import gamewm.scripts.engine_bank as eb
    bank = _synthetic_bank(n_states=5)
    path = tmp_path / "bank.npz"
    np.savez_compressed(path, **bank)
    import hashlib, json
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    outp = tmp_path / "gate.md"
    class A:
        bank = str(path); ckpt = "x.pt"; out = str(outp)
    # SHA-only manifest (no positive-control verdict) must be UNEVALUATED
    (tmp_path / "bank.npz.frozen.json").write_text(json.dumps({"sha256": sha}))
    monkeypatch.setattr(eb, "require_accelerator", lambda name="x": 1 / 0)
    eb.score(A)
    assert "UNEVALUATED" in outp.read_text()
    # explicitly UNEVALUATED PC verdict must not pass either
    (tmp_path / "bank.npz.frozen.json").write_text(json.dumps(
        {"sha256": sha, "positive_control": {"status": "UNEVALUATED"}}))
    eb.score(A)
    assert "UNEVALUATED" in outp.read_text()


def test_jump_same_rule_for_model_requires_timing_and_bounds():
    from gamewm.eval.action_observables import _jump_ok
    # controller-style spikes at frame zero are not a jump
    assert _jump_ok({"valid": True, "apex_ok": False, "peak_up": 100.0, "peak_up_abs": 100.0, "peak_idx": 0},
                    {"valid": True, "peak_up": 66.0, "peak_up_abs": 66.0, "peak_idx": 0},
                    50.0, 0.0, 0.15) is False
    # same peak one frame later but 100px vs 7.5px expected -> out of bounds
    assert _jump_ok({"valid": True, "apex_ok": True, "peak_up": 100.0, "peak_up_abs": 100.0, "peak_idx": 10},
                    {"valid": True, "peak_up": 0.0, "peak_up_abs": 0.0, "peak_idx": 0},
                    50.0, 0.0, 0.15) is False


def test_jump_window_anchored_to_onset_not_acquisition():
    late = [0.0] * 25 + [-1.0 * min(k, 15) for k in range(35)]
    clip = make_clip(21, dy_path=late)
    m = player_metrics(clip)
    # apex is outside the telemetry window (or tracking is insufficient): never
    # reported as a valid in-window jump
    assert (not m["valid"]) or m["peak_idx"] >= 30, m


def test_positive_control_rejects_pan_only_footage(tmp_path):
    bank = _synthetic_bank(n_states=58, pan_only=True)
    p = _save(tmp_path, bank, "pan.npz")
    pc, _ = positive_control(np.load(p, allow_pickle=True))
    assert pc["status"] == "UNEVALUATED", pc


def test_onset_check_rejects_reviewer_counterexample():
    # LEFT31 / RIGHT22 / JUMP22 with a 100-unit prefix-y mismatch
    teles = _teles(starts={"left": 31, "right": 22, "jump": 22},
                   prefix_jitter={"left": 10})
    for t in teles.values():
        t[:, 1] += 0.0
    teles["right"][10, 1] += 100.0
    assert onset_check(teles, 60, 20) is None


def test_audit_group_source_unknown_for_overlap_only_row(tmp_path):
    import hashlib, json
    bank = _synthetic_bank(n_states=52)
    p = _save(tmp_path, bank, "src.npz")
    import hashlib as _hl
    (tmp_path / "src.npz.frozen.json").write_text(json.dumps(
        {"sha256": _hl.sha256(p.read_bytes()).hexdigest(),
         "positive_control": {"status": "UNEVALUATED"}}))
    ref = {k: (v[:1].copy() if hasattr(v, "shape") and v.shape[:1] == (52,) else v)
           for k, v in bank.items()}
    ref["ctx"] = bank["ctx"][5:6].copy()
    for tag in ("left", "right", "jump", "noop"):
        ref[f"frames_{tag}"] = bank[f"frames_{tag}"][5:6].copy()
    ref["state_x"] = bank["state_x"][5:6].copy()
    ref["state_y"] = bank["state_y"][5:6].copy()
    ref["on_ground"] = bank["on_ground"][5:6].copy()
    ref["vel_x"] = bank["vel_x"][5:6].copy()
    ref_path = tmp_path / "ref.npz"
    np.savez_compressed(ref_path, **ref)
    out = tmp_path / "distinct.npz"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    import subprocess, sys as _sys
    r = subprocess.run([_sys.executable, "-m", "gamewm.scripts.bank_audit",
                        "--bank", str(p), "--ref", str(ref_path),
                        "--write-distinct", str(out)],
                       capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert r.returncode in (0, 2), r.stderr
    z = np.load(out, allow_pickle=True)
    src_group = z["audit_group_source"]
    assert int(src_group[5]) == -1
    man = json.loads((tmp_path / "distinct.npz.frozen.json").read_text())
    assert "positive_control" in man and "sha256" in man
    assert man.get("source_sha_verified") is True


def test_settled_state_layout():
    from gamewm.scripts.engine_bank import settled_state
    f = settled_state([11.0, 22.0, 3.5, -1.0, 1.0])
    assert f["state_x"] == 11.0 and f["state_y"] == 22.0
    assert f["vel_x"] == 3.5 and f["on_ground"] == 1.0


def test_late_apex_is_not_a_jump():
    # still rising at the end of the telemetry window -> apex unresolved, invalid
    rising = [0.0] * 6 + [-1.0 * k for k in range(54)]
    m = player_metrics(make_clip(31, dy_path=rising))
    assert not m["valid"] or (m["peak_idx"] is not None and m["peak_idx"] < 30), m
    assert not m["valid"], m


def _mk_masks(tags, nframes, onsets):
    masks = {t: np.zeros(nframes, np.int64) for t in tags}
    avail = {t: np.ones(nframes, bool) for t in tags}
    for t, m, o in onsets:
        masks[t][o:] = m
    return masks, avail


def _mk_states(tags, nframes):
    out = {}
    for t in tags:
        st = np.zeros((nframes, 5), np.float32)
        st[:, 0] = np.arange(nframes) * 2.0
        st[:, 1] = 18.0
        st[:, 4] = 1.0
        out[t] = st
    return out


def test_branch_onsets_requires_aligned_fork_onsets():
    from gamewm.scripts.engine_bank import branch_onsets
    n = 130
    # aligned fork: every branch starts on the same frame after the pause
    masks, avail = _mk_masks(("left", "right", "jump", "noop"), n,
                             [("left", 1, 60), ("right", 2, 60), ("jump", 4, 60)])
    states = _mk_states(("left", "right", "jump", "noop"), n)
    onsets = branch_onsets(masks, states, avail, 60, n)
    assert onsets is not None
    assert onsets["left"] == onsets["right"] == onsets["jump"] == onsets["noop"]
    # strict fork: RIGHT61 vs others 60 is skew -> reject
    masks, avail = _mk_masks(("left", "right", "jump", "noop"), n,
                             [("left", 1, 60), ("right", 2, 61), ("jump", 4, 60)])
    assert branch_onsets(masks, states, avail, 60, n) is None


def test_branch_onsets_rejects_missing_tick():
    from gamewm.scripts.engine_bank import branch_onsets
    n = 130
    masks, avail = _mk_masks(("left", "right", "jump", "noop"), n,
                             [("left", 1, 60), ("right", 2, 60), ("jump", 4, 60)])
    states = _mk_states(("left", "right", "jump", "noop"), n)
    avail["jump"][60] = False
    assert branch_onsets(masks, states, avail, 60, n) is None
    avail["jump"][60] = True
    states["jump"][60, 0] = np.nan  # missing telemetry state
    assert branch_onsets(masks, states, avail, 60, n) is None


def test_branch_onsets_rejects_short_capture_and_skew():
    from gamewm.scripts.engine_bank import branch_onsets
    n = 100
    masks, avail = _mk_masks(("left", "right", "jump", "noop"), n,
                             [("left", 1, 60), ("right", 2, 60), ("jump", 4, 60)])
    states = _mk_states(("left", "right", "jump", "noop"), n)
    assert branch_onsets(masks, states, avail, 60, n) is None  # 60+60 > 100
    n2 = 130
    masks2, avail2 = _mk_masks(("left", "right", "jump", "noop"), n2,
                               [("left", 1, 60), ("right", 2, 60), ("jump", 4, 69)])
    states2 = _mk_states(("left", "right", "jump", "noop"), n2)
    assert branch_onsets(masks2, states2, avail2, 60, n2) is None  # skew 9


def test_action_gate_v2_requires_audit_group(tmp_path):
    import subprocess, sys as _sys
    bank = _synthetic_bank(n_states=5)
    del bank["audit_group"]
    p = _save(tmp_path, bank, "nobank.npz")
    outg = tmp_path / "gate.md"
    r = subprocess.run([_sys.executable, "-m", "gamewm.scripts.action_gate_v2",
                        "--bank", str(p), "--ckpt", "x.pt", "--allow-overlap",
                        "--out", str(outg)],
                       capture_output=True, text=True, env={**os.environ,
                       "PYTHONPATH": str(SRC), "GAMEWM_ALLOW_CPU": "1"})
    data = json.loads((tmp_path / "gate.json").read_text())
    assert data["gate_status"] == "UNEVALUATED"
    assert "audit_group" in data["reason"]


def test_audit_positive_control_gets_npz_not_dict(tmp_path):
    import subprocess, sys as _sys, json
    bank = _synthetic_bank(n_states=52)
    p = _save(tmp_path, bank)
    out = tmp_path / "distinct.npz"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    r = subprocess.run([_sys.executable, "-m", "gamewm.scripts.bank_audit",
                        "--bank", str(p), "--write-distinct", str(out)],
                       capture_output=True, text=True, env=env, cwd=str(tmp_path))
    assert "AttributeError" not in (r.stdout + r.stderr), r.stderr
    assert out.exists()
    man = json.loads((tmp_path / "distinct.npz.frozen.json").read_text())
    assert "positive_control" in man
    assert man["positive_control"]["status"] in ("OK", "UNEVALUATED")


def test_apex_requires_descent_before_window_end():
    # rise then PLATEAU through frame 29: no descent -> invalid (not a jump)
    plateau = [0.0] * 6 + [-1.0 * min(k, 20) for k in range(54)]
    m = player_metrics(make_clip(41, dy_path=plateau))
    assert not m["valid"], m
    # genuine rise -> descent rule (pure function, no CV dependence)
    from gamewm.eval.action_observables import apex_has_descent
    rise_then_plateau = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8, 8, 8, 8,
                                 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8], float)
    assert not apex_has_descent(rise_then_plateau, 8)
    assert not apex_has_descent(rise_then_plateau, 29)
    rise_then_fall = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 1,
                               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], float)
    assert apex_has_descent(rise_then_fall, 8)
    assert not apex_has_descent(rise_then_fall, 29)


def test_branch_onsets_rejects_missing_telemetry_mid_window():
    from gamewm.scripts.engine_bank import branch_onsets
    n = 130
    masks, avail = _mk_masks(("left", "right", "jump", "noop"), n,
                             [("left", 1, 60), ("right", 2, 60), ("jump", 4, 60)])
    states = _mk_states(("left", "right", "jump", "noop"), n)
    avail["left"][60 + 30] = False
    assert branch_onsets(masks, states, avail, 60, n) is None
    avail["left"][60 + 30] = True
    avail["jump"][60 + 59] = False
    assert branch_onsets(masks, states, avail, 60, n) is None


def test_branch_onsets_rejects_wrong_mid_branch_mask():
    from gamewm.scripts.engine_bank import branch_onsets
    n = 130
    masks, avail = _mk_masks(("left", "right", "jump", "noop"), n,
                             [("left", 1, 60), ("right", 2, 60), ("jump", 4, 60)])
    states = _mk_states(("left", "right", "jump", "noop"), n)
    masks["right"][60 + 30] = 1  # wrong action mid-branch
    assert branch_onsets(masks, states, avail, 60, n) is None


def test_gate_v2_all_heldout_groups_overlapping_is_unevaluated(tmp_path):
    import subprocess, sys as _sys, json
    bank = _synthetic_bank(n_states=58)
    p = _save(tmp_path, bank, "fresh.npz")
    train = _synthetic_bank(n_states=58)  # identical settled states -> all overlap
    tp = _save(tmp_path, train, "train.npz")
    out = tmp_path / "gate.md"
    r = subprocess.run([_sys.executable, "-m", "gamewm.scripts.action_gate_v2",
                        "--bank", str(p), "--ckpt", str(tmp_path / "missing.pt"),
                        "--train-bank", str(tp), "--out", str(out)],
                       capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(SRC),
                            "GAMEWM_ALLOW_CPU": "1"},
                       cwd=str(tmp_path))
    data = json.loads((tmp_path / "gate.json").read_text())
    assert data["gate_status"] == "UNEVALUATED", data
    assert len(data["overlap_groups"]) > 0
    assert "UNEVALUATED" in (tmp_path / "gate.md").read_text()


def test_states_overlap_boundaries_and_ground():
    from gamewm.scripts.action_gate_v2 import states_overlap
    train = np.array([[0.0, 0.0]])
    ground = np.array([1.0])
    assert states_overlap(4.0, 0.0, 1.0, train, ground) is True
    assert states_overlap(4.01, 0.0, 1.0, train, ground) is False
    assert states_overlap(5.0, 0.0, 1.0, train, ground) is False
    assert states_overlap(0.0, 4.0, 1.0, train, ground) is True
    assert states_overlap(0.0, 5.0, 1.0, train, ground) is False
    assert states_overlap(0.0, 0.0, 0.0, train, ground) is False  # ground mismatch


def test_apex_ok_separate_from_tracking_validity():
    from gamewm.eval.action_observables import apex_has_descent
    flat = np.zeros(30)
    horizontal = np.array([0.0] * 30)  # no vertical motion: no apex
    assert apex_has_descent(flat, 10) is False
    assert apex_has_descent(horizontal, 10) is False
    plateau = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8, 8, 8, 8,
                        8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8], float)
    assert apex_has_descent(plateau, 8) is False
    fall = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 1,
                     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], float)
    assert apex_has_descent(fall, 8) is True
    # late apex at frame 28 (amplitude 8) dropping 1px by frame 29
    late = np.concatenate([np.linspace(0, 8, 29), [7.0]])
    assert apex_has_descent(late, 28) is True


def test_jump_requires_apex_ok():
    from gamewm.eval.action_observables import _jump_ok
    no_apex = {"valid": True, "apex_ok": False, "peak_up": 8.0, "peak_idx": 10}
    noop = {"valid": True, "peak_up": 0.5, "peak_idx": 2}
    assert _jump_ok(no_apex, noop, 50.0, 0.0, 0.15) is False


def test_gate_summary_prints_ci_and_reason():
    from gamewm.scripts.gate_summary import format_entry
    ev = format_entry("gen", {"gate_status": "EVALUATED",
                              "overlap_groups": [1, 2], "cohort_rows": 50,
                              "decision": {"probes": {
                                  "left_right": {"accuracy": 0.9, "ci": [0.82, 0.95], "n_groups": 50},
                                  "jump_noop": {"accuracy": 0.7, "ci": [0.6, 0.8], "n_groups": 50}},
                                  "pass": False}})
    assert "left_right" in ev and "95% CI 0.82-0.95" in ev
    assert "jump_noop" in ev and "95% CI 0.60-0.80" in ev
    assert "overlap groups excluded 2" in ev
    un = format_entry("ctl", {"gate_status": "UNEVALUATED",
                              "overlap_groups": [3], "cohort_rows": 40,
                              "reason": "all held-out groups overlap"})
    assert "UNEVALUATED" in un and "reason: all held-out groups overlap" in un
    assert "overlap groups excluded 1" in un


def test_gate_v2_end_to_end_cohort_single_source(tmp_path, monkeypatch):
    import sys as _sys
    import gamewm.scripts.action_gate_v2 as agv
    import gamewm.train.loop as loop

    bank = _synthetic_bank(n_states=60)   # groups 0..59
    # train bank copies groups 10..19 settled states -> those overlap
    train = _synthetic_bank(n_states=10)
    for key in ("state_x", "state_y", "on_ground", "vel_x"):
        train[key] = np.asarray(bank[key][10:20]).copy()
    bp = _save(tmp_path, bank, "fresh.npz")
    tp = _save(tmp_path, train, "train.npz")
    outp = tmp_path / "gate.md"

    metrics = {1: {"valid": True, "apex_ok": False, "world_dx": -20.0,
                   "peak_up": 0.0, "peak_idx": 0, "coverage": 0.9,
                   "window_cov": 0.9, "mass_median": 20},
               2: {"valid": True, "apex_ok": False, "world_dx": 20.0,
                   "peak_up": 0.0, "peak_idx": 0, "coverage": 0.9,
                   "window_cov": 0.9, "mass_median": 20},
               4: {"valid": True, "apex_ok": True, "world_dx": 0.0,
                   "peak_up": 8.0, "peak_up_abs": 8.0, "peak_idx": 10,
                   "coverage": 0.9, "window_cov": 0.9, "mass_median": 20},
               0: {"valid": True, "apex_ok": False, "world_dx": 0.0,
                   "peak_up": 0.5, "peak_up_abs": 0.5, "peak_idx": 2,
                   "coverage": 0.9, "window_cov": 0.9, "mass_median": 20}}

    monkeypatch.setattr(agv, "probe_rollouts",
                        lambda model, ctx, actions, chunks, T, dev, eps, **kw:
                        np.full((60, 36, 48, 3), int(actions[0, 0]), np.uint8))
    monkeypatch.setattr(agv, "player_metrics",
                        lambda frames, **kw: dict(metrics[int(frames[0, 0, 0, 0])]))
    monkeypatch.setattr(agv, "require_accelerator", lambda name="x": __import__("torch").device("cpu"))
    monkeypatch.setattr(agv.torch, "load", lambda *a, **k: {
        "ema": {"w": 1}, "model": None,
        "cfg": {"data": {"context": 16, "target": 4},
                "model": {"res": [36, 48], "patch": [4, 6, 6], "dim": 64,
                          "depth": 2, "heads": 2, "in_ch": 9,
                          "action_embed": True}}})

    class FakeModel:
        def to(self, d): return self
        def load_state_dict(self, sd): return None
        def eval(self): return self
    monkeypatch.setattr(loop, "build_model", lambda cfg: FakeModel())

    def fake_pc(cohort, min_groups=50):
        n = int(cohort["ctx"].shape[0])
        groups = np.asarray(cohort["audit_group"], np.int64)
        rows = [agv.StateObs(state_id=i, group=int(groups[i]),
                             gt_dx_left=-150.0, gt_dx_right=150.0,
                             gt_jump=50.0, gt_noop=0.0, scale=0.15,
                             real={"left": {"valid": True, "world_dx": -22.5},
                                   "right": {"valid": True, "world_dx": 22.5},
                                   "jump": {"valid": True, "peak_up_abs": 8.0},
                                   "noop": {"valid": True, "peak_up_abs": 0.5}},
                             eligible_lr=True, eligible_jump=True,
                             lr_correct=True, jump_correct=True)
                for i in range(n)]
        return ({"status": "OK", "reason": "", "eligible_lr_groups": n,
                 "eligible_jump_groups": n, "measurable_lr_groups": n,
                 "measurable_jump_groups": n}, rows)
    monkeypatch.setattr(agv, "positive_control", fake_pc)
    monkeypatch.setattr(_sys, "argv", ["action_gate_v2", "--bank", str(bp),
                                       "--ckpt", "fake.pt", "--train-bank", str(tp),
                                       "--out", str(outp)])
    agv.main()
    import json
    data = json.loads((tmp_path / "gate.json").read_text())
    assert data["gate_status"] == "EVALUATED", data
    # 10 overlapping groups excluded -> 50 cohort rows, ids/group ids consistent
    assert data["cohort_rows"] == 50
    assert data["used_row_ids"] == list(range(50))
    assert sorted(data["used_group_ids"]) == sorted(set(range(60)) - set(range(10, 20)))
    assert data["overlap_groups"] == list(range(10, 20))


def test_jump_nan_or_no_descent_never_passes():
    from gamewm.eval.action_observables import _jump_ok
    noop_nan = {"valid": True, "peak_up": 0.5, "peak_up_abs": float("nan"),
                "peak_idx": 2}
    cand = {"valid": True, "apex_ok": True, "peak_up": 8.0,
            "peak_up_abs": 8.0, "peak_idx": 10}
    assert _jump_ok(cand, noop_nan, 50.0, 0.0, 0.15) is False
    cand_nan = {"valid": True, "apex_ok": True, "peak_up": float("nan"),
                "peak_up_abs": float("nan"), "peak_idx": 10}
    assert _jump_ok(cand_nan, {"valid": True, "peak_up": 0.5,
                              "peak_up_abs": 0.5, "peak_idx": 2},
                    50.0, 0.0, 0.15) is False
    no_descent = {"valid": True, "apex_ok": False, "peak_up": 8.0,
                  "peak_up_abs": 8.0, "peak_idx": 10}
    assert _jump_ok(no_descent, {"valid": True, "peak_up": 0.5,
                                "peak_up_abs": 0.5, "peak_idx": 2},
                    50.0, 0.0, 0.15) is False


def test_steps_plumbed_to_sampler(monkeypatch):
    import gamewm.scripts.action_gate_v2 as agv
    seen = []
    class FakeModel: pass
    monkeypatch.setattr(agv, "sample_chunk",
                        lambda model, cur, steps, actions, eps: seen.append(steps)
                        or torch.zeros(1, 3, 4, 36, 48).to(cur.device))
    class A: pass
    ctx = torch.zeros(1, 3, 16, 36, 48)
    eps = [torch.zeros(1, 3, 4, 36, 48) for _ in range(2)]
    acts = torch.full((1, 8), 1, dtype=torch.long)
    agv.probe_rollouts(FakeModel(), ctx, acts, 2, 4, torch.device("cpu"), eps,
                       steps=4)
    assert seen and all(x == 4 for x in seen), seen


def test_probe_rollouts_uses_shared_eps(monkeypatch):
    import gamewm.scripts.action_gate_v2 as agv
    shapes = []
    monkeypatch.setattr(agv, "sample_chunk",
                        lambda model, cur, steps, actions, eps: shapes.append(
                            tuple(eps.shape)) or torch.zeros(1, 3, 4, 36, 48))
    ctx = torch.zeros(1, 3, 16, 36, 48)
    eps = [torch.zeros(1, 3, 4, 36, 48) for _ in range(2)]
    acts = torch.full((1, 8), 1, dtype=torch.long)
    agv.probe_rollouts(object(), ctx, acts, 2, 4, torch.device("cpu"), eps)
    assert len(shapes) == 2


def test_gate_requires_train_bank_or_allow_overlap(tmp_path):
    import subprocess, sys as _sys, json
    bank = _synthetic_bank(n_states=58)
    p = _save(tmp_path, bank, "b.npz")
    out = tmp_path / "gate.md"
    r = subprocess.run([_sys.executable, "-m", "gamewm.scripts.action_gate_v2",
                        "--bank", str(p), "--ckpt", "x.pt", "--out", str(out)],
                       capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(SRC),
                            "GAMEWM_ALLOW_CPU": "1"}, cwd=str(tmp_path))
    data = json.loads((tmp_path / "gate.json").read_text())
    assert data["gate_status"] == "UNEVALUATED"
    assert "train-bank" in data["reason"]


def test_counterfactual_diagnostic_smoke(monkeypatch):
    import gamewm.scripts.action_gate_v2 as agv
    def fake_sample(model, cur, steps, actions, eps):
        sign = float(actions[0, 0])
        return torch.full((1, 3, 4, 36, 48), sign / 4.0)
    monkeypatch.setattr(agv, "sample_chunk", fake_sample)
    cfg = {"data": {"context": 16, "target": 4}}
    ctx = torch.zeros(1, 3, 16, 36, 48)
    res = agv.run_counterfactual(object(), ctx, cfg, torch.device("cpu"), 1)
    assert len(res) == 4
    for entry in res:
        assert "gt_context" in entry and "generated_context" in entry
        for ctx_name in ("gt_context", "generated_context"):
            for label in ("swap_lr", "zero"):
                assert "rgb_mse" in entry[ctx_name][label]
                assert "bg_dx" in entry[ctx_name][label]


def test_peak_up_abs_finite_without_descent():
    from gamewm.eval.action_observables import _jump_ok
    # monotone ascent (no descent): finite excursion, but apex_ok False -> fail
    cand = {"valid": True, "apex_ok": False, "peak_up_abs": 8.0,
            "peak_up": 8.0, "peak_idx": 10}
    noop = {"valid": True, "peak_up_abs": 0.5, "peak_up": 0.5, "peak_idx": 2}
    assert _jump_ok(cand, noop, 50.0, 0.0, 0.15) is False
    # NOOP amplitude check uses peak_up_abs: NaN noop never passes
    noop_nan = {"valid": True, "peak_up_abs": float("nan"), "peak_up": 0.5,
                "peak_idx": 2}
    assert _jump_ok(cand, noop_nan, 50.0, 0.0, 0.15) is False


def test_pair_measurable_requires_finite_defined_operands():
    from gamewm.scripts.action_gate_v2 import pair_measurable
    good = {"left_track": True, "right_track": True,
            "left_model": -20.0, "left_real": -25.0,
            "right_model": 20.0, "right_real": 25.0}
    assert pair_measurable(good, "lr") is True
    bad = dict(good, right_real=float("nan"))
    assert pair_measurable(bad, "lr") is False
    jgood = {"jump_track": True, "noop_track": True,
             "jump_delta_model": 6.0, "jump_delta_real": 8.0}
    assert pair_measurable(jgood, "jump") is True
    jbad = dict(jgood, jump_delta_model=float("nan"))
    assert pair_measurable(jbad, "jump") is False


def test_gate_early_return_writes_manifest(tmp_path):
    import subprocess, sys as _sys, json
    bank = _synthetic_bank(n_states=58)
    p = _save(tmp_path, bank, "b.npz")
    out = tmp_path / "gate.md"
    stale = tmp_path / "gate.json.manifest.json"
    stale.write_text('{"stale": true}')
    subprocess.run([_sys.executable, "-m", "gamewm.scripts.action_gate_v2",
                    "--bank", str(p), "--ckpt", "x.pt", "--out", str(out)],
                   capture_output=True, text=True,
                   env={**os.environ, "PYTHONPATH": str(SRC),
                        "GAMEWM_ALLOW_CPU": "1"}, cwd=str(tmp_path))
    man = json.loads(stale.read_text())
    assert "stale" not in man
    assert man.get("gate_status") == "UNEVALUATED"


def test_counterfactual_real_sampler_path_cpu_toy_model():
    import gamewm.scripts.action_gate_v2 as agv
    class ToyModel:
        target = 4
        action_embed = False
        in_ch = 3
        def __call__(self, x, t, **kw):
            return torch.zeros(x.shape[0], 3, self.target, 36, 48)
    cfg = {"data": {"context": 16, "target": 4}}
    ctx = torch.zeros(1, 3, 16, 36, 48)
    res = agv.run_counterfactual(ToyModel(), ctx, cfg, torch.device("cpu"), 1)
    assert len(res) == 4
    for entry in res:
        assert "gt_context" in entry and "generated_context" in entry
        for cname in ("gt_context", "generated_context"):
            for label in ("swap_lr", "zero"):
                assert "rgb_mse" in entry[cname][label]


def test_ratio_ci_keeps_zeros_and_bootstraps_median():
    from gamewm.scripts.action_gate_v2 import ratio_ci
    ci = ratio_ci([[0.0, 0.0, 1.0]])
    assert ci[0] <= 0.0 <= ci[1], ci
    assert not (ci[0] == 1.0 and ci[1] == 1.0), ci


def test_gate_pc_failure_writes_manifest(tmp_path):
    import subprocess, sys as _sys, json
    bank = _synthetic_bank(n_states=58)
    p = _save(tmp_path, bank, "b.npz")
    out = tmp_path / "gate.md"
    subprocess.run([_sys.executable, "-m", "gamewm.scripts.action_gate_v2",
                    "--bank", str(p), "--ckpt", "x.pt", "--allow-overlap",
                    "--out", str(out)], capture_output=True, text=True,
                   env={**os.environ, "PYTHONPATH": str(SRC),
                        "GAMEWM_ALLOW_CPU": "1"}, cwd=str(tmp_path))
    man = json.loads((tmp_path / "gate.json.manifest.json").read_text())
    assert man.get("gate_status") == "UNEVALUATED"


def test_loader_reads_writer_sidecar_path(tmp_path):
    import hashlib
    bank = _synthetic_bank(n_states=12)
    p = _save(tmp_path, bank, "bank.npz")
    bad = tmp_path / "bank.npz.frozen.json"
    bad.write_text(json.dumps({"sha256": "0" * 64}))
    with pytest.raises(ValueError, match="sha256"):
        from gamewm.data.action_bank import ActionBankDataset
        ActionBankDataset(str(p))
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    bad.write_text(json.dumps({"sha256": sha}))
    ds = ActionBankDataset(str(p))
    assert ds.train_ids


def test_loader_pair_cycle_persists_across_calls(tmp_path):
    from gamewm.data.action_bank import ActionBankDataset
    p = _save(tmp_path, _synthetic_bank(n_states=12))
    ds = ActionBankDataset(str(p), seed=1)
    ds.sample_matched(2, return_meta=True)
    ds.sample_matched(2, return_meta=True)
    _, _, meta3 = ds.sample_matched(2, return_meta=True)
    assert [m["branch"] for m in meta3] == ["jump", "noop"], meta3


def test_branch_onsets_rejects_skew_and_fork_state_mismatch():
    from gamewm.scripts.engine_bank import branch_onsets
    n = 130
    masks, avail = _mk_masks(("left", "right", "jump", "noop"), n,
                             [("left", 1, 60), ("right", 2, 61), ("jump", 4, 60)])
    states = _mk_states(("left", "right", "jump", "noop"), n)
    assert branch_onsets(masks, states, avail, 60, n) is None  # skew now rejected
    masks, avail = _mk_masks(("left", "right", "jump", "noop"), n,
                             [("left", 1, 60), ("right", 2, 60), ("jump", 4, 60)])
    states = _mk_states(("left", "right", "jump", "noop"), n)
    states["right"][59, 0] += 5.0  # fork-state disagreement at o-1
    assert branch_onsets(masks, states, avail, 60, n) is None
