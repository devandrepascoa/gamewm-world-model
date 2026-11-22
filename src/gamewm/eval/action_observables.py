"""Same-observable action-control measurement for the engine bank.

The old gate graded the model with whole-image shift: JUMP was selected by the
player's world-y excursion but scored by net vertical camera/image shift, and
LEFT/RIGHT compared background scroll against the player's telemetry world
displacement.  Camera motion and player motion are different observables, so the
gate was invalid (real engine footage failed its own rule).

This module measures a *player* observable with one algorithm applied
identically to real engine branch frames and to model rollouts:

* camera shift is estimated per frame pair by phase correlation and reported as
  a DIAGNOSTIC only;
* the player is localised by residual motion after camera compensation
  (motion-energy centroid), which is what a player-tracking gate should use;
* the observable is the camera-compensated player centroid trajectory:
    world_dx  = x_end - x_start  (horizontal control)
    peak_up   = max(0, y_start - min(y))  (jump control)

Positive control: on the stored REAL branch frames the tracker must agree with
engine telemetry (direction and amplitude) for the eligible states, and SHUFFLED
action labels must fail.  If it does not, or fewer than 50 distinct groups are
eligible, the probe is UNEVALUATED -- never a pass/fail.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict

import cv2
import numpy as np

BRANCHES = ("left", "right", "jump", "noop")
MASKS = {"left": 1, "right": 2, "jump": 4, "noop": 0}
MIN_Eligible_GROUPS = 50
MIN_COVERAGE = 0.60          # fraction of frame pairs with a valid player centroid
MIN_WINDOW_COVERAGE = 0.80   # tracked fraction inside the telemetry jump window
MIN_WINDOW_TRACKS = 20       # tracked frames required inside the jump window
MIN_TRACK_MASS = 3.0         # median residual mass (px) required for a real track
MIN_TRACK_PX = 2.0           # absolute player displacement floor (px)
MIN_PLAYER_PX = 0.75         # tracked player must move at least this much (image px)
MAX_AMPLITUDE_RATIO = 4.0    # tracker vs telemetry amplitude sanity bound
MIN_AMPLITUDE_RATIO = 0.25


def _gray(frames):
    return [cv2.cvtColor(np.asarray(f, np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
            for f in frames]


def camera_shift(frames):
    """Cumulative background shift per frame (diagnostic only).

    Returns {'dx': (n,), 'dy': (n,), 'total_dx': float, 'total_dy': float}.
    Positive dx means image content moved right between frames.
    """
    gs = _gray(frames)
    n = len(gs)
    dx = np.zeros(n, np.float32)
    dy = np.zeros(n, np.float32)
    if n < 2:
        return {"dx": dx, "dy": dy, "total_dx": 0.0, "total_dy": 0.0}
    h, w = gs[0].shape
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    # Camera estimate uses BORDER bands only: the player moves near the centre,
    # which would otherwise bias the global phase correlation.
    mask = np.zeros((h, w), np.float32)
    band = max(6, h // 5)
    mask[:band, :] = 1.0
    mask[-band:, :] = 1.0
    mask[:, :band] = 1.0
    mask[:, -band:] = 1.0
    cx = cy = 0.0
    for i in range(1, n):
        a = (gs[i - 1] - gs[i - 1].mean()) * mask
        b = (gs[i] - gs[i].mean()) * mask
        (sx, sy), _ = cv2.phaseCorrelate(a, b, win)
        # shift reported is that of image i relative to i-1
        cx += sx
        cy += sy
        dx[i] = cx
        dy[i] = cy
    return {"dx": dx, "dy": dy, "total_dx": float(cx), "total_dy": float(cy)}


def _align(prev, sx, sy):
    """Warp previous frame by the measured background shift."""
    h, w = prev.shape
    m = np.float32([[1, 0, sx], [0, 1, sy]])
    return cv2.warpAffine(prev, m, (w, h))


def apex_has_descent(dy, k):
    """A real jump apex needs an interior maximum FOLLOWED by a real descent.

    Separate from tracking validity: flat/horizontal clips are valid tracks but
    simply do not contain a jump apex.  Rise-then-plateau, still-rising, or
    truncated-window apexes are rejected; a frame-28 apex that drops >=1px by
    frame 29 is accepted (one-frame tail allowed).
    """
    dy = np.asarray(dy, float)
    if k <= 0 or k >= len(dy):
        return False
    if dy[k] <= dy[k - 1]:
        return False
    tail = dy[k + 1:]
    if len(tail) < 1:
        return False
    descent = float(dy[k] - tail.min())
    if descent < max(1.0, 0.10 * float(dy[k])):
        return False
    if len(tail) >= 2 and dy[-1] > dy[-2] and dy[-1] > 0.5:
        return False   # still rising at window end: apex unresolved
    return True


def world_coords(xs, ys, cam_dx, cam_dy):
    """Image position -> world position: subtract the image-content camera shift.

    A rightward camera pan moves background/player image content LEFT, i.e. the
    phase-correlation shift is negative; the world displacement is the image
    displacement MINUS that content shift.  The old code added it (wrong sign).
    """
    return xs - cam_dx, ys - cam_dy


def motion_track(frames):
    """Track the moving player in image space, compensating camera motion.

    Returns a dict with per-frame centroids (NaN where unavailable), coverage,
    and the camera-compensated trajectory used by the gate.
    """
    gs = _gray(frames)
    n = len(gs)
    cam = camera_shift(frames)
    xs = np.full(n, np.nan, np.float32)
    ys = np.full(n, np.nan, np.float32)
    mass = np.zeros(n, np.float32)
    if n < 2:
        return {"xs": xs, "ys": ys, "mass": mass, "coverage": 0.0, "camera": cam,
                "wx": xs.copy(), "wy": ys.copy(), "valid": False}
    xs[0] = None
    for i in range(1, n):
        aligned = _align(gs[i - 1], cam["dx"][i] - cam["dx"][i - 1],
                         cam["dy"][i] - cam["dy"][i - 1])
        diff = np.abs(gs[i] - aligned)
        diff = cv2.GaussianBlur(diff, (3, 3), 0)
        peak = float(diff.max())
        if peak < 2.0:
            continue
        th = max(3.0, float(np.percentile(diff, 99.0)) * 0.35)
        mask = diff > th
        area = int(mask.sum())
        mass[i] = area
        yy, xx = np.mgrid[0:gs[i].shape[0], 0:gs[i].shape[1]]
        if area < 4 or area > 600:
            # slow/small motion fallback: use the single strongest residual pixel
            if peak < 6.0:
                continue
            j = int(np.argmax(diff))
            xs[i] = float(j % gs[i].shape[1])
            ys[i] = float(j // gs[i].shape[1])
            mass[i] = 1
            continue
        wgt = diff * mask
        xs[i] = float((wgt * xx).sum() / wgt.sum())
        ys[i] = float((wgt * yy).sum() / wgt.sum())
    good = np.isfinite(xs) & np.isfinite(ys)
    coverage = float(good.mean()) if n else 0.0
    wx, wy = world_coords(xs, ys, cam["dx"], cam["dy"])
    return {"xs": xs, "ys": ys, "mass": mass, "coverage": coverage, "camera": cam,
            "wx": wx, "wy": wy, "valid": bool(coverage >= MIN_COVERAGE and good.sum() >= 5)}


JUMP_WINDOW = 30  # telemetry gt_jump is measured over the first 30 branch frames


def player_metrics(frames, jump_window=JUMP_WINDOW, anchor=0):
    """Camera-compensated player observable for one branch clip.

    The jump window is anchored to the TELEMETRY branch onset (frame ``anchor``),
    NOT to the first frame where tracking happens to acquire.  An apex that
    occurs before acquisition or after the telemetry window is therefore not
    allowed to vouch for a jump.
    """
    tr = motion_track(frames)
    n = len(frames)
    out = {"coverage": tr["coverage"], "valid": False,
           "camera_dx": tr["camera"]["total_dx"],
           "camera_dy": tr["camera"]["total_dy"],
           "world_dx": float("nan"), "peak_up": float("nan"),
           "peak_idx": None, "apex_ok": False, "peak_up_abs": float("nan"),
           "window_cov": 0.0, "mass_median": 0.0}
    xs, ys, mass = tr["xs"], tr["ys"], tr["mass"]
    good = np.isfinite(xs) & np.isfinite(ys) & (mass >= 1)
    out["mass_median"] = float(np.median(mass[good])) if good.any() else 0.0
    lo = int(anchor)
    hi = min(int(anchor) + int(jump_window), n)
    win_good = good[lo:hi] if hi > lo else np.zeros(0, bool)
    out["window_cov"] = float(win_good.mean()) if len(win_good) else 0.0
    if not (tr["valid"] and out["window_cov"] >= MIN_WINDOW_COVERAGE
            and int(win_good.sum()) >= MIN_WINDOW_TRACKS
            and out["mass_median"] >= MIN_TRACK_MASS):
        return out
    idx = np.where(good)[0]
    if len(idx) < 5:
        return out
    traj_x = np.interp(np.arange(n), idx, xs[idx] + 0 * 0)  # x, filled later
    wx, wy = tr["wx"], tr["wy"]
    traj_wx = np.interp(np.arange(n), idx, wx[idx])
    traj_wy = np.interp(np.arange(n), idx, wy[idx])
    out["world_dx"] = float(traj_wx[n - 1] - traj_wx[anchor])
    wy_win = traj_wy[lo:hi]
    if len(wy_win) < 5:
        return out
    dy = wy_win[0] - wy_win
    k = int(np.argmax(dy))
    if not apex_has_descent(dy, k):
        # keep tracking valid; only jump-apex validity is false
        out["valid"] = True
        return out
    out["peak_up"] = float(max(0.0, dy[k]))
    out["peak_up_abs"] = float(max(0.0, float(np.max(dy))))  # finite, apex-independent
    out["peak_idx"] = int(lo + k)
    out["valid"] = True            # tracking validity only
    out["apex_ok"] = bool(apex_has_descent(dy, k))
    return out


@dataclass
class StateObs:
    state_id: int
    group: int
    gt_dx_left: float
    gt_dx_right: float
    gt_jump: float
    gt_noop: float
    scale: float
    real: dict
    eligible_lr: bool = False
    eligible_jump: bool = False
    lr_correct: object = None
    jump_correct: object = None


def _telemetry_eligibility(gt_dx_left, gt_dx_right, gt_jump, gt_noop):
    lr = bool(gt_dx_left < -64.0 and gt_dx_right > 64.0)
    jp = bool(gt_jump > 25.0 and gt_noop < 12.0)
    return lr, jp


def _lr_ok(obs_left, obs_right, gt_dx_left, gt_dx_right, scale):
    if not (obs_left["valid"] and obs_right["valid"]):
        return None
    exp_l = abs(gt_dx_left) * scale
    exp_r = abs(gt_dx_right) * scale
    if exp_l < MIN_PLAYER_PX or exp_r < MIN_PLAYER_PX:
        return None
    if np.sign(obs_left["world_dx"]) != np.sign(gt_dx_left):
        return False
    if np.sign(obs_right["world_dx"]) != np.sign(gt_dx_right):
        return False
    if abs(obs_left["world_dx"]) < max(MIN_AMPLITUDE_RATIO * exp_l, MIN_TRACK_PX):
        return False
    if abs(obs_right["world_dx"]) < max(MIN_AMPLITUDE_RATIO * exp_r, MIN_TRACK_PX):
        return False
    if abs(obs_left["world_dx"]) > MAX_AMPLITUDE_RATIO * exp_l:
        return False
    if abs(obs_right["world_dx"]) > MAX_AMPLITUDE_RATIO * exp_r:
        return False
    return True


def _jump_ok(obs_jump, obs_noop, gt_jump, gt_noop, scale, jump_window=JUMP_WINDOW):
    if not (obs_jump.get("valid") and obs_noop.get("valid")):
        return None
    exp = gt_jump * scale
    if exp < MIN_PLAYER_PX:
        return None
    pj = obs_jump.get("peak_up_abs", obs_jump.get("peak_up", float("nan")))
    pn = obs_noop.get("peak_up_abs", obs_noop.get("peak_up", float("nan")))
    if not (np.isfinite(pj) and np.isfinite(pn)):
        return False   # NaN can never pass (nor bypass NOOP contrast)
    delta = float(pj - pn)
    if not np.isfinite(delta):
        return False
    if delta < MIN_AMPLITUDE_RATIO * exp:
        return False
    if delta > MAX_AMPLITUDE_RATIO * exp:
        return False
    if not np.isfinite(float(obs_noop["peak_up"])):
        return False
    if obs_noop["peak_up"] > 0.5 * exp:
        return False
    if not obs_jump.get("apex_ok", False):
        return False
    # TIMING: the engine measures the apex inside the first `jump_window` frames
    pidx = obs_jump.get("peak_idx")
    if pidx is None or pidx > int(jump_window) or pidx < 1:
        return False
    return True


def real_observables(bank):
    """Compute real-branch observables for every stored state (CPU only).

    Returns (list[StateObs], groups array, meta dict).  `audit_group` from a
    distinct bank is used when present, otherwise rows are their own group.
    """
    n = int(bank["ctx"].shape[0])
    meta_raw = bank["meta"] if "meta" in bank.files else None
    meta = json.loads(str(meta_raw)) if meta_raw is not None else {}
    scale = float(meta.get("px_per_unit", 0.15))
    groups = np.asarray(bank["audit_group"], np.int64) if "audit_group" in bank.files \
        else None
    out = []
    for i in range(n):
        real = {tag: player_metrics(bank[f"frames_{tag}"][i]) for tag in BRANCHES}
        gt_l = float(bank["gt_dx_left"][i])
        gt_r = float(bank["gt_dx_right"][i])
        gt_j = float(bank["gt_jump"][i])
        gt_n = float(bank["gt_noop"][i])
        el_lr, el_j = _telemetry_eligibility(gt_l, gt_r, gt_j, gt_n)
        obs = StateObs(state_id=i, group=int(groups[i]) if groups is not None else -1,
                       gt_dx_left=gt_l,
                       gt_dx_right=gt_r, gt_jump=gt_j, gt_noop=gt_n, scale=scale,
                       real=real, eligible_lr=el_lr, eligible_jump=el_j)
        if el_lr:
            obs.lr_correct = _lr_ok(real["left"], real["right"], gt_l, gt_r, scale)
        if el_j:
            obs.jump_correct = _jump_ok(real["jump"], real["noop"], gt_j, gt_n, scale)
        out.append(obs)
    return out, (groups if groups is not None else np.full(n, -1, np.int64)), meta


def positive_control(bank, min_groups=MIN_Eligible_GROUPS):
    """Validate the tracker on REAL footage before grading any model output.

    Checks (per probe): telemetry-eligible states have tracker coverage, the
    tracker agrees with telemetry direction/amplitude, and swapping the action
    labels breaks the agreement (discrimination).  Returns a status dict.
    """
    rows, groups, meta = real_observables(bank)
    res = {"status": "UNEVALUATED", "reason": "", "scale": meta.get("px_per_unit", 0.15),
           "states": len(rows), "branches": list(BRANCHES)}
    if "audit_group" not in bank.files:
        res["reason"] = "bank has no audit_group (not audited); cannot certify"
        res["eligible_lr_states"] = res["eligible_jump_states"] = 0
        res["eligible_lr_groups"] = res["eligible_jump_groups"] = 0
        res["measurable_lr_groups"] = res["measurable_jump_groups"] = 0
        res["coverage"] = {tag: float(np.mean([r.real[tag]["coverage"] for r in rows]))
                           for tag in BRANCHES}
        return res, rows
    lr_rows = [r for r in rows if r.eligible_lr]
    jp_rows = [r for r in rows if r.eligible_jump]
    lr_meas = [r for r in lr_rows if r.lr_correct is not None]
    jp_meas = [r for r in jp_rows if r.jump_correct is not None]
    lr_groups = sorted({r.group for r in lr_meas})
    jp_groups = sorted({r.group for r in jp_meas})
    res["eligible_lr_states"] = len(lr_rows)
    res["eligible_jump_states"] = len(jp_rows)
    res["measurable_lr_states"] = len(lr_meas)
    res["measurable_jump_states"] = len(jp_meas)
    res["eligible_lr_groups"] = len(lr_groups)
    res["eligible_jump_groups"] = len(jp_groups)
    res["measurable_lr_groups"] = len(lr_groups)
    res["measurable_jump_groups"] = len(jp_groups)

    def group_rate(subset, key):
        vals = {}
        for r in subset:
            v = getattr(r, key)
            if v is not None:
                vals.setdefault(r.group, []).append(bool(v))
        if not vals:
            return 0.0, 0, 0.0
        per = np.array([np.mean(v) for v in vals.values()], float)
        return float(per.mean()), len(per), float(np.mean([len(v) for v in vals.values()]))

    lr_rate, lr_rate_groups, lr_cov_per_group = group_rate(lr_meas, "lr_correct")
    jp_rate, jp_rate_groups, jp_cov_per_group = group_rate(jp_meas, "jump_correct")
    cov = {tag: float(np.mean([r.real[tag]["coverage"] for r in rows]))
           for tag in BRANCHES}
    # shuffled-label control, averaged BY GROUP exactly like the real rates
    def shuffled_rate(subset, probe):
        vals = {}
        for r in subset:
            if probe == "lr":
                v = _lr_ok(r.real["right"], r.real["left"], r.gt_dx_left,
                           r.gt_dx_right, r.scale)
            else:
                v = _jump_ok(r.real["noop"], r.real["jump"], r.gt_jump,
                             r.gt_noop, r.scale)
            if v is not None:
                vals.setdefault(r.group, []).append(bool(v))
        if not vals:
            return 1.0
        return float(np.mean([np.mean(v) for v in vals.values()]))
    shuf_lr = group_shuffled_rate(lr_meas, "lr")
    shuf_jp = group_shuffled_rate(jp_meas, "jump")
    res.update({"lr_real_pass_rate": lr_rate, "jump_real_pass_rate": jp_rate,
                "lr_shuffled_pass_rate": shuf_lr, "jump_shuffled_pass_rate": shuf_jp,
                "coverage": cov})
    reasons = []
    if res["measurable_lr_groups"] < min_groups:
        reasons.append(f"LEFT/RIGHT measurable distinct groups "
                       f"{res['measurable_lr_groups']} < {min_groups}")
    if res["measurable_jump_groups"] < min_groups:
        reasons.append(f"JUMP measurable distinct groups "
                       f"{res['measurable_jump_groups']} < {min_groups}")
    if res["measurable_lr_groups"] == 0 or lr_rate < 0.8:
        reasons.append(f"real LEFT/RIGHT positive control failed ({lr_rate:.1%})")
    if res["measurable_jump_groups"] == 0 or jp_rate < 0.8:
        reasons.append(f"real JUMP positive control failed ({jp_rate:.1%})")
    if res["measurable_lr_groups"] and shuf_lr >= 0.8:
        reasons.append(f"LEFT/RIGHT tracker not discriminative (shuffled {shuf_lr:.1%})")
    if res["measurable_jump_groups"] and shuf_jp >= 0.8:
        reasons.append(f"JUMP tracker not discriminative (shuffled {shuf_jp:.1%})")
    if not reasons:
        res["status"] = "OK"
    else:
        res["reason"] = "; ".join(reasons)
    return res, rows


def group_shuffled_rate(rows, probe):
    """Shuffled-label pass rate averaged BY GROUP (unit-testable, no CV)."""
    vals = {}
    for r in rows:
        if probe == "lr":
            v = _lr_ok(r.real["right"], r.real["left"], r.gt_dx_left,
                       r.gt_dx_right, r.scale)
        else:
            v = _jump_ok(r.real["noop"], r.real["jump"], r.gt_jump,
                         r.gt_noop, r.scale)
        if v is not None:
            vals.setdefault(r.group, []).append(bool(v))
    if not vals:
        return 1.0
    return float(np.mean([np.mean(v) for v in vals.values()]))


def group_accuracy(rows, probe):
    """Mean accuracy and group-bootstrap CI (resampling distinct groups)."""
    vals = {}
    for r in rows:
        v = r.lr_correct if probe == "lr" else r.jump_correct
        if v is None:
            continue
        vals.setdefault(r.group, []).append(bool(v))
    if not vals:
        return {"n_groups": 0, "accuracy": 0.0, "ci": [float("nan"), float("nan")],
                "correct": 0, "eligible": 0}
    per_group = np.array([np.mean(v) for v in vals.values()], float)
    acc = float(per_group.mean())
    rng = np.random.default_rng(0)
    boots = [rng.choice(per_group, len(per_group), replace=True).mean()
             for _ in range(1000)]
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return {"n_groups": len(per_group), "accuracy": acc, "ci": ci,
            "correct": int(sum(sum(1 for x in v if x) for v in vals.values())),
            "eligible": int(sum(len(v) for v in vals.values()))}


def gate_decision(rows, pc, min_groups=MIN_Eligible_GROUPS):
    """Combine positive control + group-level accuracy into pass/fail/UNEVALUATED."""
    probes = {}
    decision = {"status": "UNEVALUATED", "probes": probes}
    if pc["status"] != "OK":
        decision["reason"] = "positive control not OK: " + pc.get("reason", "")
        return decision
    lr = group_accuracy(rows, "lr")
    jp = group_accuracy(rows, "jump")
    probes["left_right"] = lr
    probes["jump_noop"] = jp
    reasons = []
    if lr["n_groups"] < min_groups:
        reasons.append(f"LEFT/RIGHT distinct groups {lr['n_groups']} < {min_groups}")
    if jp["n_groups"] < min_groups:
        reasons.append(f"JUMP distinct groups {jp['n_groups']} < {min_groups}")
    if reasons:
        decision["reason"] = "; ".join(reasons)
        return decision
    lr_pass = bool(lr["accuracy"] >= 0.8)
    jp_pass = bool(jp["accuracy"] >= 0.8)
    decision.update({"status": "EVALUATED", "left_right_pass": lr_pass,
                     "jump_pass": jp_pass,
                     "pass": bool(lr_pass and jp_pass)})
    return decision


def shared_noise(T, chunks, shape, seed):
    """Per-chunk noise shared across all four actions for one state.

    A single CPU generator produces one eps tensor per chunk; every branch gets
    the SAME list, so differences between actions cannot come from noise.
    """
    g = __import__("torch").Generator(device="cpu").manual_seed(int(seed))
    eps = []
    for _ in range(int(chunks)):
        eps.append(__import__("torch").randn(*shape, generator=g))
    return eps


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_manifest(bank_path, bank, split=None, extra=None):
    """Freeze bank identity + split so confirmation scores cannot drift."""
    groups = np.asarray(bank["audit_group"], np.int64) if "audit_group" in bank.files \
        else np.arange(int(bank["ctx"].shape[0]), dtype=np.int64)
    uniq = sorted({int(g) for g in groups})
    split = split or {}
    man = {"bank_path": str(bank_path), "sha256": sha256_file(bank_path),
           "states": int(bank["ctx"].shape[0]), "groups": uniq,
           "n_groups": len(uniq), "branch_len": int(bank["meta"].dtype.kind == "U") and
           json.loads(str(bank["meta"])).get("branch_len", 60),
           "train_groups": split.get("train_groups", uniq),
           "holdout_groups": split.get("holdout_groups", [])}
    if extra:
        man.update(extra)
    out = Path(str(bank_path) + ".frozen.json")
    out.write_text(json.dumps(man, indent=1))
    return man


from pathlib import Path  # noqa: E402  (kept late to avoid cycles in tests)
