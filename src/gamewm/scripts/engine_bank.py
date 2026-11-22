"""Engine same-state branch gate, split into a cached data bank + fast scoring.

    python -m gamewm.scripts.engine_bank build --states 60 --workers 12 \
        --out data/engine_bank/l1_branch_bank.npz
    python -m gamewm.scripts.engine_bank score --bank data/engine_bank/l1_branch_bank.npz \
        --ckpt data/ckpt/l1_t1_ad10/best.pt --out reports/engine2_ad10.md

The expensive part (launching the real game engine for 4 branches per state) is
done once and cached; scoring a checkpoint against the bank takes seconds.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from gamewm.diffusion.flow import sample_chunk
from gamewm.eval.action_observables import (
    BRANCHES as OBS_BRANCHES, MASKS, _jump_ok, _lr_ok, gate_decision,
    frozen_manifest, group_accuracy, player_metrics, positive_control,
    sha256_file, shared_noise)
from gamewm.platform import describe, get_device, require_accelerator

ROOT = Path(__file__).resolve().parents[3]
LEVEL = "data/levels/world1/welcome_antarctica.stl"
MASK = {"left": 1, "right": 2, "jump": 4, "noop": 0}
PREFIX_MIN, PREFIX_STEP = 60, 2
BRANCH_LEN = 60
PX_PER_UNIT = 0.15  # 48 px per 320 world units
BRANCHES = ("left", "right", "jump", "noop")


def write_script(path, prefix_len, branch_mask, branch_len, prefix_mask=2):
    right_until = max(1, prefix_len - 20)
    lines = []
    for f in range(1, prefix_len + 1):
        lines.append(f"{f} {prefix_mask if f <= right_until else MASK['noop']}")
    for f in range(prefix_len + 1, prefix_len + branch_len + 1):
        lines.append(f"{f} {branch_mask}")
    path.write_text("\n".join(lines) + "\n")


def _read_ready_tick(path):
    import re
    try:
        for line in Path(path).read_text(errors="ignore").splitlines():
            m = re.match(r"READY (\d+)", line)
            if m:
                return int(m.group(1))
    except FileNotFoundError:
        pass
    return 0


def _read_actions(path):
    rows = {}
    try:
        lines = Path(path).read_text(errors="ignore").splitlines()
    except FileNotFoundError:
        return rows
    for line in lines[1:]:
        p = line.split(",")
        if len(p) < 7:
            continue
        try:
            rows[int(p[0])] = (int(p[1]), float(p[2]), float(p[3]),
                               float(p[4]), float(p[5]), int(p[6]))
        except ValueError:
            continue
    return rows


def frame_aligned(logdir, nframes):
    """Map captured frames to game ticks exactly like supertux_bot/build_dataset.py.

    Video is 20 fps, game ticks 60 Hz: frame i maps to tick0 + 3*i where
    tick0 = 3*(ready//3 + 1).  CSV row offsets are NOT frame indices.
    """
    logdir = Path(logdir)
    tick0 = 3 * (_read_ready_tick(logdir / "bot.log") // 3 + 1)
    actions = _read_actions(logdir / "actions.csv")
    masks = np.zeros(nframes, np.int64)
    states = np.full((nframes, 5), np.nan, np.float32)
    avail = np.zeros(nframes, bool)
    for fi in range(nframes):
        row = actions.get(tick0 + fi * 3)
        if row is not None:
            masks[fi] = row[0]
            states[fi] = row[1:6]
            avail[fi] = True
    return masks, states, avail


def run_branch(workdir, prefix_len, branch_mask, branch_len, tag, turbo=120, prefix_mask=2):
    d = Path(workdir) / tag
    d.mkdir(parents=True, exist_ok=True)
    script = d / "script.txt"
    write_script(script, prefix_len, branch_mask, branch_len, prefix_mask)
    frames = prefix_len + branch_len + 2
    duration = frames / (turbo / 3.0) + 1.0  # turbo/3 captured fps at 20 fps sim
    cmd = [
        sys.executable, str(ROOT / "supertux_bot" / "session.py"),
        "--level", LEVEL, "--offscreen", "--turbo-hz", str(turbo), "--fps", "20",
        "--width", "48", "--height", "36", "--duration", str(duration),
        "--script-file", str(script), "--capture", str(d / "video.mp4"),
        "--logdir", str(d / "log"),
    ]
    subprocess.run(cmd, timeout=duration + 90, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, check=False)
    cap = cv2.VideoCapture(str(d / "video.mp4"))
    vids = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        vids.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    tele = []  # x, y, on_ground, mask (row-offset order kept for diagnostics)
    ac = d / "log" / "actions.csv"
    if ac.exists():
        for ln in ac.read_text().splitlines()[1:]:
            p = ln.split(",")
            if len(p) >= 7:
                tele.append([float(p[2]), float(p[3]), float(p[6]), float(p[1])])
    masks, states, avail = frame_aligned(d / "log", len(vids))
    return np.array(vids, np.uint8), np.array(tele, np.float32), masks, states, avail


def first_branch_frame(tele, P, branch_mask, K):
    for f in range(P, min(len(tele) - K, P + 40)):
        if int(tele[f, 3]) == branch_mask:
            return f
    return None


def branch_onsets(masks, states, avail, K, nframes):
    """Find/verify each branch's OWN onset from its own telemetry evidence.

    The script inserts a NOOP pause between the shared prefix and the branch, so
    the fork is the end of the last long all-branch NOOP run.  Each branch onset
    is the first frame at/after the fork carrying that branch's mask.  Missing
    ticks, NaN windows, mask mismatches, skew > 2 frames or short captures reject.
    """
    def pause_end():
        best = None
        run = 0
        for i in range(nframes):
            if all(avail[t][i] and masks[t][i] == 0 for t in BRANCHES):
                run += 1
                if run >= 5:
                    best = i + 1
            else:
                run = 0
        return best

    fork = pause_end()
    if fork is None or fork < 2 or fork + K > nframes:
        return None
    onsets = {}
    for tag in ("left", "right", "jump"):
        idx = np.where((masks[tag] == MASK[tag]) & avail[tag])[0]
        idx = idx[idx >= fork - 1]
        if not len(idx):
            return None
        b = int(idx[0])
        if b - fork > 2:
            return None
        onsets[tag] = b
    onsets["noop"] = fork
    # STRICT FORK: every branch must start on the exact same frame as the shared
    # pre-fork context; any skew means the common fork state is unverified.
    if max(onsets.values()) - min(onsets.values()) != 0:
        return None
    expected = {"left": MASK["left"], "right": MASK["right"],
                "jump": MASK["jump"], "noop": MASK["noop"]}
    for tag, o in onsets.items():
        if o < 1 or o + K > nframes:
            return None
        if not avail[tag][o] or not avail[tag][o - 1]:
            return None
        if not bool(avail[tag][o:o + K].all()):
            return None
        if not np.isfinite(states[tag][o:o + K]).all():
            return None
        if not bool((masks[tag][o:o + K] == expected[tag]).all()):
            return None
        win = states[tag][o:o + 30]
        if len(win) < 5 or not np.isfinite(win).all():
            return None
    # fork-state agreement across branches (x, y, vx, on_ground) BEFORE the fork
    o = onsets["left"]
    base = states["left"][o - 1]
    for tag in BRANCHES:
        st = states[tag][o - 1]
        if abs(float(st[0] - base[0])) > 1.0 or abs(float(st[1] - base[1])) > 1.0:
            return None
        if abs(float(st[2] - base[2])) > 1.0:
            return None
        if float(st[4]) != float(base[4]):
            return None
    return onsets


def settled_state(vec):
    """Map a build_dataset-style state row [x, y, vx, vy, on_ground]."""
    x, y, vx, vy, ground = (float(v) for v in vec[:5])
    return {"state_x": x, "state_y": y, "vel_x": vx,
            "vel_y": vy, "on_ground": ground}


def onset_check(teles, K, P, tol=2.0):
    """Verify the four branch runs share a prefix and find per-branch onsets.

    Returns a dict tag->onset frame or None when the common prefix diverges or the
    onsets are not frame-aligned.  This is the bank-production invariant that the
    old builder skipped (it sliced every branch at LEFT's onset).
    """
    onset = {}
    for tag in ("left", "right", "jump"):
        onset[tag] = first_branch_frame(teles[tag], P, MASK[tag], K)
    if any(v is None for v in onset.values()):
        return None
    onset["noop"] = onset["left"]
    common = min([onset["left"], onset["right"], onset["jump"]])
    n0 = min([len(teles[t]) for t in BRANCHES] + [common])
    if n0 <= 2:
        return None
    xs = np.stack([np.asarray(teles[t])[1:n0, 0] for t in BRANCHES])
    ys = np.stack([np.asarray(teles[t])[1:n0, 1] for t in BRANCHES])
    if float(np.abs(xs - xs[0]).max()) > tol:
        return None
    if float(np.abs(ys - ys[0]).max()) > tol:
        return None
    if max(onset["right"], onset["jump"]) - onset["left"] > 1:
        return None
    for tag in ("left", "right", "jump"):
        if int(np.asarray(teles[tag])[onset[tag], 3]) != MASK[tag]:
            return None
    return onset


def bg_shift(frames):
    if len(frames) < 2:
        return 0.0, 0.0
    gs = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in frames]
    sdx = sdy = 0.0
    for a, b in zip(gs[:-1], gs[1:]):
        (dx, dy), _ = cv2.phaseCorrelate(a, b)
        sdx += dx
        sdy += dy
    return float(sdx), float(sdy)


def build(args):
    work = Path(tempfile.mkdtemp(prefix="engine_bank_"))
    step = int(getattr(args, "prefix_step", PREFIX_STEP))
    base = int(getattr(args, "prefix_min", PREFIX_MIN)) \
        + int(getattr(args, "prefix_start", 0)) * step
    plans = [{"id": i, "prefix": base + i * step} for i in range(args.states)]

    pfx = MASK["left"] if args.prefix_dir == "left" else MASK["right"]
    def one(item):
        d = work / f"s{item['id']}"
        out = {}
        for tag, mask in (("left", MASK["left"]), ("right", MASK["right"]),
                          ("jump", MASK["jump"]), ("noop", MASK["noop"])):
            out[tag] = run_branch(d, item["prefix"], mask, args.branch_len, tag,
                                  turbo=args.turbo, prefix_mask=pfx)
        return item, out

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for item, out in ex.map(one, plans):
            P = item["prefix"]
            K = args.branch_len
            C = args.context
            nframes = min(len(out[t][0]) for t in BRANCHES)
            masks = {t: np.asarray(out[t][2])[:nframes] for t in BRANCHES}
            states = {t: np.asarray(out[t][3])[:nframes] for t in BRANCHES}
            avail = {t: np.asarray(out[t][4])[:nframes] for t in BRANCHES}
            onsets = branch_onsets(masks, states, avail, K, nframes)
            if onsets is None:
                continue
            b = onsets["left"]
            lo, hi = 1, b
            if hi - lo < 3:
                continue
            xs = np.stack([states[t][lo:hi, 0] for t in BRANCHES])
            ys = np.stack([states[t][lo:hi, 1] for t in BRANCHES])
            if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
                continue
            pref_x = float(np.abs(xs - xs[0]).max())
            pref_y = float(np.abs(ys - ys[0]).max())
            if pref_x > 2.0 or pref_y > 2.0:
                continue
            noop_y = states["noop"][b:min(nframes, b + 30), 1]
            if len(noop_y) >= 5 and float(np.nanmax(np.abs(noop_y - noop_y[0]))) > 25.0:
                continue
            branches = {t: np.ascontiguousarray(out[t][0][onsets[t]:onsets[t] + K])
                        for t in BRANCHES}
            ctx = np.ascontiguousarray(out["left"][0][b - C:b])

            def gdx(tag):
                st = states[tag]
                o = onsets[tag]
                if o + K > len(st) or o < 1:
                    return 999.0
                return float(st[o + K - 1, 0] - st[o - 1, 0])

            gt_dx_l = gdx("left")
            gt_dx_r = gdx("right")
            yj = states["jump"][onsets["jump"]:onsets["jump"] + 30, 1]
            yn = states["noop"][onsets["noop"]:onsets["noop"] + 30, 1]
            gt_jump = float(yj[0] - np.nanmin(yj)) if len(yj) else 999.0
            gt_noop = float(yn[0] - np.nanmin(yn)) if len(yn) else 999.0
            sfields = settled_state(states["left"][b - 1])
            results.append({
                "id": item["id"], "prefix": P, "branch": b,
                "branch_onset_left": onsets["left"],
                "branch_onset_right": onsets["right"],
                "branch_onset_jump": onsets["jump"],
                "branch_onset_noop": onsets["noop"],
                "prefix_err": max(pref_x, pref_y), "onset_verified": True,
                "gt_dx_left": gt_dx_l, "gt_dx_right": gt_dx_r,
                "gt_jump": gt_jump, "gt_noop": gt_noop,
                "state_x": sfields["state_x"], "state_y": sfields["state_y"],
                "on_ground": sfields["on_ground"], "vel_x": sfields["vel_x"],
                "ctx": ctx,
                "frames": {k: v for k, v in branches.items()},
            })
            if (len(results)) % 5 == 0:
                print(f"  built {len(results)}/{args.states}", flush=True)

    if not results:
        sys.exit("no states built")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ctx": np.stack([r["ctx"] for r in results]),
        "prefix": np.array([r["prefix"] for r in results], np.int32),
        "branch": np.array([r["branch"] for r in results], np.int32),
        "prefix_err": np.array([r["prefix_err"] for r in results], np.float32),
        "state_x": np.array([r["state_x"] for r in results], np.float32),
        "state_y": np.array([r["state_y"] for r in results], np.float32),
        "on_ground": np.array([r["on_ground"] for r in results], np.float32),
        "vel_x": np.array([r["vel_x"] for r in results], np.float32),
        "gt_dx_left": np.array([r["gt_dx_left"] for r in results], np.float32),
        "gt_dx_right": np.array([r["gt_dx_right"] for r in results], np.float32),
        "gt_jump": np.array([r["gt_jump"] for r in results], np.float32),
        "gt_noop": np.array([r["gt_noop"] for r in results], np.float32),
        "branch_onset_left": np.array([r["branch_onset_left"] for r in results], np.int32),
        "branch_onset_right": np.array([r["branch_onset_right"] for r in results], np.int32),
        "branch_onset_jump": np.array([r["branch_onset_jump"] for r in results], np.int32),
        "branch_onset_noop": np.array([r["branch_onset_noop"] for r in results], np.int32),
    }
    for tag in BRANCHES:
        payload[f"frames_{tag}"] = np.stack([np.asarray(r["frames"][tag]) for r in results])
    meta = {"states": len(results), "branch_len": args.branch_len,
            "context": args.context, "turbo": args.turbo, "level": LEVEL,
            "px_per_unit": PX_PER_UNIT,
            "onset_check": "per-branch applied-mask onset verified",
            "frames_aligned": "each branch sliced at its own verified onset",
            "prefix_verified": True,
            "tracker_observable": "camera-compensated player motion centroid"}
    payload["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(out, **payload)
    (out.with_suffix(".json")).write_text(json.dumps(meta, indent=1))
    print(f"bank: {len(results)} states -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    # REQUIRED VALIDATION: the tracker must reproduce real engine telemetry on this
    # footage (and fail under shuffled labels) before the bank may grade a model.
    try:
        saved = np.load(out, allow_pickle=True)
        pc, _ = positive_control(saved)
        man = frozen_manifest(out, saved, extra={"positive_control": pc})
        (out.with_suffix(".frozen.json")).write_text(json.dumps(man, indent=1))
        print(f"positive control: {pc['status']} ({pc.get('reason','')})")
        if pc["status"] != "OK":
            print("WARNING: bank flagged; model scores from this bank are UNEVALUATED")
    except Exception as exc:  # never certify a bank whose validation crashed
        print(f"WARNING: bank validation failed to run: {exc}")


def probe_rollouts(model, ctx, actions, chunks, T, dev, eps_list):
    """Rollout one branch. `eps_list` supplies one noise tensor per chunk and is
    IDENTICAL across the four actions of a state, so action differences cannot be
    explained by noise."""
    cur = ctx
    parts = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                         enabled=dev.type == "cuda"):
        for k in range(chunks):
            a = actions[:, k * T:(k + 1) * T].to(dev)
            eps = eps_list[k].to(dev) if eps_list is not None else None
            p = sample_chunk(model, cur, steps=1, actions=a, eps=eps)
            parts.append(p.float())
            cur = torch.cat([cur[:, :, p.shape[2]:], p.detach()], dim=2)
    frames = torch.cat(parts, dim=2)[0].permute(1, 0, 2, 3)
    return ((frames.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8) \
        .permute(0, 2, 3, 1).cpu().numpy()


def _write_unevaluated(args, res, reason):
    res["gate_status"] = "UNEVALUATED"
    res["reason"] = reason
    op = Path(args.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    for _k in ("gate_status", "decision", "gates"):
        res.pop(_k, None)
    op.with_suffix(".json").write_text(json.dumps(res, indent=1))
    lines = ["# Engine same-state control gate (DEPRECATED / DIAGNOSTIC ONLY)", "",
             "- accuracy-only output; NOT certification. Use "
             "gamewm.scripts.action_gate_v2 for certified 50% floor results.", "",
             f"- ckpt `{args.ckpt}` | bank `{args.bank}`",
             "- **UNEVALUATED** - action control is NOT pass/fail for this checkpoint:",
             f"  {reason}", ""]
    op.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def score(args):
    from gamewm.eval.action_observables import StateObs
    from gamewm.train.loop import build_model

    bank = np.load(args.bank, allow_pickle=False)
    meta = json.loads(str(bank["meta"]))
    bank_sha = sha256_file(args.bank)
    frozen_path = Path(str(args.bank) + ".frozen.json")
    frozen_ok, frozen_problem = False, "no frozen manifest (bank not certified)"
    if frozen_path.exists():
        try:
            fm = json.loads(frozen_path.read_text())
            # informational only: the standalone action_gate_v2 script is authoritative
            frozen_ok, frozen_problem = True, ""
        except Exception as exc:
            frozen_problem = f"frozen manifest unreadable: {exc}"
    # REQUIRED ORDER: validate the tracker on REAL footage before touching the model
    pc, real_rows = positive_control(bank)
    res = {"ckpt": args.ckpt, "bank": args.bank, "bank_sha256": bank_sha,
           "positive_control": pc, "frozen_manifest_ok": frozen_ok,
           "gate_status": "UNEVALUATED", "rows": []}
    problems = []
    if pc["status"] != "OK":
        problems.append("positive control not OK: " + pc.get("reason", ""))
    if not frozen_ok:
        problems.append(frozen_problem)
    if problems:
        _write_unevaluated(args, res, "; ".join(problems))
        return

    dev = require_accelerator("engine_bank")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    C, T = cfg["data"]["context"], cfg["data"]["target"]
    K = int(meta["branch_len"])
    chunks = K // T
    if chunks * T != K:
        _write_unevaluated(args, res, f"branch_len {K} not divisible by target {T}")
        return
    model = build_model(cfg).to(dev)
    model.load_state_dict(ck.get("ema") or ck["model"])
    model.eval()
    scale = float(meta.get("px_per_unit", 0.15))
    rows = []
    for obs in real_rows:
        if not (obs.eligible_lr or obs.eligible_jump):
            continue
        ctx_np = bank["ctx"][obs.state_id]
        if ctx_np.shape[0] < C:
            continue
        ctx = torch.from_numpy(ctx_np[-C:].copy()).permute(3, 0, 1, 2).float()[None] \
            .to(dev) / 127.5 - 1
        eps = shared_noise(T, chunks, (1, 3, T, 36, 48), seed=7919 + obs.state_id)
        model_obs = {}
        for tag in OBS_BRANCHES:
            acts = torch.full((1, chunks * T), int(MASKS[tag]), dtype=torch.long)
            frames = probe_rollouts(model, ctx, acts, chunks, T, dev, eps)
            model_obs[tag] = player_metrics(frames)
        lr_correct = jump_correct = None
        if obs.eligible_lr:
            # SAME rule as the positive control (direction + two-sided amplitude)
            lr_correct = _lr_ok(model_obs["left"], model_obs["right"],
                                obs.gt_dx_left, obs.gt_dx_right, scale)
            if lr_correct is None:
                lr_correct = False
        if obs.eligible_jump:
            print_pre = None
            jump_correct = _jump_ok(model_obs["jump"], model_obs["noop"],
                                    obs.gt_jump, obs.gt_noop, scale)
            if jump_correct is None:
                jump_correct = False
        rows.append(StateObs(state_id=obs.state_id, group=obs.group,
                             gt_dx_left=obs.gt_dx_left, gt_dx_right=obs.gt_dx_right,
                             gt_jump=obs.gt_jump, gt_noop=obs.gt_noop, scale=scale,
                             real=model_obs, eligible_lr=obs.eligible_lr,
                             eligible_jump=obs.eligible_jump,
                             lr_correct=lr_correct, jump_correct=jump_correct))
        res["rows"].append({
            "id": obs.state_id, "group": obs.group,
            "eligible_lr": obs.eligible_lr, "eligible_jump": obs.eligible_jump,
            "real_left_dx": obs.real["left"]["world_dx"],
            "real_right_dx": obs.real["right"]["world_dx"],
            "model_left_dx": model_obs["left"]["world_dx"],
            "model_right_dx": model_obs["right"]["world_dx"],
            "real_jump_peak": obs.real["jump"]["peak_up"],
            "real_noop_peak": obs.real["noop"]["peak_up"],
            "model_jump_peak": model_obs["jump"]["peak_up"],
            "model_noop_peak": model_obs["noop"]["peak_up"],
            "lr_correct": lr_correct, "jump_correct": jump_correct})
    decision = gate_decision(rows, pc)
    res.update({"gate_status": decision["status"], "decision": decision,
                "states": len(rows)})
    op = Path(args.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    for _k in ("gate_status", "decision", "gates"):
        res.pop(_k, None)
    op.with_suffix(".json").write_text(json.dumps(res, indent=1))
    lines = ["# Engine same-state control gate (DEPRECATED / DIAGNOSTIC ONLY)", "",
             "- accuracy-only output; NOT certification. Use "
             "gamewm.scripts.action_gate_v2 for certified 50% floor results.", "",
             f"- ckpt `{args.ckpt}` | bank `{args.bank}` (sha256 {bank_sha[:16]}...)",
             f"- positive control: **{pc['status']}** "
             f"(real LR {pc.get('lr_real_pass_rate', 0):.1%}, "
             f"JUMP {pc.get('jump_real_pass_rate', 0):.1%}; "
             f"shuffled LR {pc.get('lr_shuffled_pass_rate', 0):.1%}, "
             f"JUMP {pc.get('jump_shuffled_pass_rate', 0):.1%})",
             f"- gate status: **{decision['status']}**"]
    if decision["status"] != "EVALUATED":
        lines.append(f"- reason: {decision.get('reason', '')}")
    else:
        for name, p in decision["probes"].items():
            lines.append(f"- {name}: **{p['accuracy']:.1%}** (95% CI "
                         f"{p['ci'][0]:.2f}-{p['ci'][1]:.2f}, groups {p['n_groups']})")
        lines.append(f"- diagnostic accuracy pass (NOT certification): "
                     f"{decision['pass']}")
    op.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--states", type=int, default=60)
    b.add_argument("--workers", type=int, default=12)
    b.add_argument("--branch-len", type=int, default=60)
    b.add_argument("--context", type=int, default=16)
    b.add_argument("--turbo", type=int, default=120)
    b.add_argument("--out", default="data/engine_bank/l1_branch_bank.npz")
    b.add_argument("--prefix-dir", default="right", choices=["left", "right"])
    b.add_argument("--prefix-step", type=int, default=2,
                   help="frames between prefixes; larger = more distinct settled states")
    b.add_argument("--prefix-start", type=int, default=0,
                   help="offset in prefix units for disjoint fresh banks")
    b.add_argument("--prefix-min", type=int, default=PREFIX_MIN,
                   help="minimum prefix length in frames (default 60)")
    b.set_defaults(func=build)
    s = sub.add_parser("score")
    s.add_argument("--bank", default="data/engine_bank/l1_branch_bank.npz")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--out", default="reports/engine_bank_gate.md")
    s.add_argument("--neutral-actions", action="store_true")
    s.set_defaults(func=score)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
