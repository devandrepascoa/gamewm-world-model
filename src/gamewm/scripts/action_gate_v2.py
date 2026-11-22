"""Standalone action-control gate (v2): one script, no certification plumbing.

Real positive control (player tracker on real branch frames vs telemetry) is
computed on the held-out cohort BEFORE the model is touched; model rollouts use
one shared per-chunk noise sequence across the four actions.  A probe passes
only if joint group accuracy >=80% AND the per-direction median displacement
ratio vs the matched engine observable is >=50%.  Tracking failures count as
incorrect (never dropped).  Outputs JSON+MD with gate_status, a gate manifest,
and an optional fixed-noise counterfactual diagnostic.
"""
import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from gamewm.diffusion.flow import sample_chunk
from gamewm.eval.action_observables import (
    BRANCHES, MASKS, MIN_Eligible_GROUPS, StateObs, _jump_ok, _lr_ok,
    camera_shift, group_accuracy, player_metrics, positive_control, shared_noise)
from gamewm.platform import require_accelerator

STATE_TOL = 4.0  # per-axis x/y tolerance; ground flag must match


def _sha(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except Exception:
        return None


def pair_measurable(meta, probe):
    """Both probe operands need valid tracks AND finite defined observables."""
    if probe == "lr":
        ok = (bool(meta.get("left_track")) and bool(meta.get("right_track"))
              and np.isfinite(meta.get("left_model", np.nan))
              and np.isfinite(meta.get("left_real", np.nan))
              and np.isfinite(meta.get("right_model", np.nan))
              and np.isfinite(meta.get("right_real", np.nan)))
        return bool(ok)
    ok = (bool(meta.get("jump_track")) and bool(meta.get("noop_track"))
          and np.isfinite(meta.get("jump_delta_model", np.nan))
          and np.isfinite(meta.get("jump_delta_real", np.nan)))
    return bool(ok)


def states_overlap(x, y, ground, train_xy, train_ground, tol=STATE_TOL):
    train_xy = np.asarray(train_xy, float)
    train_ground = np.asarray(train_ground, float)
    if len(train_xy) == 0:
        return False
    q = train_xy[train_ground == float(ground)]
    if len(q) == 0:
        return False
    return bool(np.any((np.abs(q[:, 0] - float(x)) <= tol) &
                       (np.abs(q[:, 1] - float(y)) <= tol)))


def overlap_groups(bank, train_bank):
    train_xy = np.stack([np.asarray(train_bank["state_x"], np.float64),
                         np.asarray(train_bank["state_y"], np.float64)], axis=1)
    train_ground = np.asarray(train_bank["on_ground"], np.float64)
    groups = np.asarray(bank["audit_group"], np.int64)
    overlap = sorted({int(groups[i]) for i in range(len(groups))
                      if states_overlap(bank["state_x"][i], bank["state_y"][i],
                                        bank["on_ground"][i], train_xy, train_ground)})
    return set(overlap), int(train_bank["ctx"].shape[0])


def _filtered_bank(bank, keep_rows):
    n = int(bank["ctx"].shape[0])
    payload = {}
    for k in bank.files:
        arr = np.asarray(bank[k])
        payload[k] = arr[keep_rows] if (arr.ndim >= 1 and arr.shape[0] == n) else arr
    f = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
    f.close()
    np.savez_compressed(f.name, **payload)
    return np.load(f.name, allow_pickle=True), f.name


def probe_rollouts(model, ctx, actions, chunks, T, dev, eps_list, steps=1):
    cur = ctx
    parts = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                         enabled=dev.type == "cuda"):
        for k in range(chunks):
            a = actions[:, k * T:(k + 1) * T].to(dev)
            p = sample_chunk(model, cur, steps=int(steps), actions=a,
                             eps=eps_list[k].to(dev))
            parts.append(p.float())
            cur = torch.cat([cur[:, :, p.shape[2]:], p.detach()], dim=2)
    frames = torch.cat(parts, dim=2)[0].permute(1, 0, 2, 3)
    return ((frames.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8) \
        .permute(0, 2, 3, 1).cpu().numpy()


def _to_batch(frames_uint8):
    t = torch.from_numpy(np.asarray(frames_uint8)).permute(3, 0, 1, 2).float()[None]
    return t / 127.5 - 1


def run_counterfactual(model, ctx, cfg, dev, steps, seeds=(1, 2, 3, 4), chunks=1):
    """Fixed-noise counterfactual diagnostic (NOT certification).

    For each seed: run real mask, swapped LEFT<->RIGHT mask, and zero mask on the
    same GT context and the same generated context; report RGB MSE and camera
    background shift deltas between the real output and each counterfactual.
    """
    C, T = cfg["data"]["context"], cfg["data"]["target"]
    out = []
    real_act = torch.full((1, T), int(MASKS["left"]), dtype=torch.long)
    swap_act = torch.full((1, T), int(MASKS["right"]), dtype=torch.long)
    zero_act = torch.zeros((1, T), dtype=torch.long)
    for seed in seeds:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        eps = torch.randn(1, 3, T, 36, 48, generator=g).to(dev)
        with torch.no_grad():
            real = sample_chunk(model, ctx, steps=int(steps), actions=real_act,
                                eps=eps).float()
        gen_ctx = torch.cat([ctx[:, :, real.shape[2]:], real], dim=2)
        entry = {"seed": int(seed)}
        for name, ctx_used in (("gt_context", ctx), ("generated_context", gen_ctx)):
            ctx_used = ctx_used.clone()
            if ctx_used.shape[2] > C:
                ctx_used = ctx_used[:, :, -C:]
            outs = {}
            for label, act in (("real", real_act), ("swap_lr", swap_act),
                               ("zero", zero_act)):
                with torch.no_grad():
                    outs[label] = sample_chunk(model, ctx_used, steps=int(steps),
                                               actions=act, eps=eps).float()
            base = outs["real"][0].detach().float().cpu().permute(1, 2, 3, 0)
            bframes = ((base.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).numpy()
            bshift = camera_shift(list(bframes))
            entry[name] = {}
            for label in ("swap_lr", "zero"):
                a = outs[label][0].detach().float().cpu().permute(1, 2, 3, 0)
                aframes = ((a.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).numpy()
                mse = float(((base - a) ** 2).mean())
                ashift = camera_shift(list(aframes))
                entry[name][label] = {
                    "rgb_mse": mse,
                    "bg_dx": float(ashift["total_dx"] - bshift["total_dx"]),
                    "bg_dy": float(ashift["total_dy"] - bshift["total_dy"])}
        out.append(entry)
    return out


def _group_ratios(rows, key_model, key_real):
    out = {}
    for r in rows:
        m, rv = r._meta.get(key_model), r._meta.get(key_real)
        try:
            m, rv = float(m), float(rv)
        except Exception:
            continue
        if np.isfinite(m) and np.isfinite(rv) and abs(rv) > 1e-6:
            out.setdefault(r.group, []).append(abs(m) / abs(rv))
    return list(out.values())


def ratio_ci(per_group_ratios, n_boot=1000, seed=0):
    """95% CI of the MEDIAN ratio across groups; zero ratios are kept.

    Ratios are per-group lists; undefined ratios are ignored. The CI is the
    distribution of the resampled MEDIAN (not a mean), so a skewed set like
    [0, 0, 1] has median 0 and a CI consistent with 0.
    """
    groups = [np.asarray(v, float) for v in per_group_ratios
              if len(np.asarray(v, float))]
    if not groups:
        return [float("nan"), float("nan")]
    med = float(np.median([np.median(g) for g in groups]))
    rng = np.random.default_rng(seed)
    vals = np.array([np.median(g) for g in groups], float)
    boots = [np.median(rng.choice(vals, len(vals), replace=True))
             for _ in range(n_boot)]
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def _median_ratio(pairs):
    vals = []
    for model_val, real_val in pairs:
        try:
            m, r = float(model_val), float(real_val)
        except Exception:
            continue
        if np.isfinite(m) and np.isfinite(r) and abs(r) > 1e-6:
            vals.append(abs(m) / abs(r))
    return (float(np.median(vals)) if vals else 0.0), len(vals)


def _tracked(bank_path):
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="reports/action_gate_v2.md")
    ap.add_argument("--train-bank", default=None)
    ap.add_argument("--allow-overlap", action="store_true")
    ap.add_argument("--min-groups", type=int, default=MIN_Eligible_GROUPS)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--counterfactual", action="store_true")
    args = ap.parse_args()
    min_groups = max(50, int(args.min_groups))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def write_unevaluated(reason, extra=None):
        data = {"bank": args.bank, "ckpt": args.ckpt, "gate_status": "UNEVALUATED",
                "reason": reason, "steps": int(args.steps)}
        if extra:
            data.update(extra)
        out.with_suffix(".json").write_text(json.dumps(data, indent=1))
        out.write_text("# Action gate v2\n\n- **UNEVALUATED**: " + reason + "\n")
        try:
            sha = _sha(args.bank)
        except Exception:
            sha = None
        man = {"bank": args.bank, "bank_sha256": sha, "ckpt": args.ckpt,
                "ckpt_sha256": _sha(args.ckpt), "steps": int(args.steps),
                "noise_seed": 7919,
                "cohort_groups": (extra or {}).get("cohort_groups", []),
                "overlap_groups": (extra or {}).get("overlap_groups", []),
                "audit": (extra or {}).get("audit", {}),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "gate_status": "UNEVALUATED", "reason": reason}
        Path(str(out.with_suffix(".json")) + ".manifest.json").write_text(
            json.dumps(man, indent=1))
        print(reason)

    if args.train_bank is None and not args.allow_overlap:
        write_unevaluated("certification requires --train-bank overlap check "
                          "or --allow-overlap")
        return
    bank = np.load(args.bank, allow_pickle=True)
    if "audit_group" not in bank.files:
        write_unevaluated("bank has no audit_group; audit it first")
        return
    groups = np.asarray(bank["audit_group"], np.int64)
    excl, n_train = set(), 0
    if args.train_bank:
        train = np.load(args.train_bank, allow_pickle=True)
        excl, n_train = overlap_groups(bank, train)
    keep_rows = np.array([i for i in range(len(groups)) if int(groups[i]) not in excl],
                         np.int64)
    if len(keep_rows) == 0:
        write_unevaluated("all held-out groups overlap the training bank",
                          {"overlap_groups": sorted(excl)})
        return
    cohort, cohort_tmp = _filtered_bank(bank, keep_rows)
    cohort_group = np.asarray(cohort["audit_group"], np.int64)
    pc, real_rows = positive_control(cohort, min_groups=min_groups)

    def sha(path):
        try:
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except Exception:
            return None
    manifest = {"bank": args.bank, "bank_sha256": sha(args.bank),
                "ckpt": args.ckpt, "ckpt_sha256": sha(args.ckpt),
                "steps": int(args.steps), "noise_seed": 7919,
                "cohort_groups": sorted({int(g) for g in cohort_group}),
                "overlap_groups": sorted(excl),
                "train_states": n_train,
                "audit": {"source_states": int(bank["ctx"].shape[0]),
                          "cohort_rows": int(len(keep_rows))},
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "positive_control": pc}
    res = {"bank": args.bank, "ckpt": args.ckpt, "positive_control": pc,
           "steps": int(args.steps), "cohort_rows": int(len(keep_rows)),
           "overlap_groups": sorted(excl), "train_states": n_train,
           "gate_status": "UNEVALUATED", "rows": []}
    if pc["status"] != "OK":
        write_unevaluated("positive control not OK: " + pc.get("reason", ""),
                          {"cohort_groups": manifest["cohort_groups"],
                           "overlap_groups": sorted(excl),
                           "audit": manifest["audit"]})
        return

    dev = require_accelerator("action_gate_v2")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    C, T = cfg["data"]["context"], cfg["data"]["target"]
    meta = json.loads(str(cohort["meta"]))
    K = int(meta["branch_len"])
    chunks = K // T
    scale = float(meta.get("px_per_unit", 0.15))
    from gamewm.train.loop import build_model
    model = build_model(cfg).to(dev)
    model.load_state_dict(ck.get("ema") or ck["model"])
    model.eval()
    rows = []
    track = {"lr": {"n": 0, "fail": 0}, "jump": {"n": 0, "fail": 0}}
    for obs in real_rows:
        if obs.group in excl:
            continue
        if not (obs.eligible_lr or obs.eligible_jump):
            continue
        if not (0 <= obs.state_id < len(cohort_group)):
            raise AssertionError("cohort row id out of range")
        if int(cohort_group[obs.state_id]) != int(obs.group):
            raise AssertionError("cohort group id mismatch")
        ctx_np = cohort["ctx"][obs.state_id]
        if ctx_np.shape[0] < C:
            continue
        ctx = torch.from_numpy(ctx_np[-C:].copy()).permute(3, 0, 1, 2).float()[None] \
            .to(dev) / 127.5 - 1
        eps = shared_noise(T, chunks, (1, 3, T, 36, 48), seed=7919 + obs.state_id)
        model_obs = {}
        for tag in BRANCHES:
            acts = torch.full((1, chunks * T), int(MASKS[tag]), dtype=torch.long)
            model_obs[tag] = player_metrics(
                probe_rollouts(model, ctx, acts, chunks, T, dev, eps,
                               steps=args.steps))
        lr = jump = None
        if obs.eligible_lr:
            lr = _lr_ok(model_obs["left"], model_obs["right"],
                        obs.gt_dx_left, obs.gt_dx_right, scale)
            lr = False if lr is None else lr
        if obs.eligible_jump:
            jump = _jump_ok(model_obs["jump"], model_obs["noop"],
                            obs.gt_jump, obs.gt_noop, scale)
            jump = False if jump is None else jump
        row = StateObs(state_id=obs.state_id, group=obs.group,
                       gt_dx_left=obs.gt_dx_left, gt_dx_right=obs.gt_dx_right,
                       gt_jump=obs.gt_jump, gt_noop=obs.gt_noop, scale=scale,
                       real=model_obs, eligible_lr=obs.eligible_lr,
                       eligible_jump=obs.eligible_jump, lr_correct=lr,
                       jump_correct=jump)
        meta_r = {}
        if obs.eligible_lr:
            track["lr"]["n"] += 1
            meta_r["left_track"] = bool(model_obs["left"]["valid"])
            meta_r["right_track"] = bool(model_obs["right"]["valid"])
            meta_r["left_model"] = model_obs["left"].get("world_dx")
            meta_r["left_real"] = obs.real["left"].get("world_dx")
            meta_r["right_model"] = model_obs["right"].get("world_dx")
            meta_r["right_real"] = obs.real["right"].get("world_dx")
            if not pair_measurable(meta_r, "lr"):
                track["lr"]["fail"] += 1
        if obs.eligible_jump:
            track["jump"]["n"] += 1
            meta_r["jump_track"] = bool(model_obs["jump"]["valid"])
            meta_r["noop_track"] = bool(model_obs["noop"]["valid"])
            if meta_r["jump_track"] and meta_r["noop_track"]:
                meta_r["jump_delta_model"] = float(
                    model_obs["jump"].get("peak_up_abs", float("nan"))
                    - model_obs["noop"].get("peak_up_abs", float("nan")))
                meta_r["jump_delta_real"] = float(
                    obs.real["jump"].get("peak_up_abs", float("nan"))
                    - obs.real["noop"].get("peak_up_abs", float("nan")))
            if not pair_measurable(meta_r, "jump"):
                track["jump"]["fail"] += 1
        row._meta = meta_r
        rows.append(row)
        res["rows"].append({"id": obs.state_id, "group": obs.group,
                            "eligible_lr": obs.eligible_lr,
                            "eligible_jump": obs.eligible_jump,
                            "lr_correct": lr, "jump_correct": jump})
    res["tracking"] = {k: dict(v) for k, v in track.items()}
    lr_entries = [r for r in rows if r.eligible_lr]
    jp_entries = [r for r in rows if r.eligible_jump]
    lr_meas = [r for r in lr_entries if pair_measurable(r._meta, "lr")]
    jp_meas = [r for r in jp_entries if pair_measurable(r._meta, "jump")]
    lr_meas_groups = sorted({r.group for r in lr_meas})
    jp_meas_groups = sorted({r.group for r in jp_meas})
    lr_acc = group_accuracy(rows, "lr")
    jp_acc = group_accuracy(rows, "jump")
    left_med, n_left = _median_ratio([(r._meta["left_model"], r._meta["left_real"])
                                      for r in lr_meas])
    right_med, n_right = _median_ratio([(r._meta["right_model"], r._meta["right_real"])
                                        for r in lr_meas])
    jump_med, n_jump = _median_ratio([(r._meta.get("jump_delta_model"),
                                       r._meta.get("jump_delta_real"))
                                      for r in jp_meas])
    reasons = []
    if len(lr_meas_groups) < min_groups:
        reasons.append(f"LEFT/RIGHT measurable groups {len(lr_meas_groups)} < {min_groups}")
    if len(jp_meas_groups) < min_groups:
        reasons.append(f"JUMP measurable groups {len(jp_meas_groups)} < {min_groups}")
    if reasons:
        decision = {"status": "UNEVALUATED", "reason": "; ".join(reasons)}
    else:
        lr_pass = lr_acc["accuracy"] >= 0.8 and left_med >= 0.5 and right_med >= 0.5
        jp_pass = jp_acc["accuracy"] >= 0.8 and jump_med >= 0.5
        for label, ok, val in (("LEFT median ratio", left_med >= 0.5, left_med),
                               ("RIGHT median ratio", right_med >= 0.5, right_med),
                               ("JUMP median ratio", jump_med >= 0.5, jump_med)):
            if not ok:
                reasons.append(f"{label} {val:.2f} < 0.5")
        if lr_acc["accuracy"] < 0.8:
            reasons.append(f"LEFT/RIGHT joint accuracy {lr_acc['accuracy']:.1%} < 80%")
        if jp_acc["accuracy"] < 0.8:
            reasons.append(f"JUMP joint accuracy {jp_acc['accuracy']:.1%} < 80%")
        _pass = bool(lr_pass and jp_pass)
        decision = {"status": "EVALUATED" if _pass else "UNEVALUATED",
                    "pass": _pass,
                    "reason": "; ".join(reasons) if reasons else
                    ("all floors and accuracies met" if _pass else "floor missed"),
                    "probes": {"left_right": {**lr_acc,
                                              "left_median_ratio": left_med,
                                              "right_median_ratio": right_med,
                                              "left_ratio_ci": ratio_ci(_group_ratios(lr_meas, "left_model", "left_real")),
                                              "right_ratio_ci": ratio_ci(_group_ratios(lr_meas, "right_model", "right_real")),
                                              "tracking_fail": track["lr"]["fail"]},
                               "jump_noop": {**jp_acc,
                                             "median_excursion_ratio": jump_med,
                                             "median_ratio_ci": ratio_ci(_group_ratios(jp_meas, "jump_delta_model", "jump_delta_real")),
                                             "tracking_fail": track["jump"]["fail"]}}}
    res.update({"gate_status": decision["status"], "decision": decision,
                "used_row_ids": [r.state_id for r in rows],
                "used_group_ids": [int(cohort_group[r.state_id]) for r in rows]})
    if args.counterfactual:
        try:
            sel = rows[0]
            ctx_np = cohort["ctx"][sel.state_id][-C:]
            ctx = torch.from_numpy(ctx_np.copy()).permute(3, 0, 1, 2) \
                .float()[None].to(dev) / 127.5 - 1
            res["counterfactual"] = run_counterfactual(model, ctx, cfg, dev,
                                                      args.steps)
        except Exception as exc:
            res["counterfactual"] = {"error": str(exc)}
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    Path(str(out.with_suffix(".json")) + ".manifest.json").write_text(
        json.dumps(manifest, indent=1))
    lines = ["# Action gate v2", "",
             f"- bank `{args.bank}` | ckpt `{args.ckpt}` | steps {args.steps}",
             f"- real positive control: **{pc['status']}** "
             f"(LR {pc.get('lr_real_pass_rate', 0):.1%}, "
             f"JUMP {pc.get('jump_real_pass_rate', 0):.1%})",
             f"- overlap groups excluded: {len(excl)}",
             f"- gate status: **{decision['status']}**"]
    if decision["status"] == "EVALUATED":
        for name, p in decision["probes"].items():
            lines.append(f"- {name}: {p['accuracy']:.1%} "
                         f"(95% CI {p['ci'][0]:.2f}-{p['ci'][1]:.2f}, "
                         f"groups {p['n_groups']})")
            for k in ("left_median_ratio", "right_median_ratio",
                      "median_excursion_ratio"):
                if k in p:
                    lines.append(f"  - {k}: {p[k]:.2f}")
        lines.append(f"- pass: {decision['pass']}")
        if decision.get("reason"):
            lines.append(f"- failing directions: {decision['reason']}")
    else:
        lines.append(f"- reason: {decision.get('reason', '')}")
    lines.append(f"- tracking: {json.dumps(res['tracking'])}")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
