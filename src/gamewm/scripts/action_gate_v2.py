"""Standalone action-control gate (v2): one script, no manifests/pipelines.

    python -m gamewm.scripts.action_gate_v2 --bank data/engine_bank/BANK.npz \
        --ckpt CKPT --out reports/gate.md [--train-bank OTHER.npz]

Real positive control (player tracker on real branch frames vs engine
telemetry) is computed BEFORE the model is touched.  Model rollouts use one
shared per-chunk noise sequence across the four actions.  Accuracy is
group-level (audit_group required) and requires >=50 DISTINCT eligible groups
per probe.  Output gate_status is EVALUATED or UNEVALUATED; never a pass
without a passing real positive control.
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from gamewm.diffusion.flow import sample_chunk
from gamewm.eval.action_observables import (
    BRANCHES, MASKS, MIN_Eligible_GROUPS, StateObs, _jump_ok, _lr_ok,
    gate_decision, player_metrics, positive_control, shared_noise)
from gamewm.platform import require_accelerator


STATE_TOL = 4.0  # explicit per-axis tolerance (x and y), ground must match


def states_overlap(x, y, ground, train_xy, train_ground, tol=STATE_TOL):
    """Per-axis near-exact overlap: |dx|<=tol AND |dy|<=tol AND same ground."""
    train_xy = np.asarray(train_xy, float)
    train_ground = np.asarray(train_ground, float)
    if len(train_xy) == 0:
        return False
    q = train_xy[train_ground == float(ground)]
    if len(q) == 0:
        return False
    return bool(np.any((np.abs(q[:, 0] - float(x)) <= tol) &
                       (np.abs(q[:, 1] - float(y)) <= tol)))


def _near_state(bank, i, train_xy, train_ground):
    return states_overlap(float(bank["state_x"][i]), float(bank["state_y"][i]),
                          float(bank["on_ground"][i]), train_xy, train_ground)


def overlap_groups(bank, train_bank):
    """Groups whose settled state is (near-)identical to ANY training state."""
    n_train = int(train_bank["ctx"].shape[0])
    train_xy = np.stack([np.asarray(train_bank["state_x"], np.float64),
                         np.asarray(train_bank["state_y"], np.float64)], axis=1)
    train_ground = np.asarray(train_bank["on_ground"], np.float64)
    groups = np.asarray(bank["audit_group"], np.int64)
    overlap = sorted({int(groups[i]) for i in range(len(groups))
                      if _near_state(bank, i, train_xy, train_ground)})
    return set(overlap), n_train


def _filtered_bank(bank, keep_rows):
    """Materialise a row subset as an npz-backed object (positive_control needs .files)."""
    n = int(bank["ctx"].shape[0])
    payload = {}
    for k in bank.files:
        arr = np.asarray(bank[k])
        if arr.ndim >= 1 and arr.shape[0] == n:
            payload[k] = arr[keep_rows]
        else:
            payload[k] = arr
    if "audit_group" in payload:
        # groups keep their original ids for reporting/bootstrap
        pass
    f = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
    f.close()
    np.savez_compressed(f.name, **payload)
    return np.load(f.name, allow_pickle=True), f.name


def probe_rollouts(model, ctx, actions, chunks, T, dev, eps_list):
    cur = ctx
    parts = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                         enabled=dev.type == "cuda"):
        for k in range(chunks):
            a = actions[:, k * T:(k + 1) * T].to(dev)
            eps = eps_list[k].to(dev)
            p = sample_chunk(model, cur, steps=1, actions=a, eps=eps)
            parts.append(p.float())
            cur = torch.cat([cur[:, :, p.shape[2]:], p.detach()], dim=2)
    frames = torch.cat(parts, dim=2)[0].permute(1, 0, 2, 3)
    return ((frames.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8) \
        .permute(0, 2, 3, 1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train-bank", default=None,
                    help="exclude fresh groups overlapping training states")
    ap.add_argument("--out", default="reports/action_gate_v2.md")
    ap.add_argument("--min-groups", type=int, default=MIN_Eligible_GROUPS)
    args = ap.parse_args()

    bank = np.load(args.bank, allow_pickle=True)
    if "audit_group" not in bank.files:
        raise SystemExit("bank has no audit_group; audit it first (no certification)")
    # certification floor is hard: CLI cannot lower it below 50
    min_groups = max(50, int(args.min_groups))
    groups = np.asarray(bank["audit_group"], np.int64)
    excl, n_train = set(), 0
    if args.train_bank:
        train = np.load(args.train_bank, allow_pickle=True)
        excl, n_train = overlap_groups(bank, train)
    # held-out cohort FIRST, then positive control and scoring on exactly that cohort
    keep_rows = np.array([i for i in range(len(groups)) if int(groups[i]) not in excl],
                         np.int64)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if len(keep_rows) == 0:
        res0 = {"bank": args.bank, "ckpt": args.ckpt,
                "overlap_groups": sorted(excl), "train_states": n_train,
                "heldout_rows": 0, "gate_status": "UNEVALUATED",
                "reason": "all held-out groups overlap the training bank"}
        out.with_suffix(".json").write_text(json.dumps(res0, indent=1))
        out.write_text("# Action gate v2\n\n- **UNEVALUATED**: " + res0["reason"] + "\n")
        print(res0["reason"])
        return
    cohort, cohort_tmp = _filtered_bank(bank, keep_rows)
    cohort_group = np.asarray(cohort["audit_group"], np.int64)
    pc, real_rows = positive_control(cohort, min_groups=min_groups)
    res = {"bank": args.bank, "ckpt": args.ckpt, "positive_control": pc,
           "cohort_rows": int(len(keep_rows)), "cohort_groups": sorted(set(int(g) for g in cohort_group)),
           "overlap_groups": sorted(excl), "train_states": n_train,
           "heldout_rows": int(len(keep_rows)), "min_groups": min_groups,
           "gate_status": "UNEVALUATED", "rows": []}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if pc["status"] != "OK":
        res["reason"] = "positive control not OK: " + pc.get("reason", "")
        out.with_suffix(".json").write_text(json.dumps(res, indent=1))
        out.write_text(f"# Action gate v2\n\n- **UNEVALUATED**: {res['reason']}\n"
                       f"- real LR {pc.get('lr_real_pass_rate', 0):.1%} | "
                       f"JUMP {pc.get('jump_real_pass_rate', 0):.1%} | "
                       f"measurable groups LR {pc.get('measurable_lr_groups', 0)}, "
                       f"JUMP {pc.get('measurable_jump_groups', 0)}\n")
        print(res["reason"])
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
    for obs in real_rows:
        if obs.group in excl:
            continue
        if not (obs.eligible_lr or obs.eligible_jump):
            continue
        # SINGLE SOURCE OF TRUTH: obs.state_id indexes the cohort npz, exactly
        # like positive_control's rows; never the unfiltered bank.
        if not (0 <= obs.state_id < len(cohort_group)):
            raise AssertionError("cohort row id out of range")
        if int(cohort_group[obs.state_id]) != int(obs.group):
            raise AssertionError("cohort group id mismatch between PC rows and bank")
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
                probe_rollouts(model, ctx, acts, chunks, T, dev, eps))
        lr = jump = None
        if obs.eligible_lr:
            lr = _lr_ok(model_obs["left"], model_obs["right"],
                        obs.gt_dx_left, obs.gt_dx_right, scale)
            lr = False if lr is None else lr
        if obs.eligible_jump:
            jump = _jump_ok(model_obs["jump"], model_obs["noop"],
                            obs.gt_jump, obs.gt_noop, scale)
            jump = False if jump is None else jump
        rows.append(StateObs(state_id=obs.state_id, group=obs.group,
                             gt_dx_left=obs.gt_dx_left, gt_dx_right=obs.gt_dx_right,
                             gt_jump=obs.gt_jump, gt_noop=obs.gt_noop, scale=scale,
                             real=model_obs, eligible_lr=obs.eligible_lr,
                             eligible_jump=obs.eligible_jump, lr_correct=lr,
                             jump_correct=jump))
    if len(rows) < min_groups:
        res["reason"] = (f"only {len(rows)} eligible groups after overlap exclusion "
                         f"(< {min_groups})")
        out.with_suffix(".json").write_text(json.dumps(res, indent=1))
        out.write_text(f"# Action gate v2\n\n- **UNEVALUATED**: {res['reason']}\n")
        print(res["reason"])
        return
    decision = gate_decision(rows, pc, min_groups=min_groups)
    used_ids = [r.state_id for r in rows]
    if len(set(used_ids)) != len(used_ids):
        raise AssertionError("duplicate cohort row ids used for rollouts")
    res.update({"gate_status": decision["status"], "decision": decision,
                "states": len(rows), "used_row_ids": used_ids,
                "used_group_ids": [int(cohort_group[i]) for i in used_ids]})
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    lines = ["# Action gate v2", "",
             f"- bank `{args.bank}` | ckpt `{args.ckpt}`",
             f"- real positive control: **{pc['status']}** "
             f"(LR {pc.get('lr_real_pass_rate', 0):.1%}, "
             f"JUMP {pc.get('jump_real_pass_rate', 0):.1%})",
             f"- fresh groups excluded for train overlap: {len(excl)}",
             f"- gate status: **{decision['status']}**"]
    if decision["status"] == "EVALUATED":
        for name, p in decision["probes"].items():
            lines.append(f"- {name}: {p['accuracy']:.1%} "
                         f"(CI {p['ci'][0]:.2f}-{p['ci'][1]:.2f}, groups {p['n_groups']})")
        lines.append(f"- pass: {decision['pass']}")
    else:
        lines.append(f"- reason: {decision.get('reason', '')}")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
