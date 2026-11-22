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
from pathlib import Path

import numpy as np
import torch

from gamewm.diffusion.flow import sample_chunk
from gamewm.eval.action_observables import (
    BRANCHES, MASKS, MIN_Eligible_GROUPS, StateObs, _jump_ok, _lr_ok,
    gate_decision, player_metrics, positive_control, shared_noise)
from gamewm.platform import require_accelerator


def _state_key(bank, i, xtol=6.0, ytol=6.0, vtol=2.0):
    return (round(float(bank["state_x"][i]) / xtol),
            round(float(bank["state_y"][i]) / ytol),
            round(float(bank["on_ground"][i])),
            round(float(bank["vel_x"][i]) / vtol))


def overlap_groups(bank, train_bank):
    """Groups of `bank` whose settled state duplicates a training-bank state."""
    train_keys = {_state_key(train_bank, i) for i in range(int(train_bank["ctx"].shape[0]))}
    groups = np.asarray(bank["audit_group"], np.int64)
    overlap = sorted({int(groups[i]) for i in range(len(groups))
                      if _state_key(bank, i) in train_keys})
    return set(overlap), len(train_keys)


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
    pc, real_rows = positive_control(bank, min_groups=args.min_groups)
    excl, n_train = set(), 0
    if args.train_bank:
        train = np.load(args.train_bank, allow_pickle=True)
        excl, n_train = overlap_groups(bank, train)
    res = {"bank": args.bank, "ckpt": args.ckpt, "positive_control": pc,
           "overlap_groups": sorted(excl), "train_states": n_train,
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
    meta = json.loads(str(bank["meta"]))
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
        ctx_np = bank["ctx"][obs.state_id]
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
    if len(rows) < args.min_groups:
        res["reason"] = (f"only {len(rows)} eligible groups after overlap exclusion "
                         f"(< {args.min_groups})")
        out.with_suffix(".json").write_text(json.dumps(res, indent=1))
        out.write_text(f"# Action gate v2\n\n- **UNEVALUATED**: {res['reason']}\n")
        print(res["reason"])
        return
    decision = gate_decision(rows, pc, min_groups=args.min_groups)
    res.update({"gate_status": decision["status"], "decision": decision,
                "states": len(rows)})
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
