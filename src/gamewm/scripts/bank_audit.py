"""Audit engine-bank settled states: duplicates within a bank and overlap with a reference bank.

    python -m gamewm.scripts.bank_audit --bank data/engine_bank/l1_branch_bank_fresh.npz \
        --ref data/engine_bank/l1_branch_bank.npz \
        --write-distinct data/engine_bank/l1_branch_bank_fresh_distinct.npz
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def state_key(bank, i, x_tol=6.0, y_tol=6.0, v_tol=2.0):
    """Engine-state key: settled x/y/grounded/velocity with explicit tolerances."""
    if "state_x" not in bank.files:
        return None
    x = round(float(bank["state_x"][i]) / x_tol)
    y = round(float(bank["state_y"][i]) / y_tol)
    g = round(float(bank["on_ground"][i]))
    v = round(float(bank["vel_x"][i]) / v_tol) if "vel_x" in bank.files else 0
    return (x, y, g, v)


def load_state(bank):
    if "state_x" not in bank.files:
        return None
    return list(zip(np.asarray(bank["state_x"], np.float32),
                    np.asarray(bank["state_y"], np.float32),
                    np.asarray(bank["on_ground"], np.float32),
                    np.asarray(bank.get("vel_x", np.zeros(len(bank["state_x"]))),
                               np.float32)))


def signatures(bank, size=8):
    """Tiny grayscale signature of the settled context (last context frame)."""
    ctx = bank["ctx"]  # (N,16,36,48,3)
    sigs = []
    for i in range(ctx.shape[0]):
        g = cv2.cvtColor(ctx[i, -1], cv2.COLOR_RGB2GRAY)
        sigs.append(cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32))
    return np.stack(sigs)


def nearest(sigs, ref_sigs):
    a = sigs.reshape(len(sigs), -1)
    b = ref_sigs.reshape(len(ref_sigs), -1)
    d = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1) ** 0.5
    return d.min(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--dup-thresh", type=float, default=6.0)
    ap.add_argument("--overlap-thresh", type=float, default=6.0)
    ap.add_argument("--write-distinct", default=None)
    args = ap.parse_args()

    bank = np.load(args.bank, allow_pickle=True)
    sigs = signatures(bank)
    n = len(sigs)
    keys = [state_key(bank, i) for i in range(n)]
    keep = []
    for i in range(n):
        dup = False
        for j in keep:
            d = float(np.linalg.norm(sigs[i].reshape(-1) - sigs[j].reshape(-1)))
            same_state = keys[i] == keys[j] if keys[i] is not None else True
            if same_state and d <= args.dup_thresh:
                dup = True
                break
        if not dup:
            keep.append(i)
    print(f"internal duplicates (same engine state + near-identical frame): "
          f"{n - len(keep)} / {n} -> {len(keep)} distinct states")

    overlap = 0
    if args.ref:
        ref = np.load(args.ref, allow_pickle=True)
        ref_sigs = signatures(ref)
        dmin = nearest(sigs, ref_sigs)
        overlap = int((dmin <= args.overlap_thresh).sum())
        print(f"near-overlap with reference: {overlap} / {n} states "
              f"(min dist mean {dmin.mean():.2f})")
        # distinct = not duplicate internally AND not overlapping the reference
        keep = [i for i in keep if dmin[i] > args.overlap_thresh]
        print(f"distinct & non-overlapping: {len(keep)} / {n}")

    if args.write_distinct:
        # group id per ORIGINAL row: index of the kept representative it maps to
        group_of = np.full(n, -1, np.int64)
        for gid, row in enumerate(keep):
            group_of[row] = gid
        for i in range(n):
            if group_of[i] >= 0:
                continue
            # provenance ONLY when a qualifying duplicate match exists
            best, bd = -1, 1e9
            for gid, row in enumerate(keep):
                same_state = keys[i] == keys[row] if keys[i] is not None else False
                d = float(np.linalg.norm(sigs[i].reshape(-1) - sigs[row].reshape(-1)))
                if same_state and d <= args.dup_thresh and d < bd:
                    best, bd = gid, d
            group_of[i] = best  # -1 = unknown (overlap-only / non-qualifying removal)
        payload = {}
        for k in bank.files:
            arr = np.asarray(bank[k])
            if arr.ndim >= 1 and arr.shape[0] == n and k != "audit_keep":
                payload[k] = arr[keep]
            else:
                payload[k] = arr
        # group ids ALIGNED TO FILTERED ROWS (scorer/dataset index filtered rows);
        # the source-length mapping is kept separately for provenance.
        payload["audit_keep"] = np.array(keep, np.int64)
        payload["audit_eligible"] = np.array([len(keep)], np.int64)
        payload["audit_group"] = np.arange(len(keep), dtype=np.int64)
        payload["audit_group_source"] = group_of
        payload["audit_distinct_group"] = np.arange(len(keep), dtype=np.int64)
        # metadata counts must reflect the FILTERED bank
        meta = {}
        if "meta" in bank.files:
            try:
                meta = json.loads(str(bank["meta"]))
            except Exception:
                meta = {}
        meta["source_states"] = int(n)
        meta["states"] = int(len(keep))
        meta["audit"] = {"distinct": int(len(keep)), "source": int(n),
                         "overlap_with_ref": int(overlap)}
        payload["meta"] = np.array(json.dumps(meta))
        out = Path(args.write_distinct)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **payload)
        # round-trip validation: reload and verify identity/shape invariants
        rt = np.load(out, allow_pickle=True)
        rt_meta = json.loads(str(rt["meta"]))
        assert int(rt_meta["states"]) == len(keep), "metadata states mismatch"
        assert int(rt["ctx"].shape[0]) == len(keep), "ctx rows mismatch"
        for tag in ("left", "right", "jump", "noop"):
            key = f"frames_{tag}"
            if key in rt.files:
                assert int(rt[key].shape[0]) == len(keep), f"{key} rows mismatch"
        assert int(rt["audit_group"].shape[0]) == len(keep), "audit_group not aligned to filtered rows"
        assert int(rt["audit_group_source"].shape[0]) == n, "audit_group_source rows mismatch"
        print(f"wrote {out} with {len(keep)} states (meta round-trip verified)")
        # frozen manifest: validate the SOURCE bank we read, then run the
        # positive control on the FILTERED distinct rows and bind that verdict.
        import hashlib
        h = hashlib.sha256(out.read_bytes()).hexdigest()
        src_sha = hashlib.sha256(Path(args.bank).read_bytes()).hexdigest()
        src_frozen = Path(str(args.bank) + ".frozen.json")
        src_sha_ok = False
        if src_frozen.exists():
            try:
                rf = json.loads(src_frozen.read_text())
                src_sha_ok = rf.get("sha256") == src_sha
            except Exception:
                src_sha_ok = False
        try:
            import tempfile
            from gamewm.eval.action_observables import positive_control
            with tempfile.NamedTemporaryFile(suffix=".npz") as tf:
                np.savez_compressed(tf.name, **payload)
                filtered = np.load(tf.name, allow_pickle=True)
                pc, _ = positive_control(filtered)
            pc_info = {"status": pc["status"],
                       "reason": pc.get("reason", ""),
                       "measurable_lr_groups": pc.get("measurable_lr_groups", 0),
                       "measurable_jump_groups": pc.get("measurable_jump_groups", 0)}
        except Exception as exc:
            pc_info = {"status": "UNEVALUATED",
                       "reason": f"positive control crashed: {exc}"}
        if not src_sha_ok:
            pc_info["status"] = "UNEVALUATED"
            pc_info["reason"] = "source bank SHA missing/mismatched against its frozen manifest"
        man = {"bank_path": str(out), "sha256": h, "states": int(len(keep)),
               "source_states": int(n), "source_sha256": src_sha,
               "source_sha_verified": bool(src_sha_ok),
               "audit": {"distinct": int(len(keep)),
                         "overlap_with_ref": int(overlap)},
               "groups": list(range(int(len(keep)))),
               "n_groups": int(len(keep)),
               "positive_control": pc_info,
               "status": "AUDITED" if len(keep) >= 50 else "INSUFFICIENT"}
        Path(str(out) + ".frozen.json").write_text(json.dumps(man, indent=1))
    print("bank audit done")
    if len(keep) < 50:
        print(f"INSUFFICIENT: only {len(keep)} eligible distinct states (<50 required)")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
