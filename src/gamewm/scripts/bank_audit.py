"""Audit engine-bank settled states: duplicates within a bank and overlap with a reference bank.

    python -m gamewm.scripts.bank_audit --bank data/engine_bank/l1_branch_bank_fresh.npz \
        --ref data/engine_bank/l1_branch_bank.npz \
        --write-distinct data/engine_bank/l1_branch_bank_fresh_distinct.npz
"""
import argparse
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
        payload = {}
        for k in bank.files:
            v = bank[k]
            payload[k] = v[keep] if getattr(v, "shape", [None])[0] == n else v
        payload["audit_keep"] = np.array(keep, np.int64)
        payload["audit_eligible"] = np.array([len(keep)], np.int64)
        out = Path(args.write_distinct)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **payload)
        print(f"wrote {out} with {len(keep)} states")
    if len(keep) < 50:
        print(f"WARNING: only {len(keep)} eligible distinct states (<50 required)")
    print("bank audit done")
    return 0 if len(keep) >= 50 else 1


if __name__ == "__main__":
    sys.exit(main())
