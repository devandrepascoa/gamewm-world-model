import argparse
import glob
import hashlib
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.environ.get("GAMEWM_SRC", "src"))
from gamewm.data.dataset96 import (EXPECTED_INVENTORY, SRC_SPLIT, interval_flags,
                                   map_action_ids, map_frames, run_horizon_support)


def sha256_files(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(os.path.basename(p).encode())
        h.update(hashlib.sha256(open(p, "rb").read()).digest())
    return h.hexdigest()


def clip_length_events(clean, lo, ids):
    """Jump/reversal event counts on eligible supervised transitions for clip length 5/6/7."""
    out = {}
    for L in (5, 6, 7):
        if len(clean) < L:
            out[str(L)] = {"jump": 0, "reversal": 0, "windows": 0}; continue
        jump = rev = windows = 0
        for s in range(0, len(clean) - L + 1):
            if not clean[s:s + L].all():
                continue
            windows += 1
            for j in range(s, s + L - 1):
                a, b = int(ids[lo[j]]), int(ids[lo[j + 1]])
                if ((a ^ b) & 2) != 0:
                    jump += 1
                if {a >> 2, b >> 2} == {1, 2}:
                    rev += 1
        out[str(L)] = {"jump": jump, "reversal": rev, "windows": windows}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/supertux_l1_48")
    ap.add_argument("--out", default="reports/dataset96_audit")
    args = ap.parse_args()
    root = args.data_root
    report = {"data_root": root, "mapping": "i(k)=floor((4k+1)/3); labels [lo,hi); validity [lo,hi]",
              "splits": {}, "gate": {}, "expected_inventory": EXPECTED_INVENTORY}
    inv_paths = {}
    for split, src in SRC_SPLIT.items():
        inv = sorted(p for p in glob.glob(os.path.join(root, "valid", split, "*.npy"))
                     if os.path.isfile(os.path.join(root, "shards", src, os.path.basename(p))))
        inv_paths[split] = inv
        support = {"1s": 0, "3s": 0, "5s": 0, "30s": 0}
        esupport = {"1s": 0, "3s": 0, "5s": 0, "30s": 0}
        id_clean = Counter()
        ev = {str(L): {"jump": 0, "reversal": 0, "windows": 0} for L in (5, 6, 7)}
        clean_total = valid_total = jump_total = 0
        for p in inv:
            name = os.path.basename(p)
            v = np.load(p)
            a = np.load(os.path.join(root, "actions", src, name))
            ids = map_action_ids(a)
            clean, valid_span, i, lo, hi = interval_flags(v, ids)
            clean_total += int(clean.sum())
            valid_total += int(valid_span.sum())
            for k in np.flatnonzero(clean):
                id_clean[int(ids[lo[k]])] += 1
                if k > 0 and ((int(ids[lo[k]]) ^ int(ids[lo[k - 1]])) & 2):
                    jump_total += 1
            for tag, h in (("1s", 16), ("3s", 48), ("5s", 80), ("30s", 480)):
                support[tag] += int(run_horizon_support(clean, h))
                esupport[tag] += int(run_horizon_support(valid_span, h))
            for L, d in clip_length_events(clean, lo, ids).items():
                ev[L]["jump"] += d["jump"]; ev[L]["reversal"] += d["reversal"]
                ev[L]["windows"] += d["windows"]
        report["splits"][split] = {
            "runs_inventory": len(inv), "runs_with_horizon": support,
            "runs_with_horizon_validity_only": esupport,
            "valid_intervals": valid_total, "clean_intervals": clean_total,
            "clean_ratio": clean_total / valid_total if valid_total else 0.0,
            "clean_per_id": {str(k): int(x) for k, x in sorted(id_clean.items())},
            "missing_ids": [str(k) for k in range(12) if k not in id_clean],
            "jump_clean_intervals": jump_total,
            "event_counts_by_clip_length": ev,
            "content_sha": sha256_files(inv),
            "inventory_ok": len(inv) == EXPECTED_INVENTORY[split],
        }
    tr = report["splits"]["train"]
    gate = {
        "inventory_matches_pinned": all(report["splits"][s]["inventory_ok"] for s in SRC_SPLIT),
        "clean_train_intervals_ge_100k": tr["clean_intervals"] >= 100_000,
        "every_id_ge_500_clean": all(int(tr["clean_per_id"].get(str(k), 0)) >= 500 for k in range(12)),
    }
    for L in ("5", "6", "7"):
        d = tr["event_counts_by_clip_length"][L]
        gate[f"clip{L}_jump_ge_5k"] = d["jump"] >= 5_000
        gate[f"clip{L}_reversal_ge_5k"] = d["reversal"] >= 5_000
    report["gate"] = gate
    report["launch_blocked"] = not all(gate.values())
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out + ".json", "w").write(json.dumps(report, indent=1, default=str))
    lines = ["# 96x64/16Hz dataset L0 audit (v8 rule)", "", report["mapping"], ""]
    for split in SRC_SPLIT:
        s = report["splits"][split]
        lines += [f"## {split}", f"- inventory {s['runs_inventory']} (ok={s['inventory_ok']}) | "
                  f"valid intervals {s['valid_intervals']} | clean {s['clean_intervals']} "
                  f"({s['clean_ratio']:.1%})",
                  f"- L0-clean horizons {s['runs_with_horizon']} | validity-only horizons "
                  f"{s['runs_with_horizon_validity_only']}",
                  f"- clean per ID {s['clean_per_id']} | missing {s['missing_ids']}",
                  f"- events by clip length {s['event_counts_by_clip_length']}",
                  f"- content sha {s['content_sha']}", ""]
    lines += ["## Launch gate", json.dumps(gate, indent=1),
              f"- **launch_blocked = {report['launch_blocked']}**"]
    open(args.out + ".md", "w").write("\n".join(lines))
    print(json.dumps({k: tr[k] for k in ("clean_intervals", "runs_with_horizon",
                                         "event_counts_by_clip_length")}, indent=1))
    print("gate:", json.dumps(gate), "blocked:", report["launch_blocked"])


if __name__ == "__main__":
    main()
