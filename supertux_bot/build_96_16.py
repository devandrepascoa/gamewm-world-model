#!/usr/bin/env python3
"""Hashed L0 audit for the 96x64 / 16 Hz / 12-ID adaptation of data/supertux_l1_48.

Writes reports/dataset96_audit.json + .md. Read-only over the dataset.
Launch-blocking gate (plan v5): clean L0 train intervals >=100k, every ID >=500 clean
intervals, jump/reversal clean intervals >=5k each, all split files present.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.environ.get("GAMEWM_SRC", "src"))
from gamewm.data.dataset96 import (SRC_SPLIT, audit_run, map_action_ids,
                                   map_frames, validity_only_support)  # noqa: E402

RAW_MASK_DOC = {i: int(i) for i in range(64)}


def sha256_content(root, src, names):
    h = hashlib.sha256()
    for name in sorted(names):
        for sub, key in (("valid", None), ("actions", None), ("shards", None)):
            if sub == "valid":
                fp = os.path.join(root, "valid", "PLACEHOLDER", name)
                continue
        fp_v = glob.glob(os.path.join(root, "valid", "*", name))
        fp_a = os.path.join(root, "actions", src, name)
        fp_s = os.path.join(root, "shards", src, name)
        h.update(name.encode())
        if fp_v:
            h.update(hashlib.sha256(open(fp_v[0], "rb").read()).digest())
        else:
            h.update(b"MISSING_VALID")
        h.update(hashlib.sha256(open(fp_a, "rb").read()).digest() if os.path.exists(fp_a) else b"MISSING_ACTIONS")
        h.update(str(os.path.getsize(fp_s)).encode() if os.path.exists(fp_s) else b"MISSING_SHARD")
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/supertux_l1_48")
    ap.add_argument("--out", default="reports/dataset96_audit")
    args = ap.parse_args()
    root = args.data_root
    report = {"data_root": root, "mapping": "i(k)=floor((4k+1)/3)",
              "action_ids": "h*4 + jump*2 + action (both dirs -> none; UP/DOWN ignored)",
              "splits": {}, "gate": {}}
    tri = {"train": [], "val": [], "test": []}
    for split, src in SRC_SPLIT.items():
        inv = sorted(p for p in glob.glob(os.path.join(root, "valid", split, "*.npy"))
                     if os.path.isfile(os.path.join(root, "shards", src, os.path.basename(p))))
        id_clean = Counter()
        jump_clean = reversal_clean = gap3 = gap6 = clean_total = valid_total = 0
        support = {"1s": 0, "3s": 0, "5s": 0, "30s": 0}
        esupport = {"1s": 0, "3s": 0, "5s": 0, "30s": 0}
        masks_present = set()
        for p in inv:
            name = os.path.basename(p)
            v = np.load(p)
            a = np.load(os.path.join(root, "actions", src, name))
            res, clean, ids, i = audit_run(v, a)
            clean_total += res["clean_intervals"]
            valid_total += res["valid_intervals"]
            for k_, c in enumerate(clean):
                if not c:
                    continue
                id_clean[int(ids[i[k_]])] += 1
                masks_present.add(int(a[i[k_]]))
                gap = int(i[k_ + 1] - i[k_]) * 3
                gap3 += int(gap == 3)
                gap6 += int(gap == 6)
                # events relative to previous interval
                if k_ > 0:
                    prev = int(ids[i[k_ - 1]])
                    cur = int(ids[i[k_]])
                    if (prev & 1) != (cur & 1):
                        jump_clean += 1
                    hprev, hcur = prev >> 2, cur >> 2
                    if {hprev, hcur} == {1, 2}:
                        reversal_clean += 1
            for h in ("1s", "3s", "5s", "30s"):
                support[h] += int(res[h])
            v = np.asarray(v)
            for tag, h in (("1s", 16), ("3s", 48), ("5s", 80), ("30s", 480)):
                esupport[tag] += int(validity_only_support(v, h))
        report["splits"][split] = {
            "runs_inventory": len(inv), "runs_with_horizon": support,
            "runs_with_horizon_validity_only": esupport,
            "valid_intervals": valid_total, "clean_intervals": clean_total,
            "clean_ratio": (clean_total / valid_total) if valid_total else 0.0,
            "clean_per_id": {str(k): int(v) for k, v in sorted(id_clean.items())},
            "missing_ids": [str(k) for k in range(12) if k not in id_clean],
            "jump_clean_intervals": int(jump_clean),
            "reversal_clean_intervals": int(reversal_clean),
            "gap3_intervals": int(gap3), "gap6_intervals": int(gap6),
            "raw_masks_present": len(masks_present),
        }
        tri[split] = inv
    # blocking gate
    tr = report["splits"]["train"]
    ids_ok = all(int(tr["clean_per_id"].get(str(k), 0)) >= 500 for k in range(12))
    gate = {"clean_train_intervals_ge_100k": tr["clean_intervals"] >= 100_000,
            "every_id_ge_500_clean": ids_ok,
            "jump_clean_ge_5k": tr["jump_clean_intervals"] >= 5_000,
            "reversal_clean_ge_5k": tr["reversal_clean_intervals"] >= 5_000,
            "split_files_present": all(len(tri[s]) > 0 for s in tri)}
    report["gate"] = gate
    report["launch_blocked"] = not all(gate.values())
    report["hashes"] = {
        "train_content_sha": sha256_content(root, "train", [os.path.basename(p) for p in tri["train"]]),
        "val_content_sha": sha256_content(root, "train", [os.path.basename(p) for p in tri["val"]]),
        "test_content_sha": sha256_content(root, "test", [os.path.basename(p) for p in tri["test"]]),
        "inventory": {s: len(tri[s]) for s in tri}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out + ".json", "w").write(json.dumps(report, indent=1, default=str))
    lines = ["# 96x64/16Hz dataset L0 audit", "",
             f"data_root `{root}` | mapping `{report['mapping']}`", ""]
    for split in ("train", "val", "test"):
        s = report["splits"][split]
        lines += [f"## {split}",
                  f"- runs {s['runs_inventory']} | valid intervals {s['valid_intervals']} | "
                  f"clean L0 {s['clean_intervals']} ({s['clean_ratio']:.1%})",
                  f"- horizons supported: {s['runs_with_horizon']}",
                  f"- clean per ID: {s['clean_per_id']} | missing IDs: {s['missing_ids']}",
                  f"- jump clean {s['jump_clean_intervals']} | reversal clean "
                  f"{s['reversal_clean_intervals']} | gap3/gap6 "
                  f"{s['gap3_intervals']}/{s['gap6_intervals']}", ""]
    lines += ["## Launch gate", f"- {json.dumps(gate)}",
              f"- **launch_blocked = {report['launch_blocked']}**", ""]
    open(args.out + ".md", "w").write("\n".join(lines))
    print(json.dumps({k: report["splits"]["train"][k] for k in
                      ("runs_inventory", "clean_intervals", "runs_with_horizon",
                       "jump_clean_intervals", "reversal_clean_intervals")}, indent=1))
    print("gate:", json.dumps(gate), "| launch_blocked:", report["launch_blocked"])


if __name__ == "__main__":
    main()
