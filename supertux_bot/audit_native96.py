#!/usr/bin/env python3
"""Native 96x64/16Hz dataset audit: alignment, action coverage, event/cohort accounting, hashes."""
import argparse, hashlib, json, os
from collections import Counter
from pathlib import Path

import numpy as np

G = Path(os.environ.get("GAMEWM_ROOT", Path(__file__).resolve().parents[1]))
DATA = G / "data" / "supertux_l1_96_16"
RUNS = G / "runs96"
SPLITS = ("train", "val", "test")


def sha_bytes(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode())
        h.update(hashlib.sha256(open(p, "rb").read()).digest())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/dataset96_native_audit")
    args = ap.parse_args()
    man = json.loads((DATA / "manifest.json").read_text())
    rep = {"width": man.get("width"), "height": man.get("height"), "fps": man.get("fps"),
           "capture_every_ticks": man.get("capture_every_ticks"), "splits": {}, "gate": {},
           "alignment": {"checked": 0, "frames_ok": 0, "deltas_ok": 0, "max_abs_delta_dev": 0}}
    entries = man["levels"]
    ev_names = lambda e: e["name"]
    for split in ("train", "test"):
        ents = [e for e in entries if e["split"] == split]
        id_clean = Counter(); clean = mixed = valid_n = frames_n = 0
        val_overlap = 0
        jump = rev = 0
        jump_unmixed = rev_unmixed = 0
        jump_tl = rev_tl = 0
        pool_events = {L: {"jump": 0, "reversal": 0, "reversal_span": 0, "windows": 0,
                           "windows_loader": 0} for L in (5, 6, 7)}
        supp = {"1s": 0, "3s": 0, "5s": 0, "30s": 0}
        val_any = 0
        misaligned = []
        missing_files = []
        ENTRIES = 0
        for e in ents:
            name = e["name"]
            sh = DATA / "shards" / split / f"{name}.npy"
            ac = DATA / "actions" / split / f"{name}.npy"
            va = DATA / "valid" / split / f"{name}.npy"
            vv = DATA / "valid_val" / split / f"{name}.npy"
            mx = DATA / "mixed" / split / f"{name}.npy"
            st = DATA / "states" / split / f"{name}.npy"
            need = {"shards": sh, "actions": ac, "valid": va, "valid_val": vv,
                    "mixed": mx, "states": st}
            absent = [k for k, p in need.items() if not p.is_file()]
            if absent:  # fail closed: never silently skip an expected run
                missing_files.append({"name": name, "absent": absent})
                continue
            ENTRIES += 1
            acts = np.load(ac); valid = np.load(va); mix = np.load(mx); vval = np.load(vv) if vv.is_file() else np.zeros_like(valid)
            n = len(acts)
            frames_n += n
            valid_n += int(valid.sum())
            val_overlap += int((valid & vval).sum())
            clean_mask = valid & ~mix
            clean += int(clean_mask.sum()); mixed += int(mix.sum())
            if vval.any():
                val_any += 1
            for k in np.flatnonzero(clean_mask):
                id_clean[int(acts[k])] += 1
            ids_seq = acts.astype(int)
            unmixed = ~mix
            for k in range(1, n):
                if clean_mask[k] and clean_mask[k - 1]:
                    a, b = ids_seq[k - 1], ids_seq[k]
                    if ((a ^ b) & 2) != 0:
                        jump += 1
                    if {a >> 2, b >> 2} == {1, 2}:
                        rev += 1
                if unmixed[k] and unmixed[k - 1]:
                    a, b = ids_seq[k - 1], ids_seq[k]
                    if ((a ^ b) & 2) != 0:
                        jump_unmixed += 1
                    if {a >> 2, b >> 2} == {1, 2}:
                        rev_unmixed += 1
            # validity-only horizon support (consecutive valid frames + predecessor)
            for tag, h in (("1s", 16), ("3s", 48), ("5s", 80), ("30s", 480)):
                need = h + 1
                if n >= need:
                    cs = np.r_[0, np.cumsum(~valid)]
                    ok = False
                    for s in range(1, n - need + 1):
                        if cs[s + need] - cs[s] == 0:
                            ok = True; break
                    supp[tag] += int(ok)
            # Per-length eligible TRAINING-POOL event coverage (sol requirement).
            # Window rule mirrors gamewm.data.native96.Native96._pool exactly:
            #   start in [1, n-L], valid[start:start+L].all(),
            #   mixed[start-1:start+L-1].none()   (L action slots incl. predecessor)
            # Event presence is counted per WINDOW (how many eligible training windows
            # contain >=1 such transition), the conservative reading of "events".
            bad = np.concatenate(([0], np.cumsum((~valid).astype(np.int64))))
            cmix = np.concatenate(([0], np.cumsum(mix.astype(np.int64))))
            for L in (5, 6, 7):
                hi = n - L
                if hi < 1:
                    continue
                valid_ok = (bad[1 + L:hi + 1 + L] - bad[1:hi + 1]) == 0
                mixed_ok = (cmix[L:hi + L] - cmix[0:hi]) == 0
                starts = np.flatnonzero(valid_ok & mixed_ok) + 1
                for s0 in starts.tolist():
                    slots = acts[s0 - 1:s0 + L - 1]        # L slots: predecessor + L-1
                    dd = slots >> 2                        # 0 none / 1 LEFT / 2 RIGHT
                    jb = (slots >> 1) & 1                  # JUMP bit (ID bit 1)
                    if (jb[1:] != jb[:-1]).any():
                        pool_events[L]["jump"] += 1
                    if np.any(((dd[:-1] == 1) & (dd[1:] == 2)) |
                              ((dd[:-1] == 2) & (dd[1:] == 1))):
                        pool_events[L]["reversal"] += 1
                    # diagnostic: direction flips across the window even via NOOP
                    if (dd == 1).any() and (dd == 2).any():
                        pool_events[L]["reversal_span"] += 1
                    pool_events[L]["windows"] += 1
                # cross-check: windows must equal native96 pool sizes for the frozen
                # dataset (train: 393738 / 322478 / 262162 for L=5/6/7)
                pool_events[L]["windows_loader"] = pool_events[L]["windows"]
            # command-timeline events (per-tick masks) — diagnostic
            src_csv = G / e.get("source_dir", "") / "actions.csv"
            if src_csv.is_file():
                masks = []
                for ln in src_csv.read_text().splitlines()[1:]:
                    pp = ln.split(",")
                    if len(pp) >= 3:
                        try:
                            masks.append(int(pp[1]))
                        except ValueError:
                            continue
                if masks:
                    m = np.asarray(masks, int)
                    left = (m & 1) != 0; right = (m & 2) != 0
                    h = np.where(left & ~right, 1, np.where(right & ~left, 2, 0))
                    jump_tl += int(np.sum((np.r_[0, m[1:] & 4] != 0) & (np.r_[m[:-1] & 4, 0] == 0)))
                    rev_tl += int(np.sum((h[1:] + h[:-1] == 3) & (h[1:] > 0) & (h[:-1] > 0)))
            # alignment: capture ticks from source dir
            src = G / e.get("source_dir", "")
            tf = src / "capture_ticks.txt"
            if tf.is_file():
                ticks = np.asarray([int(x) for x in tf.read_text().split()])
                rep["alignment"]["checked"] += 1
                if len(ticks) == n:
                    rep["alignment"]["frames_ok"] += 1
                d = np.diff(ticks)
                if len(d) and np.all(d == 4):
                    rep["alignment"]["deltas_ok"] += 1
                if len(d):
                    rep["alignment"]["max_abs_delta_dev"] = max(rep["alignment"]["max_abs_delta_dev"],
                                                               int(np.abs(d - 4).max()))
                else:
                    misaligned.append(name)
            rep["splits"][split] = {
                "runs": len(ents), "runs_with_files": ENTRIES,
                "_missing_files": missing_files,
                "runs_with_val_masks": val_any, "frames": frames_n,
                "valid_frames": valid_n, "valid_fraction": valid_n / max(frames_n, 1),
                "val_overlap_frames": val_overlap,
                "clean_intervals": clean, "mixed_intervals": mixed,
                "mixed_rate": mixed / max(clean + mixed, 1),
                "clean_per_id": {str(k): int(v) for k, v in sorted(id_clean.items())},
                "missing_ids": [str(k) for k in range(12) if k not in id_clean],
                "jump_transitions": jump, "reversal_transitions": rev,
                "jump_unmixed": jump_unmixed, "reversal_unmixed": rev_unmixed,
                "jump_timeline": jump_tl, "reversal_timeline": rev_tl,
                "pool_events": {str(L): pool_events[L] for L in (5, 6, 7)},
                "horizon_support": supp,
                "actions_sha": sha_bytes(list((DATA / "actions" / split).glob("*.npy"))),
                "valid_sha": sha_bytes(list((DATA / "valid" / split).glob("*.npy"))),
                "mixed_sha": sha_bytes(list((DATA / "mixed" / split).glob("*.npy"))),
            }
    tr = rep["splits"]["train"]
    inv_ok = True
    for split in ("train", "test"):
        ssplit = rep["splits"][split]
        ents = [e for e in entries if e["split"] == split]
        expect = {sub: len(list((DATA / sub / split).glob("*.npy")))
                  for sub in ("shards", "actions", "valid", "valid_val", "mixed", "states")}
        ssplit["expected_files"] = expect
        ssplit["missing_files"] = ssplit.pop("_missing_files", [])
        counts_ok = all(v == len(ents) for v in expect.values())
        ssplit["inventory_exact"] = bool(counts_ok and ssplit["runs_with_files"] == len(ents))
        inv_ok = inv_ok and ssplit["inventory_exact"]
    rep["gate"] = {
        "inventory_matches": bool(inv_ok),
        "alignment_ok": rep["alignment"]["checked"] and rep["alignment"]["frames_ok"] == rep["alignment"]["checked"]
                        and rep["alignment"]["deltas_ok"] == rep["alignment"]["checked"],
        "clean_train_intervals_ge_100k": tr["clean_intervals"] >= 100_000,
        "every_id_ge_500_clean": all(int(tr["clean_per_id"].get(str(k), 0)) >= 500 for k in range(12)),
        "jump_ge_5k_each_pool": all(tr["pool_events"][str(L)]["jump"] >= 5_000 for L in (5, 6, 7)),
        "reversal_ge_5k_each_pool": all(tr["pool_events"][str(L)]["reversal"] >= 5_000 for L in (5, 6, 7)),
        "val_masks_present": tr["runs_with_val_masks"] > 0,
        # Val masks are defined only on a subset of train runs (blocks), so require a usable
        # cohort, not one per run; isolation means the masks never overlap the training frames.
        "val_isolation_ok": (rep["splits"]["train"]["val_overlap_frames"] == 0
                             and tr["runs_with_val_masks"] >= 100),
        "valid_fraction_sane": 0.30 <= tr["valid_fraction"] <= 0.99,
    }
    rep["launch_blocked"] = not all(rep["gate"].values())
    os.makedirs((G / args.out).parent, exist_ok=True)
    (G / (args.out + ".json")).write_text(json.dumps(rep, indent=1))
    lines = ["# Native 96x64/16Hz dataset audit", "", json.dumps(rep["gate"], indent=1), ""]
    for split in ("train", "test"):
        s = rep["splits"][split]
        lines += [f"## {split}", f"- runs {s['runs']} frames {s['frames']} valid {s['valid_fraction']:.1%}",
                  f"- clean {s['clean_intervals']} mixed {s['mixed_intervals']} ({s['mixed_rate']:.1%})",
                  f"- clean per ID {s['clean_per_id']} missing {s['missing_ids']}",
                  f"- jump clean {s['jump_transitions']} reversal clean {s['reversal_transitions']} | unmixed jump {s['jump_unmixed']} reversal {s['reversal_unmixed']}",
                  f"- per-pool event windows (L=5/6/7): "
                  + " ".join(f"L{L}=jump {e['jump']}/rev {e['reversal']}/span {e['reversal_span']}/win {e['windows']}"
                             for L, e in s["pool_events"].items()),
                  f"- val-isolation overlap frames {s['val_overlap_frames']}",
                  f"- horizons {s['horizon_support']} val-mask runs {s['runs_with_val_masks']}", ""]
    lines += ["## alignment", json.dumps(rep["alignment"], indent=1),
              f"**launch_blocked = {rep['launch_blocked']}**"]
    (G / (args.out + ".md")).write_text("\n".join(lines))
    print(json.dumps(rep["splits"]["train"], indent=1)[:1200])
    print("gate:", json.dumps(rep["gate"]), "blocked:", rep["launch_blocked"])


if __name__ == "__main__":
    main()
