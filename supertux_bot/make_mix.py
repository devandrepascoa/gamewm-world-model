"""Build a training root that mixes the frozen real dataset with the counterfactual pairs.

Produces ``<out>/data/supertux_l1_96_16/`` containing every array the loader needs
(``shards``, ``actions``, ``states``, ``valid``, ``valid_val``, ``mixed``), with the real runs
symlinked and the paired runs copied in, plus a merged ``manifest.json`` (with ``counts``) and the
``groups.json`` used by grouped sampling. The base dataset is never modified; point
``GAMEWM_ROOT`` at ``<out>`` to train on the mix.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

SUBS = ("shards", "actions", "states", "valid", "valid_val", "mixed")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--real", default="data/supertux_l1_96_16")
    ap.add_argument("--pairs", default="data/supertux_l1_96_pairs")
    ap.add_argument("--out", default="data/mix_l1")
    ap.add_argument("--force", action="store_true",
                    help="allow overwriting an existing dataset root")
    ap.add_argument("--extra", action="append", default=[],
                    help="extra native96 dataset roots to symlink in (repeatable)")
    ap.add_argument("--extra-repeat", type=int, default=1,
                    help="link each extra root this many times (weights its share of draws)")
    args = ap.parse_args(argv)

    real, pairs = Path(args.real).resolve(), Path(args.pairs).resolve()
    out = (Path(args.out) / "data" / "supertux_l1_96_16").resolve()
    out_root = Path(args.out) / "data"
    if out_root.exists():
        # deleting a dataset in place kills any trainer reading it; require an explicit --force
        if not args.force:
            raise SystemExit("%s already exists; build a new version (mix_l2) or pass --force "
                             "only when no run uses it" % out_root)
        shutil.rmtree(out_root)
    for sub in SUBS:
        for split in ("train", "test"):
            (out / sub / split).mkdir(parents=True, exist_ok=True)

    n_real = n_pair = 0
    for sub in SUBS:
        for split in ("train", "test"):
            src_dir = real / sub / split
            if not src_dir.is_dir():
                continue
            for src in sorted(src_dir.glob("*.npy")):
                dst = out / sub / split / src.name
                if not dst.exists():
                    os.symlink(src, dst)
                n_real += 1

    pair_names = sorted(p.stem for p in (pairs / "shards" / "train").glob("*.npy"))
    for sub in SUBS:
        (out / sub / "train").mkdir(parents=True, exist_ok=True)
        for name in pair_names:
            src = pairs / sub / "train" / (name + ".npy")
            if not src.is_file():
                raise SystemExit("pairs dataset is missing %s/%s.npy" % (sub, name))
            dst = out / sub / "train" / (name + ".npy")
            if dst.exists():
                raise SystemExit("collision: %s already exists in the real dataset" % dst.name)
            shutil.copy2(src, dst)
            n_pair += 1

    extra_man = []
    for ex in [Path(e).resolve() for e in args.extra]:
        if not (ex / "manifest.json").is_file():
            raise SystemExit("extra dataset missing manifest.json: %s" % ex)
        n_ex = 0
        repeats = max(1, int(getattr(args, "extra_repeat", 1)))
        for rep in range(repeats):
            for sub in SUBS:
                for split in ("train", "test"):
                    src_dir = ex / sub / split
                    if not src_dir.is_dir():
                        continue
                    (out / sub / split).mkdir(parents=True, exist_ok=True)
                    for src in sorted(src_dir.glob("*.npy")):
                        name = src.name if rep == 0 else src.stem + "_r%d.npy" % (rep + 1)
                        dst = out / sub / split / name
                        if dst.exists():
                            raise SystemExit("collision with %s" % dst.name)
                        os.symlink(src, dst)
                        n_ex += 1
        m = json.loads((ex / "manifest.json").read_text())
        if repeats > 1:
            base_levels = list(m.get("levels", []))
            m = dict(m)
            m["levels"] = base_levels + [
                dict(e, name=e["name"] + "_r%d" % (rep + 1))
                for rep in range(1, repeats) for e in base_levels]
        extra_man.append((ex, m))
        print("  extra %s -> %d links" % (ex.name, n_ex))

    real_man = json.loads((real / "manifest.json").read_text())
    pair_man = json.loads((pairs / "manifest.json").read_text())
    levels = [e for e in real_man.get("levels", [])]
    have = {e["name"] for e in levels}
    for e in pair_man.get("levels", []):
        if e["name"] not in have:
            levels.append(e)
    for _ex, m in extra_man:
        for e in m.get("levels", []):
            if e["name"] not in have:
                levels.append(e)
                have.add(e["name"])
    counts = {}
    for e in levels:
        counts[e["split"]] = counts.get(e["split"], 0) + 1
    man = dict(real_man)
    man["levels"] = levels
    man["counts"] = counts
    man["source"] = "make_mix.py: real (symlink) + counterfactual pairs + extras"
    man["stats"]["extra_roots"] = [str(ex) for ex, _m in extra_man]
    man["stats"] = dict(real_man.get("stats", {}))
    man["stats"]["paired_runs"] = len(pair_names)
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    for extra in ("groups.json", "pairs_report.json"):
        if (pairs / extra).is_file():
            shutil.copy2(pairs / extra, out / extra)

    print("mix ready: %s\n  real links %d | paired files %d | levels %d | counts %s"
          % (out, n_real, n_pair, len(levels), counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
