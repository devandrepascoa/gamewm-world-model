#!/usr/bin/env python3
"""Regenerate the original SuperTux L1 dataset runs at native 96x64 / 16 Hz.

For each run in data/supertux_l1_48/manifest.json we locate its original run dir, infer the
original session invocation from group + dir name + telemetry, and re-run it with the engine
capture hook at every 4th tick (SUPERTUX_CAPTURE_EVERY=4), width/height 96x64.

Same runs/names/spawns/groups; same bot policies. Output: runs96/<group>/<same suffix>/
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

G = Path(os.environ.get("GAMEWM_ROOT", Path(__file__).resolve().parents[1]))
DATA48 = G / "data" / "supertux_l1_48"
PATTERNS = {"walkrun", "zigzag", "stopgo", "duck", "jumpmix", "dirjump", "walkjump",
            "duckmove", "jumpleft", "walkleft", "walkonly", "airupdown", "growwalk",
            "walk", "jump", "dash", "back", "jumpleft"}
GOALS = {"sweep": "mixed", "blocks": "blocks", "goals": "mixed", "enemies": "enemies"}
BONUS_GROUP = {("power", "fire"): "fire", ("power", "grow"): "grow",
               ("trans", "firetrans"): "grow", ("trans", "growtrans"): "grow",
               ("power", "dmg"): "fire"}


def resolve_dir(name):
    for top in sorted(p for p in G.glob("runs_*") if p.is_dir()):
        pre = top.name + "_"
        if name.startswith(pre):
            d = top / name[len(pre):]
            if (d / "actions.csv").is_file():
                return top, d
    return None, None


def first_xy(d):
    try:
        with open(d / "actions.csv") as f:
            r = next(csv.DictReader(f))
        return float(r["x"]), float(r["y"])
    except Exception:
        return 96.0, 577.0


def infer_args(top, d, entry):
    group = top.name[3:]          # runs_l1_patterns -> l1_patterns
    sub = d.name
    x0, y0 = first_xy(d)
    args = ["--duration", "6"]
    # ticks -> duration (original scripts used real seconds at turbo 720)
    try:
        with open(d / "actions.csv") as f:
            n = sum(1 for _ in f) - 1
        args = ["--duration", f"{max(4.0, min(8.0, n / 720.0 + 0.5)):.1f}"]
    except Exception:
        pass
    bonus = None
    # probes: <key>_<hold>_<i>
    if "probes" in group:
        parts = sub.split("_")
        if len(parts) >= 3:
            args += ["--probe", parts[0], "--probe-hold", parts[1], "--duration", "6"]
            return args, bonus
    # enemies: <cls>_<ex>_<s>
    if "enemies" in group:
        parts = sub.rsplit("_", 2)
        if len(parts) == 3:
            ex = int(parts[1]); sy = int(round(y0))
            sx = max(80, ex - 130)
            return ["--duration", "4", "--goal", "enemies", "--spawn-pos", f"{sx},{sy}"], bonus
    # pattern-style names: <pattern>_<X>_<S>
    tok = sub.split("_")[0]
    if tok in PATTERNS:
        period = "20" if tok == "duckmove" else "24"
        m = re.search(r"_(\d+)_\d+$", sub)
        X = int(m.group(1)) if m else int(round(x0))
        Y = int(round(y0))
        return (["--pattern", tok, "--pattern-period", period,
                 "--spawn-pos", f"{X},{Y}"] + args), bonus
    if "power" in group or "trans" in group:
        m = re.search(r"_(\d+)_\d+$", sub)
        X = int(m.group(1)) if m else int(round(x0))
        Y = int(round(y0))
        for (g_, pre), b in BONUS_GROUP.items():
            if g_ in group and sub.startswith(pre):
                bonus = b
        goal = "fire" if "trans" in group else "mixed"
        if sub.startswith("dmg"):
            return (["--duration", "5", "--passive", "--spawn-pos", f"{X},{Y}"], "fire")
        return (["--goal", goal, "--spawn-pos", f"{X},{Y}"] + args), bonus
    if "sweep" in group:
        if "spawn-pos" not in args:
            return ([ "--goal", "mixed", "--spawn-pos",
                      f"{int(round(x0))},{int(round(y0))}"] + args), bonus
    if "fixed" in group or "topup" in group or "highlights" in group or "bigwalk" in group or "back2" in group or "dmg2" in group:
        m = re.search(r"_(\d+)_\d+$", sub)
        X = int(m.group(1)) if m else int(round(x0))
        Y = int(round(y0))
        return (["--spawn-pos", f"{X},{Y}", "--duration", "6"], bonus)
    # run/goals groups: capture_l1 style
    idx = int(re.search(r"run_(\d+)", sub).group(1)) if "run_" in sub else 0
    if "goals" in group:
        return ["--duration", "6", "--explore", "0.15", "--seed", str(5000 + idx),
                "--goal", "mixed"], bonus
    if idx < 40:
        return ["--duration", "6", "--explore", "0.0", "--seed", str(1000 + idx)], bonus
    if idx < 90:
        return ["--duration", "6", "--explore", "0.15", "--seed", str(2000 + idx - 40)], bonus
    return ["--duration", "6", "--explore", "0.4", "--seed", str(3000 + idx - 90)], bonus


def run_one(name, split, top, d, outdir, turbo, timeout):
    args, bonus = infer_args(top, d, {})
    out = outdir / top.name / d.name
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({"GAMEWM_ROOT": str(G), "SUPERTUX_WIDTH": "96", "SUPERTUX_HEIGHT": "64",
                "SUPERTUX_FPS": "180", "SUPERTUX_CAPTURE_EVERY": "4",
                "SUPERTUX_CAPTURE_RAW_MODE": "1"})
    if bonus:
        env["SUPERTUX_START_BONUS"] = bonus
    cmd = [sys.executable, "/tmp/gw-edm96/supertux_bot/session.py",
           "--level", "data/levels/world1/welcome_antarctica.stl", "--offscreen",
           "--turbo-hz", str(turbo), "--capture", str(out / "video.mp4"),
           "--logdir", str(out)] + args
    try:
        r = subprocess.run(cmd, env=env, timeout=timeout,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ok = r.returncode == 0 and ((out / "video.mp4").is_file() or (out / "frames.raw").is_file())
    except subprocess.TimeoutExpired:
        ok = False
    return {"name": name, "split": split, "out": str(out),
            "args": args, "bonus": bonus, "ok": ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs96")
    ap.add_argument("--turbo", type=int, default=720)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="", help="comma groups substring filter")
    ap.add_argument("--names-file", default="", help="file with one run name per line")
    args = ap.parse_args()
    entries = json.loads((DATA48 / "manifest.json").read_text())["levels"]
    if args.only:
        entries = [e for e in entries if any(o in e["name"] for o in args.only.split(","))]
    if args.names_file:
        names = set(open(args.names_file).read().split())
        entries = [e for e in entries if e["name"] in names]
    if args.limit:
        entries = entries[:args.limit]
    outdir = G / args.out
    jobs = []
    for e in entries:
        top, d = resolve_dir(e["name"])
        if d is None:
            print("missing", e["name"], flush=True); continue
        jobs.append((e["name"], e["split"], top, d))
    print(f"{len(jobs)} runs -> {outdir}", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, *j, outdir, args.turbo, args.timeout) for j in jobs]
        for i, f in enumerate(futs):
            results.append(f.result())
            if (i + 1) % 25 == 0:
                print(f"{i+1}/{len(futs)} ok={sum(r['ok'] for r in results)}", flush=True)
    ok = [r for r in results if r["ok"]]
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "regen_manifest.json").write_text(json.dumps(
        {"settings": vars(args), "runs": results, "ok": len(ok), "failed": len(results) - len(ok)},
        indent=1))
    print("done ok", len(ok), "failed", len(results) - len(ok))


if __name__ == "__main__":
    main()
