"""Stage report: the four pre-registered criteria for the world-coverage run, in one command.

Runs the two offline evaluations against a checkpoint and prints PASS/FAIL against the baselines
fixed before the 24 h run started:

  A  rollout discrimination   motion-only margin (NOOP excluded) > +2.93 dB, rank1 == 1.00
  B  standing-start action use  stand_left (commanded - opposite) at 3 s > 0.0 dB on HELD-OUT runs
                                (baseline +0.90 dB measured on data/holdout_cov)
  C  render                    val within 0.2 dB of the starting checkpoint (protocol-relative)
  D  static-bias guard         NOOP self-PSNR <= 42.6 dB (baseline 41.82 on the same 40 groups)

Why these: test PSNR is not comparable across runs once the coverage runs joined the test split, and
the landmark tracker is noisy with an image-space sign convention, so neither is a decision metric.

    python supertux_bot/stage_report.py --ckpt data/ckpt/edm96_world/last.pt --run edm96_world
"""
from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_MARGIN = 2.93       # dB, 60k checkpoint, 40 groups (20-group reading was 3.02)
BASE_STAND = 0.90        # dB, stand_left cmd - opp at 3 s, HELD-OUT baseline (cov_v1 in-mix reads -0.22 and is invalid)
# The absolute val level is protocol-specific: the same checkpoint scores 34.44 on the run's 8-window
# protocol and 35.15 on 32 windows (measured, edm96_pairs/last.pt, mix_l9). So C is expressed as a
# tolerated deficit against the run's STARTING checkpoint, not a universal PSNR bar. The val windows
# are identical across mixes because coverage runs carry all-zero valid_val masks.
BASE_VAL = 34.405        # starting checkpoint (edm96_pairs/last.pt, its own run protocol)
VAL_TOL = 0.20           # dB of tolerated loss against that start
BASE_NOOP = 42.6         # dB: 60k baseline measures 41.82 on 40 groups (41.31 on 20 groups),
# so a 40-group reading carries roughly +-0.5 dB; guard = baseline(40) + 0.8


def run(cmd):
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    return r.stdout + r.stderr


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pairs", default="data/supertux_l1_96_pairs_v13")
    # MUST be a set the run never trained on. cov_v1 is in mix_l9, so using it reports memorisation
    # as capability (that mistake produced a retracted claim once already).
    ap.add_argument("--cov", default="data/holdout_cov",
                    help="HELD-OUT coverage runs; never a set that is in the training mix")
    ap.add_argument("--run", default="", help="run name under data/ckpt for the val PSNR")
    ap.add_argument("--groups", type=int, default=40)
    args = ap.parse_args(argv)

    py = str(ROOT / ".venv" / "bin" / "python")
    print("checkpoint: %s" % args.ckpt)

    out = run([py, str(ROOT / "supertux_bot" / "cf_rollout_eval.py"),
               "--pairs", args.pairs, "--ckpt", args.ckpt, "--groups", str(args.groups),
               "--steps", "8"])
    m = re.search(r"motion-only \(NOOP excluded\): diag ([\d.-]+)\s+off ([\d.-]+)\s+margin ([\d.+-]+) dB\s+rank1 ([\d.]+)", out)
    noop_self = None
    # the matrix prints "noop  <left> <right> <jump> <noop>": self-PSNR is the LAST value
    mn = re.search(r"^noop\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", out, re.M)
    if mn:
        noop_self = float(mn.group(4))
    if not m:
        print("rollout eval produced no parsable result:\n%s" % out[-800:])
        return 2
    margin, rank1 = float(m.group(3)), float(m.group(4))
    ok_a = margin > BASE_MARGIN and rank1 >= 0.99
    print("A rollout      margin %+.2f dB (base %+.2f)  rank1 %.2f  -> %s"
          % (margin, BASE_MARGIN, rank1, "PASS" if ok_a else "FAIL"))

    out2 = run([py, str(ROOT / "supertux_bot" / "cf_stand_eval.py"),
                "--data", args.cov, "--ckpt", args.ckpt, "--steps", "48", "--limit", "10"])
    left_cmd = left_opp = None
    for line in out2.splitlines():
        if line.startswith("stand_left"):
            nums = [float(x.split("=")[1]) for x in line.split() if "=" in x]
            if nums:
                if " cmd " in line:
                    left_cmd = nums[-1]
                elif " opp " in line:
                    left_opp = nums[-1]
    if left_cmd is None or left_opp is None:
        print("B stand-start  could not parse:\n%s" % out2[-800:])
        return 2
    delta = left_cmd - left_opp
    ok_b = delta > 0.0
    print("B stand-start  stand_left cmd %.2f vs opp %.2f  delta %+.2f dB (base %+.2f) -> %s"
          % (left_cmd, left_opp, delta, BASE_STAND, "PASS" if ok_b else "FAIL"))

    val = None
    if args.run:
        mp = ROOT / "data" / "ckpt" / args.run / "metrics.csv"
        if mp.is_file():
            rows = [r for r in csv.DictReader(open(mp)) if r.get("val_psnr")]
            if rows:
                val = float(rows[-1]["val_psnr"])
    if val is None:
        print("C render       no val rows yet")
        ok_c = False
    else:
        ok_c = val >= (BASE_VAL - VAL_TOL)
        print("C render       val %.3f (start %.3f, tol -%.2f) -> %s"
              % (val, BASE_VAL, VAL_TOL, "PASS" if ok_c else "FAIL"))

    ok_d = noop_self is not None and noop_self <= BASE_NOOP
    print("D static guard NOOP self-PSNR %s (must stay <= %.1f) -> %s"
          % ("?" if noop_self is None else "%.2f" % noop_self, BASE_NOOP,
             "PASS" if ok_d else "FAIL"))

    print("\nSTAGE: %d/4 criteria met" % sum([ok_a, ok_b, ok_c, ok_d]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
