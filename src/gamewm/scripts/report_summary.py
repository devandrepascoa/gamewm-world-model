"""Summarize rollout evaluations using the correct drift bands.

5 s uses drift_5s/h80_h100 (chunks=25); 3 s uses drift/h40_h60 (chunks=15).
"""
import argparse
import json
from pathlib import Path

BANDS = {"3s": ("drift", "h40_h60"), "5s": ("drift_5s", "h80_h100")}


def lookup_band(agg, seconds):
    """Return drift/band numbers for '3s' or '5s'; evaluated=False if absent."""
    spec = BANDS.get(str(seconds).lower())
    if spec is None:
        raise ValueError(f"unknown band {seconds!r}; expected one of {sorted(BANDS)}")
    drift_key, band_key = spec
    bands = agg.get("bands", {})
    drift = bands.get(drift_key)
    band = bands.get(band_key)
    if not drift or not band:
        return {"evaluated": False, "band": str(seconds)}
    return {"evaluated": True, "band": str(seconds),
            "free_mse": float(drift["free_mse"]),
            "reset_mse": float(drift["reset_mse"]),
            "free_over_reset": float(drift["free_over_reset"]),
            "gain_ci": band.get("gain_ci"),
            "horizons": drift.get("horizons")}


def summarize(rollouts, out_path):
    lines = ["# Rollout summary", ""]
    for label, path in rollouts:
        data = json.loads(Path(path).read_text())
        agg = data.get("agg", data)
        lines.append(f"## {label} (`{path}`)")
        for seconds in ("5s", "3s"):
            res = lookup_band(agg, seconds)
            if not res["evaluated"]:
                lines.append(f"- {seconds}: **UNEVALUATED** (missing {BANDS[seconds][0]}"
                             f"/{BANDS[seconds][1]})")
                continue
            ci = res["gain_ci"]
            lines.append(f"- {seconds}: free MSE {res['free_mse']:.4f} | "
                         f"reset {res['reset_mse']:.4f} | ratio "
                         f"{res['free_over_reset']:.2f} | gain CI {ci}")
        lines.append("")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout-3s", default=None)
    ap.add_argument("--rollout-5s", default=None)
    ap.add_argument("--out", default="reports/summary.md")
    args = ap.parse_args()
    rollouts = []
    if args.rollout_3s:
        rollouts.append(("3 s", args.rollout_3s))
    if args.rollout_5s:
        rollouts.append(("5 s", args.rollout_5s))
    summarize(rollouts, args.out)


if __name__ == "__main__":
    main()
