"""Summarize action_gate_v2 JSON outputs (status, CIs, overlap, reason)."""
import json
import sys
from pathlib import Path


def format_entry(arm, data):
    lines = [f"{arm}: {data.get('gate_status', 'UNEVALUATED')}"]
    overlap = len(data.get("overlap_groups", []))
    lines[0] += f" (overlap groups excluded {overlap}, cohort rows {data.get('cohort_rows')})"
    if data.get("gate_status") == "EVALUATED":
        probes = data.get("decision", {}).get("probes", {})
        for name in ("left_right", "jump_noop"):
            p = probes.get(name, {})
            lo, hi = (p.get("ci") or [float("nan"), float("nan")])[:2]
            lines.append(f"  {name}: {p.get('accuracy', 0):.1%} "
                         f"(95% CI {lo:.2f}-{hi:.2f}, groups {p.get('n_groups', 0)})")
        lines.append(f"  pass: {data['decision'].get('pass')}")
    else:
        lines.append(f"  reason: {data.get('reason') or data.get('decision', {}).get('reason', '')}")
    return "\n".join(lines)


def summarize(entries):
    return "\n".join(format_entry(arm, data) for arm, data in entries)


def main():
    out = []
    for path in sys.argv[1:]:
        p = Path(path)
        try:
            data = json.loads(p.read_text())
        except Exception as exc:
            out.append(f"{p.stem}: UNEVALUATED (unreadable: {exc})")
            continue
        outline = f"{p.stem}: "
        body = format_entry("", data)
        out.append(outline + body.split(": ", 1)[1] if body.startswith(": ") else outline + body)
    print("\n".join(out))


if __name__ == "__main__":
    main()
