"""Live training dashboard (stdlib only).

    python -m gamewm.scripts.dashboard --port 7860

Serves a self-refreshing page with loss / val-PSNR / step-time charts, GPU
stats, ETA, and the latest GT-vs-prediction sample grids written by training.
"""

import argparse
import csv
import json
import math
import os
import re
import subprocess
import threading
import time
from collections import deque
from datetime import datetime, timezone
from urllib.parse import unquote, urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# GAMEWM_ROOT wins so the dashboard can run from a code worktree (PYTHONPATH) without a copy;
# falls back to the repo this file lives in.
ROOT = Path(os.environ.get("GAMEWM_ROOT") or Path(__file__).resolve().parents[3])
CKPT = ROOT / "data" / "ckpt"
REPORTS = ROOT / "reports"
MAX_POINTS = 1500
GPU_HIST = deque(maxlen=720)  # ~1h at one sample / 5s
RAM_HIST = deque(maxlen=720)
GPU_LOCK = threading.Lock()
EVAL_GLOB = "edm96_eval_*"
_EVAL_CACHE = {}
_EVAL_LOCK = threading.Lock()


def read_csv(path):
    """Read a metrics CSV, skipping malformed/torn lines.

    No crash-perfect parsing: rows whose step does not parse as a finite number
    are skipped (e.g. a torn fragment or 1e999); last row per step wins.
    """
    if not path.exists():
        return []
    try:
        rows = list(csv.DictReader(path.open()))
    except Exception:
        return []
    by_step = {}
    for r in rows:
        try:
            v = float(r.get("step", ""))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(v):
            continue
        by_step[v] = r
    return list(by_step.values())


def _f(x):
    try:
        v = float(x)
    except Exception:
        return None
    return v if math.isfinite(v) else None


def downsample(series, n=MAX_POINTS):
    if len(series) <= n:
        return series
    step = max(1, len(series) // n)
    return series[::step]



def _runtime_stats():
    """Newest data/ckpt/*/runtime.json written by the trainer (memory/step stats)."""
    import os
    best = None
    try:
        for f in CKPT.glob("*/runtime.json"):
            m = f.stat().st_mtime
            if best is None or m > best[0]:
                best = (m, f)
    except Exception:
        return None
    if best is None:
        return None
    age = time.time() - best[0]
    try:
        d = json.loads(best[1].read_text())
    except Exception:
        return None
    d["age"] = round(age, 1)
    d["run"] = best[1].parent.name
    return d if age < 60 else None


def sys_mem_info():
    """System RAM usage (MB) from /proc/meminfo (Linux).

    Returns {'used_mb', 'total_mb', 'pressure'} with pressure always None on Linux.
    """
    import os
    import sys
    out = {"used_mb": None, "total_mb": None, "pressure": None}
    try:
        info = {}
        for line in open("/proc/meminfo"):
            key, val = line.split(":", 1)
            info[key.strip()] = int(val.strip().split()[0])
        total = info.get("MemTotal", 0) / 1000
        avail = info.get("MemAvailable", 0) / 1000
        out["total_mb"] = round(total)
        out["used_mb"] = round(max(0.0, total - avail))
    except Exception:
        return out
    return out


def gpu_info():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"], timeout=2).decode().strip()
        util, used, total, temp = [x.strip() for x in out.split(",")]
        return {"util": int(util), "mem_used": int(used), "mem_total": int(total),
                "temp": int(temp), "gpu_mw": None, "thermal": None,
                "source": "nvidia-smi", "status": "live", "age": 0.0}
    except Exception:
        return {"util": None, "mem_used": None, "mem_total": None, "temp": None,
                "gpu_mw": None, "thermal": None, "source": "nvidia-smi",
                "status": "missing", "age": None}


def discover():
    runs = []
    if not CKPT.exists():
        return runs
    for d in sorted(CKPT.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        logs = read_csv(d / "log.csv")
        # metrics.csv may have been rotated when the column set changed; merge every generation
        vals = []
        for mp in sorted(d.glob("metrics*.csv")):
            vals.extend(read_csv(mp))
        if not logs and not vals:
            continue
        cfg = {}
        try:
            import yaml
            cfg = yaml.safe_load((d / "config.yaml").read_text())
        except Exception:
            pass
        total = int(cfg.get("train", {}).get("steps", 0)) if cfg else 0
        loss_map = {}
        speed_map = {}
        for r in logs:
            s = _f(r.get("step")); l = _f(r.get("loss")); sp = _f(r.get("s_per_step"))
            if s is not None:
                if l is not None:
                    loss_map[int(s)] = l
                if sp is not None:
                    speed_map[int(s)] = sp
        # sort by step and dedupe: resume appends rows after older ones
        loss_series = [[k, loss_map[k]] for k in sorted(loss_map)]
        speed_series = [[k, speed_map[k]] for k in sorted(speed_map)]
        val_map = {}
        test_map = {}
        for r in vals:
            s = _f(r.get("step")); vl = _f(r.get("val_loss")); vp = _f(r.get("val_psnr"))
            # the dB chart only needs the PSNR column. Requiring val_loss as well silently blanked
            # the chart for every run whose metrics.csv has val_psnr but no val_loss (vae96, latent96).
            if s is not None and vp is not None:
                val_map[int(s)] = [int(s), vl if vl is not None else 0.0, vp]
            tl = _f(r.get("test_loss")); tp = _f(r.get("test_psnr"))
            if s is not None and tp is not None:
                test_map[int(s)] = [int(s), tl if tl is not None else 0.0, tp]
        val_series = [val_map[k] for k in sorted(val_map)]
        test_series = [test_map[k] for k in sorted(test_map)]
        last = logs[-1] if logs else {}
        samples = []
        videos = []
        longs = []
        latest = dict(_empty_media(), step=None)
        short = None
        media_all = {"step": None, "roll3s": [], "shorts": [], "grids": [], "gt": [], "train_gt": []}
        media_sig = ""
        sd = d / "samples"
        if sd.exists():
            samples = _recent_pick(sorted([f.name for f in sd.glob("*.png")
                                            if not f.name.startswith("long_")]), 8)
            def _long_key(n):
                m = re.search(r"long_(\d+)", n)
                step = int(m.group(1)) if m else 0
                return (step, 0 if "_gt" in n else 1)  # GT left, model right
            longs = _recent_pick(sorted([f.name for f in sd.glob("long_*.mp4")], key=_long_key), 6)
            videos = _recent_pick(sorted([f.name for f in sd.glob("*.mp4")
                                           if not f.name.startswith(
                                               ("long_", "gt_", "train_gt_", "short_"))]), 6)
            idx = _media_index(sd)
            if idx:
                ls = max(idx)
                latest = dict(idx[ls], step=ls)
                short = latest.get("short")
                media_all = _media_bundle(sd, ls)
            # every rendered name + mtime: the 3 s poll only rebuilds media when this changes
            rendered = (samples + longs + videos + [v for v in latest.values() if isinstance(v, str)]
                        + media_all["roll3s"] + media_all["shorts"])
            media_sig = "|".join(f"{n}:{int((sd / n).stat().st_mtime)}"
                                 for n in dict.fromkeys(rendered))
        step = int(float(last.get("step", 0) or 0))
        eta = None
        if total and step and speed_series:
            sp = speed_series[-1][1] or 0
            if sp > 0:
                eta = (total - step) * sp / 60.0
        roll_map = {}
        deploy_roll_map = {}
        heun_roll_map = {}
        for r in vals:
            st = _f(r.get("step"))
            h4 = _f(r.get("roll5_h4")); h8 = _f(r.get("roll5_h8")); h20 = _f(r.get("roll5_h20"))
            if st is None:
                continue
            if h4 is not None and h20 is not None:
                roll_map[int(st)] = [int(st), h4, h8 if h8 is not None else h4, h20]
            if cfg and cfg.get("model") == "vae96_world":
                deploy = _f(r.get("rollout_deploy_psnr"))
                heun = _f(r.get("rollout_heun_psnr"))
                if heun is None:
                    heun = _f(r.get("rollout_psnr"))
                if deploy is not None:
                    deploy_roll_map[int(st)] = [int(st), deploy]
                if heun is not None:
                    heun_roll_map[int(st)] = [int(st), heun]
        roll_series = [roll_map[k] for k in sorted(roll_map)]
        act_map = {}
        for r in vals:
            st = _f(r.get("step"))
            dl = _f(r.get("act_dx_left")); dr = _f(r.get("act_dx_right"))
            if st is None or dl is None or dr is None:
                continue
            act_map[int(st)] = [int(st), dl, dr,
                                _f(r.get("act_noop_dx")) or 0.0,
                                _f(r.get("act_effect")) or 0.0,
                                _f(r.get("act_respect")) or 0.0,
                                _f(r.get("act_jump1_up")) or 0.0,
                                _f(r.get("act_jump_effect")) or 0.0,
                                _f(r.get("act_jump_respect")) or 0.0,
                                _f(r.get("act_jump_ok")) or 0.0]
        act_series = [act_map[k] for k in sorted(act_map)]
        runs.append({
            "name": d.name,
            "step": step,
            "total": total,
            "loss": _f(last.get("loss")) or 0.0,
            "loss_ema": _f(last.get("loss_ema")) or 0.0,
            "lr": _f(last.get("lr")) or 0.0,
            "s_per_step": _f(last.get("s_per_step")) or 0.0,
            "eta_min": eta,
            "loss_series": downsample(loss_series),
            "speed_series": downsample(speed_series),
            "val_series": val_series,
            "test_series": test_series,
            "samples": samples,
            "videos": videos,
            "longs": longs,
            "latest": latest,
            "short": short,
            "media_all": media_all,
            "media_sig": media_sig,
            "roll_series": roll_series,
            "deploy_roll_series": [deploy_roll_map[k] for k in sorted(deploy_roll_map)],
            "heun_roll_series": [heun_roll_map[k] for k in sorted(heun_roll_map)],
            "act_series": act_series,
            "cfg": {
                "context": cfg.get("data", {}).get("context"),
                "target": cfg.get("data", {}).get("target"),
                "batch": cfg.get("train", {}).get("batch_size"),
                "steps": total,
            },
        })
    return runs


def _iso_mtime(mtime):
    """UTC ISO-8601 (seconds) so the API is stable and sorts lexicographically."""
    return (datetime.fromtimestamp(mtime, timezone.utc)
            .isoformat(timespec="seconds").replace("+00:00", "Z"))


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


def _eval_videos(d, windows):
    """All mp4s in an eval dir, joined to their results.json window (if any)."""
    try:
        files = {f.name for f in d.iterdir()
                 if f.is_file() and not f.is_symlink() and f.suffix.lower() == ".mp4"}
    except OSError:
        files = set()
    by_name = {w.get("name"): w for w in windows if isinstance(w, dict) and w.get("name")}
    ordered = []
    for w in windows:
        if not isinstance(w, dict):
            continue
        fn = "compare_%s.mp4" % w.get("name")
        if fn in files:
            ordered.append((fn, w))
            files.discard(fn)
    for fn in sorted(files):  # videos without a matching results window still get shown
        w = next((ww for wn, ww in by_name.items() if wn in fn), None)
        ordered.append((fn, w))
    out = []
    for fn, w in ordered:
        item = {"file": fn}
        if w:
            item["window_name"] = w.get("name")
            item["start"] = w.get("start")
            for key in ("cum_1s_psnr", "cum_3s_psnr", "cum_5s_psnr",
                        "band_0_16_psnr", "band_16_48_psnr", "band_48_80_psnr"):
                if w.get(key) is not None:
                    item[key] = w[key]
        else:
            item["window_name"] = fn[:-4]
            item["start"] = None
        out.append(item)
    return out


def _eval_entry(d, mtime):
    data = json.loads((d / "results.json").read_text())
    windows = [w for w in (data.get("windows") or []) if isinstance(w, dict)]
    # mean cumulative PSNR per horizon (1 s / 3 s / 5 s from the windows[] fields)
    mean_cum = {}
    horizons = []
    for w in windows:
        for key, val in w.items():
            m = re.match(r"^cum_(\d+)s_psnr$", key)
            if m and _f(val) is not None:
                horizons.append(int(m.group(1)))
                mean_cum.setdefault("%ss" % m.group(1), []).append(_f(val))
    mean_cum = {k: _mean(v) for k, v in sorted(mean_cum.items(),
                                                key=lambda kv: int(kv[0][:-1]))}
    summary = {
        "mean_cum_psnr": mean_cum,
        "n_windows": len(windows),
        "horizons": data.get("horizons") or sorted(set(horizons)),
    }
    if isinstance(data.get("stability_summary"), dict):
        summary["stability"] = data["stability_summary"]
    step = data.get("step")
    step = int(step) if _f(step) is not None else None
    return {
        "id": d.name,
        "mtime": _iso_mtime(mtime),
        "step": step,
        "n_windows": len(windows),
        "summary": summary,
        "videos": _eval_videos(d, windows),
    }


def _eval_dirs():
    if not REPORTS.is_dir():
        return []
    try:
        return [d for d in REPORTS.glob(EVAL_GLOB)
                if d.is_dir() and (d / "results.json").is_file()]
    except OSError:
        return []


def evals_api():
    """Scan reports/edm96_eval_*/results.json, newest first, caching per dir mtime.

    The page polls this every 3 s; a cached entry is reused until results.json or
    the directory changes (new/removed videos), so the cost is a handful of stats.
    """
    out = []
    for d in _eval_dirs():
        rp = d / "results.json"
        try:
            mtime = max(d.stat().st_mtime, rp.stat().st_mtime)
        except OSError:
            continue
        key = str(d)
        with _EVAL_LOCK:
            cached = _EVAL_CACHE.get(key)
        if cached and cached[0] == mtime:
            entry = cached[1]
        else:
            try:
                entry = _eval_entry(d, mtime)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue
            with _EVAL_LOCK:
                _EVAL_CACHE[key] = (mtime, entry)
        out.append((mtime, entry))
    out.sort(key=lambda me: me[0], reverse=True)
    return [entry for _, entry in out]


PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>World model training</title>
<style>
html,body{max-width:100%;overflow-x:hidden}
body{background:#0d1117;color:#c9d1d9;font-family:ui-monospace,Menlo,monospace;margin:0;padding:16px}
h1{font-size:18px;margin:0 0 12px}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:14px}
.card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:10px}
.k{color:#8b949e;font-size:11px;text-transform:uppercase}
.v{font-size:22px;color:#58a6ff;margin-top:2px}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.grid,.charts{min-width:0}
.charts>canvas{min-width:0;max-width:100%}
canvas{background:#161b22;border:1px solid #30363d;border-radius:8px;width:100%;height:220px}
.plot{width:100%;height:250px;background:#161b22;border:1px solid #30363d;border-radius:8px}
.plot.wide{height:290px}
.mhead{font-size:12px;color:#8b949e;margin:10px 0 0 0;font-weight:600}#samples{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px;max-width:100%}
#samples a{display:inline-block;cursor:zoom-in}
#samples img{height:84px;max-width:100%;border:1px solid #30363d;border-radius:6px;image-rendering:pixelated}
#samples a:hover img{border-color:#58a6ff}
#longs{display:flex;flex-wrap:wrap;gap:10px;margin-top:10px;max-width:100%;align-items:flex-start}
.longfig{margin:0;display:flex;flex-direction:column;gap:2px}
.longfig figcaption{font-size:10px;color:#8b949e}
#longs video{height:220px;width:auto;max-width:100%;flex:0 0 auto;border:1px solid #30363d;border-radius:6px;image-rendering:pixelated;background:#000}
#videos{display:flex;flex-wrap:wrap;gap:10px;margin-top:10px;max-width:100%;align-items:flex-start}
#videos video{height:260px;width:auto;max-width:100%;flex:0 0 auto;border:1px solid #30363d;border-radius:6px;image-rendering:pixelated;background:#000}
#roll10,#short10{display:flex;flex-wrap:wrap;gap:10px;margin-top:10px}
#roll10 video,#short10 video{height:140px;width:auto;border:1px solid #30363d;border-radius:6px;image-rendering:pixelated;background:#000}
#latest{display:flex;flex-wrap:wrap;gap:10px;margin-top:10px}
#latest video{height:132px;width:auto;border:1px solid #30363d;border-radius:6px;image-rendering:pixelated;background:#000}
#latest .pending{height:132px;min-width:176px;border:1px dashed #30363d;border-radius:6px;display:flex;align-items:center;justify-content:center;text-align:center;color:#8b949e;font-size:10px;padding:0 6px}
#short{display:flex;flex-wrap:wrap;gap:10px;margin-top:10px}
#short video{width:100%;max-width:430px;height:auto;border:1px solid #30363d;border-radius:6px;image-rendering:pixelated;background:#000}
details.hist{margin-top:12px}
details.hist summary{cursor:pointer;color:#8b949e;font-size:12px;font-weight:600;margin:10px 0 0}
small{color:#8b949e}
select{background:#161b22;color:#c9d1d9;border:1px solid #30363d;border-radius:6px;padding:4px}
#evals{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:10px;margin:0 0 14px}
#evals h2{font-size:13px;margin:0 0 8px;color:#c9d1d9}
#evaltabs{display:flex;flex-wrap:wrap;gap:6px;margin:4px 0 10px}
.evaltab{background:#21262d;color:#c9d1d9;border:1px solid #30363d;border-radius:6px;padding:5px 9px;font:inherit;font-size:11px;cursor:pointer;text-align:left}
.evaltab.on{border-color:#58a6ff;color:#58a6ff;background:#1f2a37}
.evaltab small{color:#8b949e;display:block;font-size:9px;margin-top:2px}
#evalsum{color:#8b949e;font-size:11px;line-height:1.5;margin:0 0 8px}
#evalgrid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
@media(min-width:900px){#evalgrid{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media(min-width:1300px){#evalgrid{grid-template-columns:repeat(4,minmax(0,1fr))}}
.evalfig{margin:0;display:flex;flex-direction:column;gap:2px;min-width:0}
.evalfig video{width:100%;height:auto;border:1px solid #30363d;border-radius:6px;image-rendering:pixelated;background:#000}
.evalfig figcaption{font-size:10px;color:#8b949e;overflow-wrap:anywhere}
</style></head><body>
<h1>World model — live training</h1>
<div style="margin-bottom:10px">run <select id="runsel"></select> <small id="cfg"></small> <small id="status" style="margin-left:12px"></small></div>
<div class="grid">
<div class="card"><div class="k">step</div><div class="v" id="step">–</div></div>
<div class="card"><div class="k">loss / ema</div><div class="v" id="loss">–</div></div>
<div class="card"><div class="k">VAL PSNR (pooled)</div><div class="v" id="psnr">–</div></div>
<div class="card"><div class="k">s/step · eta</div><div class="v" id="speed">–</div></div>
<div class="card"><div class="k" id="utilk">GPU utilization</div><div class="v" id="util">–</div></div>
<div class="card"><div class="k">gpu mem</div><div class="v" id="mem">–</div></div>
<div class="card"><div class="k" id="tempk">gpu temp</div><div class="v" id="temp">–</div></div>
<div class="card"><div class="k">ram used</div><div class="v" id="ram">–</div></div>
<div class="card"><div class="k">gpu probe</div><div class="v" id="probe">–</div></div>
<div class="card"><div class="k">lr</div><div class="v" id="lr">–</div></div>
</div>
<div class="charts">
<div class="plot" id="psnrChart"></div>
<div class="plot" id="lossChart"></div>
<div class="plot" id="logChart"></div>
<div class="plot wide" id="actChart"></div>
<div class="plot wide" id="actRespectChart"></div>
<div class="plot" id="rollChart"></div>
<div class="plot" id="speedChart"></div>
<div class="plot" id="gpuChart"></div>
<div class="plot" id="gpuMemChart"></div>
<div class="plot" id="gpuPwrChart"></div>
<div class="plot" id="ramChart"></div>
</div>
<h3 class="mhead">All 3 s rollouts — step <span id="allstep">–</span> (10 per step)</h3><div id="roll10"></div>
<h3 class="mhead">Single-rollout loops — 0.75 s (10 per step)</h3><div id="short10"></div>
<h3 class="mhead">Rollouts — 3 s · step <span id="latestep">–</span></h3><div id="latest"></div>
<h3 class="mhead">Single rollout — GT (left) v model (right) · 0.75 s</h3><div id="short"></div>
<details class="hist"><summary>history — older steps (3 s clips + contact sheets)</summary>
<div id="longs"></div><div id="videos"></div><div id="samples"></div></details>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<script>
let RUNS=[], SEL=0, EVALS=[], EVALSEL=null;
function draw(canvas, series, color, label, ymin=null, ymax=null){
  const c=canvas.getContext('2d'); const W=canvas.width,H=canvas.height;
  c.clearRect(0,0,W,H);
  c.fillStyle='#161b22'; c.fillRect(0,0,W,H);
  if(!series||series.length<1){c.fillStyle='#8b949e';c.fillText('waiting for data…',12,22);return;}
  const xs=series.map(p=>p[0]), ys=series.map(p=>p[1]);
  const x0=Math.min(...xs), x1=Math.max(...xs);
  let lo=ymin===null?Math.min(...ys):ymin, hi=ymax===null?Math.max(...ys):ymax;
  if(hi-lo<1e-6){hi=lo+1}
  c.strokeStyle='#30363d'; c.beginPath(); c.moveTo(40,H-24); c.lineTo(W-8,H-24); c.stroke();
  c.fillStyle='#8b949e'; c.font='11px monospace';
  c.fillText(label,8,14);
  c.textAlign='right';
  c.fillText(hi.toFixed(2),W-10,14);
  c.fillText(lo.toFixed(2),W-10,H-8);
  c.textAlign='left';
  c.strokeStyle=color; c.lineWidth=1.5; c.beginPath();
  series.forEach((p,i)=>{const x=40+(W-50)*(p[0]-x0)/Math.max(1,(x1-x0)); const y=H-24-(H-50)*(p[1]-lo)/Math.max(1e-9,(hi-lo)); i?c.lineTo(x,y):c.moveTo(x,y);});
  c.stroke();
  if(series.length<8){c.fillStyle=color; series.forEach(p=>{const x=40+(W-50)*(p[0]-x0)/Math.max(1,(x1-x0)); const y=H-24-(H-50)*(p[1]-lo)/Math.max(1e-9,(hi-lo)); c.beginPath(); c.arc(x,y,3,0,6.283); c.fill();});}
}
function refresh(){
  fetch('/api/metrics',{cache:'no-store'}).then(r=>r.json()).then(d=>{
    document.getElementById('status').textContent='updated '+new Date().toLocaleTimeString();
    RUNS=d.runs||[];
    const sel=document.getElementById('runsel');
    const cur=sel.value;
    sel.innerHTML=RUNS.map((r,i)=>`<option value="${r.name}">${r.name}</option>`).join('');
    if(cur && RUNS.find(r=>r.name===cur)) sel.value=cur;
    if(!SEL && RUNS.length) SEL=RUNS.findIndex(r=>r.name===sel.value);
    window.__gpuHist=(d.gpu_history||[]).map(p=>[p[0],p[1]]);
    window.__gpuMemHist=(d.gpu_history||[]).filter(p=>p[2]!=null).map(p=>[p[0],p[2]]);
    window.__gpuPwrHist=(d.gpu_history||[]).filter(p=>p[3]!=null).map(p=>[p[0],p[3]]);
    window.__ramHist=(d.ram_history||[]).map(p=>[p[0],p[1]]);
    drawAll();
    const ram=d.ram;
    document.getElementById('ram').textContent=(ram&&ram.used_mb!=null)
      ? (ram.used_mb/1024).toFixed(1)+'/'+((ram.total_mb||0)/1024).toFixed(0)+' GB'
      : '–';
    const g=d.gpu;
    window.__gpuSource=g?g.source:null;
    document.getElementById('utilk').textContent='GPU utilization';
    document.getElementById('util').textContent=(g&&g.util!=null)?g.util+'%':'–';
    const memEl=document.getElementById('mem');
    if(g&&g.mem_used!=null){
      memEl.textContent=(g.mem_total!=null)?Math.round(g.mem_used)+'/'+Math.round(g.mem_total)+' MB':Math.round(g.mem_used)+' MB';
    } else { memEl.textContent='–'; }
    const tempEl=document.getElementById('temp');
    const tempK=document.getElementById('tempk');
    tempK.textContent='gpu temp';
    tempEl.textContent=(g&&g.temp!=null)?g.temp+'°C':'–';
    document.getElementById('probe').textContent=g?(g.status+(g.age!=null?' · '+g.age+'s':'')):'–';
  }).catch(e=>{document.getElementById('status').textContent='error: '+e;});
  setTimeout(refresh, 3000);
}
function drawMaybe(canvas, series, color, label, waiting){
  if(series&&series.length){ draw(canvas, series, color, label); return; }
  const c=canvas.getContext('2d'); const W=canvas.width,H=canvas.height;
  c.clearRect(0,0,W,H); c.fillStyle='#161b22'; c.fillRect(0,0,W,H);
  c.fillStyle='#8b949e'; c.font='11px monospace';
  c.fillText(label,8,14);
  c.fillText(waiting,8,34);
}
function draw2(canvas, s1, c1, l1, s2, c2, l2){
  const c=canvas.getContext('2d'); const W=canvas.width,H=canvas.height;
  c.clearRect(0,0,W,H); c.fillStyle='#161b22'; c.fillRect(0,0,W,H);
  const all=(s1||[]).concat(s2||[]);
  if(!all.length){c.fillStyle='#8b949e';c.fillText('waiting for data…',12,22);return;}
  const xs=all.map(p=>p[0]), ys=all.map(p=>p[1]);
  const x0=Math.min(...xs), x1=Math.max(...xs);
  let lo=Math.min(...ys), hi=Math.max(...ys); if(hi-lo<1e-6){hi=lo+1}
  c.strokeStyle='#30363d'; c.beginPath(); c.moveTo(40,H-24); c.lineTo(W-8,H-24); c.stroke();
  c.fillStyle='#8b949e'; c.font='11px monospace';
  c.fillText(l1,8,14); c.fillText(l2,8,28);
  c.textAlign='right'; c.fillText(hi.toFixed(2),W-10,14); c.fillText(lo.toFixed(2),W-10,H-8); c.textAlign='left';
  const plot=(ser,col)=>{ if(!ser||!ser.length) return; c.strokeStyle=col; c.lineWidth=1.5; c.beginPath();
    ser.forEach((p,i)=>{const x=40+(W-50)*(p[0]-x0)/Math.max(1,(x1-x0)); const y=H-24-(H-50)*(p[1]-lo)/Math.max(1e-9,(hi-lo)); i?c.lineTo(x,y):c.moveTo(x,y);});
    c.stroke();
    if(ser.length<8){c.fillStyle=col; ser.forEach(p=>{const x=40+(W-50)*(p[0]-x0)/Math.max(1,(x1-x0)); const y=H-24-(H-50)*(p[1]-lo)/Math.max(1e-9,(hi-lo)); c.beginPath(); c.arc(x,y,3,0,6.283); c.fill();});}};
  plot(s1,c1); plot(s2,c2);
}

const PL={paper_bgcolor:'#161b22',plot_bgcolor:'#161b22',
  font:{color:'#8b949e',size:10,family:'ui-monospace,SFMono-Regular,Menlo,monospace'},
  margin:{l:48,r:12,t:30,b:28},hovermode:'x unified',
  xaxis:{gridcolor:'#21262d',zeroline:false,color:'#8b949e'},
  yaxis:{gridcolor:'#21262d',zeroline:false,color:'#8b949e'},
  showlegend:true,legend:{orientation:'h',y:1.18,x:0,font:{size:9},bgcolor:'rgba(0,0,0,0)'},
  title:{font:{size:11,color:'#c9d1d9'},x:0.01,xanchor:'left'}};

function line(name, pts, color, dash){
  pts=pts||[];
  return {x:pts.map(p=>p[0]),y:pts.map(p=>p[1]),name:name,mode:'lines',
          line:{color:color,width:1.7,dash:dash||'solid'},connectgaps:true,
          hovertemplate:'%{x}<br>'+name+': %{y:.4f}<extra></extra>'};
}

function plot(id, traces, title, layout){
  const el=document.getElementById(id);
  if(!el) return;
  if(!window.Plotly){
    el.innerHTML='<div style="padding:16px;color:#f85149;font:11px monospace">plotly.js could not be loaded (CDN blocked?)</div>';
    return;
  }
  const lay=Object.assign({},PL,{title:Object.assign({},PL.title,{text:title})},layout||{});
  Plotly.react(el, traces||[], lay, {displayModeBar:false,responsive:true});
}

function plotWaiting(id, title, msg){
  plot(id, [], title, {annotations:[{text:msg,x:0.5,y:0.5,xref:'paper',yref:'paper',
        showarrow:false,font:{color:'#8b949e',size:11}}]});
}

function drawAll(){
  const sel=document.getElementById('runsel');
  const r=RUNS.find(x=>x.name===sel.value)||RUNS[0];
  if(!r) return;
  document.getElementById('step').textContent=r.step+(r.total?(' / '+r.total):'');
  document.getElementById('loss').textContent=(r.loss_ema||r.loss||0).toFixed(3);
  const val=r.val_series.length?r.val_series[r.val_series.length-1]:null;
  document.getElementById('psnr').textContent=val?val[2].toFixed(2)+' dB':'–';
  document.getElementById('speed').textContent=(r.s_per_step||0).toFixed(3)+'s'+(r.eta_min?(' · '+r.eta_min.toFixed(0)+'m'):'');
  document.getElementById('lr').textContent=(r.lr||0).toExponential(2);
  document.getElementById('cfg').textContent=`C=${r.cfg.context} T=${r.cfg.target} batch=${r.cfg.batch}`;
  const emaSeries=(function(){
    const out=[]; let e=null;
    for(const p of r.loss_series){ e = e===null ? p[1] : 0.995*e + 0.005*p[1]; out.push([p[0], e]); }
    return out;
  })();
  plot('psnrChart',[line('val PSNR',r.val_series.map(v=>[v[0],v[2]]),'#3fb950'),
                    line('test PSNR',(r.test_series||[]).map(v=>[v[0],v[2]]),'#39c5cf','dot')],
       'PSNR pooled (dB)');
  plot('lossChart',[line('train loss',r.loss_series,'#58a6ff'),
                    line('ema (0.995)',emaSeries,'#8b949e','dot')],'loss');
  plot('logChart',[line('log10 loss',r.loss_series.map(p=>[p[0],Math.log10(p[1]+1e-9)]),'#bc8cff'),
                    line('log10 ema',emaSeries.map(p=>[p[0],Math.log10(p[1]+1e-9)]),'#8b949e','dot')],
       'log10 loss');
  plot('speedChart',[line('s/step',r.speed_series,'#d29922')],'step time (s)');

  const A=r.act_series||[];
  plot('actChart',[
      line('LEFT dx',A.map(a=>[a[0],a[1]]),'#d29922'),
      line('RIGHT dx',A.map(a=>[a[0],a[2]]),'#3fb950'),
      line('noop drift',A.map(a=>[a[0],a[3]]),'#8b949e','dot'),
      line('single-jump lift',A.map(a=>[a[0],a[6]]),'#58a6ff','dash'),
    ],'action probe: world displacement at 1 s (positive = right / up)');
  plot('actRespectChart',[
      line('L/R respect',A.map(a=>[a[0],a[5]]),'#bc8cff'),
      line('jump respect',A.map(a=>[a[0],a[8]]),'#f0883e'),
    ],'conditioning strength: action effect / drift  (higher = action dominates)');
  if(window.__gpuHist&&window.__gpuHist.length){
    plot('gpuChart',[line('GPU utilization %',window.__gpuHist,'#f0883e')],'GPU utilization %',
         {yaxis:{range:[0,100],gridcolor:'#21262d'}});
  } else {
    plotWaiting('gpuChart','GPU utilization %','waiting for GPU stats');
  }
  if(window.__gpuMemHist&&window.__gpuMemHist.length)
    plot('gpuMemChart',[line('GPU mem MB',window.__gpuMemHist,'#58a6ff')],'GPU memory (MB)');
  else plotWaiting('gpuMemChart','GPU memory (MB)','waiting for GPU memory stats');
  if(window.__gpuPwrHist&&window.__gpuPwrHist.length)
    plot('gpuPwrChart',[line('GPU power mW',window.__gpuPwrHist,'#d29922')],'GPU power (mW)');
  else plotWaiting('gpuPwrChart','GPU power (mW)','waiting for GPU power samples');
  if(window.__ramHist&&window.__ramHist.length)
    plot('ramChart',[line('RAM used MB',window.__ramHist,'#3fb950')],'RAM used (MB)');
  else plotWaiting('ramChart','RAM used (MB)','waiting for RAM stats');
  if(r.deploy_roll_series?.length||r.heun_roll_series?.length){
    const traces=[];
    if(r.deploy_roll_series?.length)
      traces.push(line('Deployed one-shot',r.deploy_roll_series,'#3fb950'));
    if(r.heun_roll_series?.length)
      traces.push(line('Historical Heun (7 calls)',r.heun_roll_series,'#f0883e','dot'));
    plot('rollChart',traces,'Pooled 3 s raw RGB rollout PSNR (dB)');
  } else if(r.roll_series&&r.roll_series.length){
    plot('rollChart',[
      line('rollout h4 PSNR',r.roll_series.map(v=>[v[0],v[1]]),'#3fb950'),
      line('rollout h8 PSNR',r.roll_series.map(v=>[v[0],v[2]]),'#39c5cf','dot'),
      line('rollout h20 PSNR',r.roll_series.map(v=>[v[0],v[3]]),'#f0883e'),
    ],'rollout PSNR (dB)');
  } else {
    plotWaiting('rollChart','rollout PSNR (dB)','no rollout metrics for this run');
  }
  const lat=document.getElementById('latest');
  const L=r.latest||{};
  document.getElementById('latestep').textContent=(L.step!=null)?L.step:'–';
  const sigE='E|'+r.name+'|'+(L.step||'')+'|'+(L.gt||'')+'|'+(L.long||'')+'|'+(L.compare||'');
  if(window.__sigE!==sigE){
    window.__sigE=sigE;
    const tile=(f,label)=>{
      if(!f) return `<figure class="longfig"><div class="pending">${label}<br>pending backfill</div></figure>`;
      return `<figure class="longfig"><video src="/sample/${r.name}/${f}" autoplay muted loop playsinline controls></video><figcaption>${label}</figcaption></figure>`;
    };
    lat.innerHTML = tile(L.gt,'GT reference (3 s)')
                  + tile(L.long,'model generated (3 s)')
                  + tile(L.compare,'GT v model (3 s)');
  }
  const sh=document.getElementById('short');
  const sigH='H|'+r.name+'|'+(r.short||'')+'|'+(L.step||'');
  if(window.__sigH!==sigH){
    window.__sigH=sigH;
    sh.innerHTML = r.short
      ? `<figure class="longfig"><video src="/sample/${r.name}/${r.short}" autoplay muted loop playsinline controls></video><figcaption>step ${L.step} · 0.75 s · GT left, model right</figcaption></figure>`
      : `<figure class="longfig"><figcaption>short clip pending — run make_gt_videos --short</figcaption></figure>`;
  }
  const all=r.media_all||{};
  document.getElementById('allstep').textContent=(all.step!=null)?all.step:'–';
  const r10=document.getElementById('roll10');
  const sigR='R|'+r.name+'|'+(all.step||'')+'|'+(all.roll3s||[]).join(',');
  if(window.__sigR!==sigR){
    window.__sigR=sigR;
    r10.innerHTML=(all.roll3s||[]).map(f=>{
      const m=f.match(/_ctx(\d+)_/); const ctx=m?m[1]:'?';
      const lab=f.startsWith('compare_')?('ctx'+ctx+' · GT v model (3 s)'):('ctx'+ctx+' · model only (3 s)');
      return `<figure class="longfig"><video src="/sample/${r.name}/${f}" autoplay muted loop playsinline controls></video><figcaption>${lab}</figcaption></figure>`;
    }).join('')||'<figure class="longfig"><figcaption>no 3 s rollouts yet</figcaption></figure>';
  }
  const s10=document.getElementById('short10');
  const sigA='A|'+r.name+'|'+(all.step||'')+'|'+(all.shorts||[]).join(',');
  if(window.__sigA!==sigA){
    window.__sigA=sigA;
    s10.innerHTML=(all.shorts||[]).map(f=>{
      const m=f.match(/_ctx(\d+)_/); const ctx=m?m[1]:'?';
      const lab=f.startsWith('short_model_')?('ctx'+ctx+' · model only · 0.75 s'):('ctx'+ctx+' · GT v model · 0.75 s');
      return `<figure class="longfig"><video src="/sample/${r.name}/${f}" autoplay muted loop playsinline controls></video><figcaption>${lab}</figcaption></figure>`;
    }).join('')||'<figure class="longfig"><figcaption>no short loops yet</figcaption></figure>';
  }
  const s=document.getElementById('samples');
  const sigS='S|'+r.name+'|'+(r.samples||[]).join(',');
  if(window.__sigS!==sigS){
    window.__sigS=sigS;
    s.innerHTML=r.samples.map(f=>`<figure class="longfig"><a href="/sample/${r.name}/${f}" target="_blank" rel="noopener"><img src="/sample/${r.name}/${f}" alt="sample ${f}"></a><figcaption>image ${f.replace(/\.png$/,'')}</figcaption></figure>`).join('');
  }
  const lng=document.getElementById('longs');
  const sigL='L|'+r.name+'|'+(r.longs||[]).join(',');
  if(window.__sigL!==sigL){
    window.__sigL=sigL;
    lng.innerHTML=(r.longs||[]).map(f=>{
      const isGt=f.includes('_gt');
      const label=isGt?'GT reference (3 s)':'model generated (3 s)';
      return `<figure class="longfig"><video src="/sample/${r.name}/${f}" autoplay muted loop playsinline controls></video><figcaption>${label}</figcaption></figure>`;
    }).join('');
  }
  const vids=document.getElementById('videos');
  const sigV='V|'+r.name+'|'+(r.videos||[]).join(',');
  if(window.__sigV!==sigV){
    window.__sigV=sigV;
    vids.innerHTML=r.videos.map(f=>{
      const isCmp = f.startsWith('compare_');
      const parts = f.replace(/\.mp4$/,'').split('_');
      const label = isCmp ? 'GT (left) vs model (right)' : ('model ' + parts.slice(0,2).join(' '));
      return `<figure class="longfig"><video src="/sample/${r.name}/${f}" autoplay muted loop playsinline controls></video><figcaption>${label}</figcaption></figure>`;
    }).join('');
  }
}
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function fmtDate(iso){
  const d=new Date(iso);
  if(isNaN(d)) return iso||'';
  return d.toLocaleString([], {month:'short', day:'2-digit', hour:'2-digit', minute:'2-digit'});
}
function stabilityText(st){
  if(!st) return '';
  const ratio=(k)=>{const a=st['free_over_reset_'+k]; if(a!=null) return a;
                    const r=st['ratio_'+k]; return (r!=null&&r!==0)?1/r:null;};
  const bits=[];
  const a3=ratio('16_48'), a5=ratio('48_80');
  if(a3!=null) bits.push('@3s ×'+(+a3).toFixed(2));
  if(a5!=null) bits.push('@5s ×'+(+a5).toFixed(2));
  return bits.join(' · ');
}
function renderEvalTabs(){
  const box=document.getElementById('evaltabs');
  const sig=EVALS.map(e=>e.id+'|'+e.mtime+'|'+e.step).join(',');
  if(window.__sigET===sig) return;
  window.__sigET=sig;
  if(!EVALS.length){ box.innerHTML='<small>no evaluations found</small>'; return; }
  if(!EVALSEL || !EVALS.some(e=>e.id===EVALSEL)) EVALSEL=EVALS[0].id;
  box.innerHTML=EVALS.map(e=>`<button class="evaltab${e.id===EVALSEL?' on':''}" data-id="${esc(e.id)}">${esc(e.id)}<small>step ${e.step} · ${esc(fmtDate(e.mtime))}</small></button>`).join('');
  box.querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>{
    EVALSEL=b.dataset.id;
    box.querySelectorAll('button').forEach(x=>x.classList.toggle('on',x.dataset.id===EVALSEL));
    renderEvalDetail();
  }));
}
function renderEvalDetail(){
  const sum=document.getElementById('evalsum');
  const box=document.getElementById('evalgrid');
  const e=EVALS.find(x=>x.id===EVALSEL)||EVALS[0];
  if(!e){ sum.textContent='no evaluations found'; box.innerHTML=''; window.__sigEG=''; return; }
  const sig=e.id+'|'+e.mtime+'|'+(e.videos||[]).map(v=>v.file).join(',');
  if(window.__sigEG===sig) return;
  window.__sigEG=sig;
  const mean=(e.summary&&e.summary.mean_cum_psnr)||{};
  const ps=['1s','3s','5s'].filter(k=>mean[k]!=null).map(k=>k+' '+(+mean[k]).toFixed(2)+' dB').join(' / ');
  let line=`step ${e.step} · ${e.n_windows} windows`+(ps?` · mean PSNR ${ps}`:'');
  const st=stabilityText(e.summary&&e.summary.stability);
  if(st) line+=` · stability free/reset ${st}`;
  sum.textContent=line;
  box.innerHTML=(e.videos||[]).map(v=>{
    const psvals=[['1s',v.cum_1s_psnr],['3s',v.cum_3s_psnr],['5s',v.cum_5s_psnr]]
      .filter(p=>p[1]!=null).map(p=>p[0]+' '+(+p[1]).toFixed(2)+' dB').join(' · ');
    const cap=`${esc(v.window_name||v.file)} · start ${v.start!=null?esc(v.start):'–'}${psvals?' · PSNR '+psvals:''}`;
    return `<figure class="evalfig"><video src="/eval/${encodeURIComponent(e.id)}/${encodeURIComponent(v.file)}" autoplay muted loop playsinline controls></video><figcaption>${cap}</figcaption></figure>`;
  }).join('');
}
function refreshEvals(){
  fetch('/api/evals',{cache:'no-store'}).then(r=>r.json()).then(d=>{
    EVALS=d.evals||[];
    renderEvalTabs();
    renderEvalDetail();
  }).catch(e=>{const s=document.getElementById('evalsum'); if(s) s.textContent='evals error: '+e;})
   .finally(()=>setTimeout(refreshEvals, 3000));
}
document.getElementById('runsel').addEventListener('change', drawAll);
refresh();
</script></body></html>"""


def _parse_range(header, size):
    """Parse one ``bytes=start-end`` range. Return (start, end) or raise ValueError.

    Multi-range requests are rejected (video players use a single range).
    """
    if not header:
        return None
    h = header.strip()
    if not h.lower().startswith("bytes="):
        raise ValueError("bad range unit")
    spec = h[6:].strip()
    if not spec or "," in spec:
        raise ValueError("multi/invalid range")
    first, sep, last = spec.partition("-")
    if not sep:
        raise ValueError("bad range")
    if first == "":
        if last == "":
            raise ValueError("empty range")
        n = int(last)
        if n <= 0 or size <= 0:
            raise ValueError("invalid suffix range")
        start, end = max(0, size - n), size - 1
    else:
        start = int(first)
        end = int(last) if last else size - 1
        if start < 0 or end < start or size <= 0 or start >= size:
            raise ValueError("unsatisfiable range")
        end = min(end, size - 1)
    return start, end


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="text/html"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def _send_file(self, p, ctype="video/mp4"):
        """Stream a file with single-range support (video seeking / phone playback)."""
        try:
            size = p.stat().st_size
        except OSError:
            self._send(404, b"not found", "text/plain")
            return
        rng = self.headers.get("Range")
        try:
            parsed = _parse_range(rng, size) if rng else None
        except (TypeError, ValueError):
            self.send_response(416)
            self.send_header("Content-Range", "bytes */%d" % size)
            self.send_header("Content-Length", "0")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        if parsed:
            start, end = parsed
            self.send_response(206)
            self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
        else:
            start, end = 0, size - 1
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(max(0, end - start + 1)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if size == 0:
            return
        try:
            with p.open("rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(65536, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _serve_eval(self, rest):
        """GET /eval/<eval_id>/<filename>: only enumerated mp4s, strictly contained."""
        if rest.count("/") != 1:
            self._send(404, b"not found", "text/plain")
            return
        eval_id, filename = rest.split("/", 1)
        if (not eval_id or not filename or ".." in eval_id or ".." in filename
                or eval_id in (".", "..") or filename in (".", "..")
                or not filename.lower().endswith(".mp4")):
            self._send(404, b"not found", "text/plain")
            return
        entry = next((e for e in evals_api() if e["id"] == eval_id), None)
        if entry is None or filename not in {v["file"] for v in entry["videos"]}:
            self._send(404, b"not found", "text/plain")
            return
        root = REPORTS.resolve()
        base = (REPORTS / eval_id).resolve()
        p = (base / filename).resolve()
        if (base.parent != root or p.parent != base or root not in p.parents
                or p.suffix.lower() != ".mp4" or not p.is_file()):
            self._send(404, b"not found", "text/plain")
            return
        self._send_file(p, "video/mp4")

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path in ("/", "/index.html"):
            self._send(200, PAGE.encode())
        elif path == "/api/metrics":
            with GPU_LOCK:
                hist = list(GPU_HIST)
            with GPU_LOCK:
                ram_hist = list(RAM_HIST)
            body = json.dumps({"runs": discover(), "gpu": gpu_info(), "ram": sys_mem_info(),
                               "gpu_history": hist, "ram_history": ram_hist,
                               "time": time.time()}).encode()
            self._send(200, body, "application/json")
        elif path == "/api/evals":
            body = json.dumps({"evals": evals_api(), "time": time.time()}).encode()
            self._send(200, body, "application/json")
        elif path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        elif path.startswith("/eval/"):
            self._serve_eval(path[len("/eval/"):])
        elif path.startswith("/sample/"):
            parts = path.strip("/").split("/", 2)
            if len(parts) == 3:
                p = (CKPT / parts[1] / "samples" / parts[2]).resolve()
                if p.is_file() and p.suffix in (".png", ".mp4") and CKPT in p.parents:
                    ctype = "image/png" if p.suffix == ".png" else "video/mp4"
                    self._send_file(p, ctype)
                    return
            self._send(404, b"not found", "text/plain")
        else:
            self._send(404, b"not found", "text/plain")


def gpu_sampler():
    while True:
        try:
            g = gpu_info()
            if g is not None and g.get("util") is not None:
                with GPU_LOCK:
                    GPU_HIST.append([time.time(), g["util"], g.get("mem_used"),
                                     g.get("gpu_mw")])
                rm = sys_mem_info()
                if rm.get("used_mb") is not None:
                    with GPU_LOCK:
                        RAM_HIST.append([time.time(), rm["used_mb"]])
        except Exception:
            pass
        time.sleep(5)


_EMPTY_MEDIA = {"gt": None, "long": None, "compare": None, "short": None, "grid": None}

_MEDIA_PATTERNS = (
    ("compare", re.compile(r"^compare_step(\d+)_ctx0_3s\.mp4$")),
    ("long", re.compile(r"^long_(\d+)_ctx0_3s\.mp4$")),
    ("gt", re.compile(r"^gt_(\d+)_ctx0_3s\.mp4$")),
    ("short", re.compile(r"^short_(\d+)_ctx0_(\d+)f\.mp4$")),
    ("grid", re.compile(r"^step(\d+)_ctx0_3s_grid\.png$")),
)


_MULTI_PATTERNS = (
    ("compare", re.compile(r"^compare_step(\d+)_ctx(\d+)_3s\.mp4$")),
    ("long", re.compile(r"^long_(\d+)_ctx(\d+)_3s\.mp4$")),
    ("gt", re.compile(r"^gt_(\d+)_ctx(\d+)_3s\.mp4$")),
    ("train_gt", re.compile(r"^train_gt_(\d+)_ctx(\d+)_3s\.mp4$")),
    ("short", re.compile(r"^short_(\d+)_ctx(\d+)_(\d+)f\.mp4$")),
    ("short_model", re.compile(r"^short_model_(\d+)_ctx(\d+)_(\d+)f\.mp4$")),
    ("grid", re.compile(r"^step(\d+)_ctx(\d+)_3s_grid\.png$")),
)


def _media_bundle(sd, step):
    """Every artifact of ONE media step, across all contexts: the 10 x 3 s rollouts and the
    10 x 0.75 s single-rollout loops the media writer emits per 500 steps."""
    out = {"step": int(step), "roll3s": [], "shorts": [], "grids": [], "gt": [], "train_gt": []}
    try:
        names = [f.name for f in sd.iterdir()]
    except OSError:
        return out
    rows = []
    for n in names:
        for kind, rx in _MULTI_PATTERNS:
            m = rx.match(n)
            if not m:
                continue
            if int(m.group(1)) != int(step):
                break
            ctx = int(m.group(2))
            if kind == "compare":
                rows.append((ctx, 0, kind, n))
            elif kind == "long":
                rows.append((ctx, 1, kind, n))
            elif kind == "short":
                rows.append((ctx, 2, kind, n))
            elif kind == "short_model":
                rows.append((ctx, 3, kind, n))
            elif kind == "grid":
                out["grids"].append(n)
            elif kind == "gt":
                out["gt"].append(n)
            else:
                out["train_gt"].append(n)
            break
    rows.sort()
    out["roll3s"] = [n for _, k, kind, n in rows if kind in ("compare", "long")]
    out["shorts"] = [n for _, k, kind, n in rows if kind in ("short", "short_model")]
    out["grids"].sort(); out["gt"].sort(); out["train_gt"].sort()
    return out


def _empty_media():
    return dict(_EMPTY_MEDIA)


def _media_index(sd):
    """Index ctx0 media by step: ``{step: {gt, long, compare, short, grid}}`` (None when absent)."""
    idx = {}
    try:
        names = [f.name for f in sd.iterdir()]
    except OSError:
        return idx
    for n in names:
        for key, rx in _MEDIA_PATTERNS:
            m = rx.match(n)
            if m:
                idx.setdefault(int(m.group(1)), _empty_media())[key] = n
                break
    return idx


def _recent_pick(items, n=10):
    """Clips from the newest steps first.

    The history panels used to spread the pick over every step ever written, so early-checkpoint
    meltdowns (3k-11k) kept resurfacing next to current output. Prefer the newest steps instead.
    """
    def step_of(x):
        m = re.search(r"(\d{4,})", x)
        return int(m.group(1)) if m else 0
    return sorted(items, key=step_of, reverse=True)[:n]


def _uniform_pick(items, n=10):
    """At most n items spread uniformly over the sorted list: first, last, evenly between."""
    items = list(items)
    if len(items) <= n:
        return items
    if n <= 1:
        return items[:1]
    idx = [round(i * (len(items) - 1) / (n - 1)) for i in range(n)]
    return [items[i] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    threading.Thread(target=gpu_sampler, daemon=True).start()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"dashboard on http://{args.host}:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()

