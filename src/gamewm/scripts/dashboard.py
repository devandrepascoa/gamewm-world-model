"""Live training dashboard (stdlib only).

    python -m gamewm.scripts.dashboard --port 7860

Serves a self-refreshing page with loss / val-PSNR / step-time charts, GPU
stats, ETA, and the latest GT-vs-prediction sample grids written by training.
"""

import argparse
import csv
import json
import math
import subprocess
import threading
import time
from collections import deque
from urllib.parse import urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CKPT = ROOT / "data" / "ckpt"
MAX_POINTS = 1500
GPU_HIST = deque(maxlen=720)  # ~1h at one sample / 5s
RAM_HIST = deque(maxlen=720)
GPU_LOCK = threading.Lock()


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


def _macos_gpu_info():
    """Read the root-owned JSON written by scripts/gpu_probe_macos.sh (macOS only).

    Status: live / stale / missing / error.  Age comes from the sample timestamp
    (falling back to file mtime); stale samples never surface a util value.
    """
    import os
    import sys
    if sys.platform != "darwin":
        return None
    path = os.environ.get("GAMEWM_GPU_JSON", "/var/run/gamewm/gpu.json")
    out = {"source": "macos-probe", "mem_used": None, "mem_total": None, "temp": None,
           "util": None, "status": "missing", "age": None}

    def mtime_age():
        try:
            return round(time.time() - os.path.getmtime(path), 1)
        except Exception:
            return None

    try:
        raw = open(path).read()
    except Exception:
        age = mtime_age()
        if age is None:
            return out
        out["age"] = age
        out["status"] = "stale" if age > 6 else "missing"
        return out
    try:
        data = json.loads(raw)
    except Exception:
        out["status"] = "error"
        out["error"] = "bad json"
        out["age"] = mtime_age()
        return out
    if not isinstance(data, dict):
        out["status"] = "error"
        out["error"] = "probe JSON is not an object"
        out["age"] = mtime_age()
        return out
    ts = data.get("ts")
    try:
        age = round(time.time() - float(ts), 1)
    except Exception:
        age = mtime_age()
    out["age"] = age
    if data.get("error"):
        out["status"] = "error"
        out["error"] = str(data.get("error"))
        return out
    util = data.get("util")
    if not isinstance(util, (int, float)) or not (0 <= float(util) <= 100):
        out["status"] = "error"
        out["error"] = "invalid sample"
        return out
    if age is not None and age <= 6:
        out["util"] = int(round(float(util)))
        out["status"] = "live"
    else:
        out["status"] = "stale"
    out["gpu_mw"] = data.get("gpu_mw")
    out["thermal"] = data.get("thermal")
    rt = _runtime_stats()
    if rt is not None:
        out["mem_used"] = rt.get("mem_driver_mb") or rt.get("mem_used_mb")
        try:
            out["mem_total"] = round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e6)
        except Exception:
            out["mem_total"] = None
    return out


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
    """System RAM usage (MB) for macOS and Linux, plus macOS memory pressure when available."""
    import os
    import sys
    out = {"used_mb": None, "total_mb": None, "pressure": None}
    try:
        if sys.platform == "darwin":
            total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], timeout=2).decode().strip())
            vm = subprocess.check_output(["vm_stat"], timeout=2).decode()
            vals = {}
            for line in vm.splitlines():
                if ":" in line:
                    key, val = line.split(":", 1)
                    vals[key.strip()] = int(val.strip().rstrip(".")) if val.strip().rstrip(".").isdigit() else 0
            page = int(vals.get("page size of", 4096)) if vals.get("page size of") else 4096
            if page < 1000:
                page = page * 4096 if page else 4096
            used_pages = (vals.get("Pages active", 0) + vals.get("Pages wired down", 0)
                          + vals.get("Pages occupied by compressor", 0))
            out["total_mb"] = round(total / 1e6)
            out["used_mb"] = round(used_pages * page / 1e6)
            try:
                pr = subprocess.check_output(["memory_pressure"], timeout=2).decode()
                for line in pr.splitlines():
                    if "System-wide memory free percentage" in line:
                        out["pressure"] = line.split(":")[-1].strip()
            except Exception:
                pass
        else:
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
        return _macos_gpu_info()


def discover():
    runs = []
    if not CKPT.exists():
        return runs
    for d in sorted(CKPT.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        logs = read_csv(d / "log.csv")
        vals = read_csv(d / "metrics.csv")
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
            if s is not None and vl is not None and vp is not None:
                val_map[int(s)] = [int(s), vl, vp]
            tl = _f(r.get("test_loss")); tp = _f(r.get("test_psnr"))
            if s is not None and tl is not None and tp is not None:
                test_map[int(s)] = [int(s), tl, tp]
        val_series = [val_map[k] for k in sorted(val_map)]
        test_series = [test_map[k] for k in sorted(test_map)]
        last = logs[-1] if logs else {}
        samples = []
        videos = []
        longs = []
        media_sig = ""
        sd = d / "samples"
        if sd.exists():
            samples = _uniform_pick(sorted([f.name for f in sd.glob("*.png") if not f.name.startswith("long_")]), 20)
            import re as _re
            def _long_key(n):
                m = _re.search(r"long_(\d+)", n)
                step = int(m.group(1)) if m else 0
                return (step, 0 if "_gt" in n else 1)  # GT left, model right
            longs = _uniform_pick(sorted([f.name for f in sd.glob("long_*.mp4")], key=_long_key), 10)
            videos = _uniform_pick(sorted([f.name for f in sd.glob("*.mp4") if not f.name.startswith("long_")]), 10)
            media_sig = "|".join(f"{n}:{int(f.stat().st_mtime)}"
                                 for n in samples + longs + videos
                                 for f in [sd / n])
        step = int(float(last.get("step", 0) or 0))
        eta = None
        if total and step and speed_series:
            sp = speed_series[-1][1] or 0
            if sp > 0:
                eta = (total - step) * sp / 60.0
        roll_map = {}
        for r in vals:
            st = _f(r.get("step"))
            h4 = _f(r.get("roll5_h4")); h8 = _f(r.get("roll5_h8")); h20 = _f(r.get("roll5_h20"))
            if st is not None and h4 is not None and h20 is not None:
                roll_map[int(st)] = [int(st), h4, h8 if h8 is not None else h4, h20]
        roll_series = [roll_map[k] for k in sorted(roll_map)]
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
            "media_sig": media_sig,
            "roll_series": roll_series,
            "cfg": {
                "context": cfg.get("data", {}).get("context"),
                "target": cfg.get("data", {}).get("target"),
                "batch": cfg.get("train", {}).get("batch_size"),
                "steps": total,
            },
        })
    return runs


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
small{color:#8b949e}
select{background:#161b22;color:#c9d1d9;border:1px solid #30363d;border-radius:6px;padding:4px}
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
<canvas id="lossChart" width="900" height="220"></canvas>
<canvas id="psnrChart" width="900" height="220"></canvas>
<canvas id="speedChart" width="900" height="220"></canvas>
<canvas id="trainChart" width="900" height="220"></canvas>
<canvas id="gpuChart" width="900" height="220"></canvas>
<canvas id="gpuMemChart" width="900" height="220"></canvas>
<canvas id="gpuPwrChart" width="900" height="220"></canvas>
<canvas id="ramChart" width="900" height="220"></canvas>
<canvas id="rollChart" width="900" height="220"></canvas>
</div>
<h3 class="mhead">Model rollouts — 3 s (with GT comparison)</h3><div id="longs"></div>
<h3 class="mhead">Model rollouts — 1 s and GT vs model comparisons</h3><div id="videos"></div>
<h3 class="mhead">Frames (model)</h3><div id="samples"></div>
<script>
let RUNS=[], SEL=0;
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
    document.getElementById('utilk').textContent=(g&&g.source==='macos-probe')?'GPU active residency':'GPU utilization';
    document.getElementById('util').textContent=(g&&g.util!=null)?g.util+'%':'–';
    const memEl=document.getElementById('mem');
    if(g&&g.mem_used!=null){
      memEl.textContent=(g.mem_total!=null)?Math.round(g.mem_used)+'/'+Math.round(g.mem_total)+' MB':Math.round(g.mem_used)+' MB';
    } else { memEl.textContent='–'; }
    const tempEl=document.getElementById('temp');
    const tempK=document.getElementById('tempk');
    if(g&&g.source==='macos-probe'){
      tempK.textContent='thermal pressure';
      tempEl.textContent=(g.thermal&&g.thermal!=='unknown')?g.thermal:'–';
    } else {
      tempK.textContent='gpu temp';
      tempEl.textContent=(g&&g.temp!=null)?g.temp+'°C':'–';
    }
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
  draw(document.getElementById('lossChart'), r.loss_series, '#58a6ff', 'train loss');
  draw(document.getElementById('speedChart'), r.speed_series, '#d29922', 's/step');
  draw2(document.getElementById('psnrChart'),
        r.val_series.map(v=>[v[0],v[2]]), '#3fb950', 'val PSNR pooled (dB)',
        (r.test_series||[]).map(v=>[v[0],v[2]]), '#39c5cf', 'test PSNR pooled (dB)');
  draw(document.getElementById('trainChart'), r.loss_series.map(p=>[p[0],Math.log(p[1]+1e-6)]), '#bc8cff', 'log(loss)');
  if(window.__gpuHist&&window.__gpuHist.length){
    const gl=(window.__gpuSource==='macos-probe')?'GPU active residency % (history)':'GPU utilization % (history)';
    draw(document.getElementById('gpuChart'), window.__gpuHist, '#f0883e', gl, 0, 100);
  }
  drawMaybe(document.getElementById('gpuMemChart'), window.__gpuMemHist, '#58a6ff',
            'GPU mem MB (history)', 'waiting for GPU memory stats (trainer runtime.json)');
  drawMaybe(document.getElementById('gpuPwrChart'), window.__gpuPwrHist, '#d29922',
            'GPU power mW (history)', 'waiting for GPU power (macOS probe)');
  drawMaybe(document.getElementById('ramChart'), window.__ramHist, '#3fb950',
            'RAM used MB (history)', 'waiting for RAM stats');
  const rc=document.getElementById('rollChart').getContext('2d');
  if(r.roll_series&&r.roll_series.length){
    draw2(document.getElementById('rollChart'),
      r.roll_series.map(v=>[v[0],v[1]]), '#3fb950', 'rollout h4 PSNR (dB)',
      r.roll_series.map(v=>[v[0],v[3]]), '#f0883e', 'rollout h20 PSNR (dB)');
  } else {
    rc.clearRect(0,0,900,220); rc.fillStyle='#161b22'; rc.fillRect(0,0,900,220);
    rc.fillStyle='#8b949e'; rc.font='11px monospace';
    rc.fillText('no rollout metrics for this run',12,22);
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
document.getElementById('runsel').addEventListener('change', drawAll);
refresh();
</script></body></html>"""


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

    def do_GET(self):
        path = urlparse(self.path).path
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
        elif path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        elif path.startswith("/sample/"):
            parts = path.strip("/").split("/", 2)
            if len(parts) == 3:
                p = (CKPT / parts[1] / "samples" / parts[2]).resolve()
                if p.exists() and p.suffix in (".png", ".mp4") and CKPT in p.parents:
                    ctype = "image/png" if p.suffix == ".png" else "video/mp4"
                    self._send(200, p.read_bytes(), ctype)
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

