# M5 Pro (48 GB) Offline Pilot Plan

> Side-experiment plan for a **MacBook Pro M5 Pro, 48 GB unified memory**, run manually.
> The RTX 3060 laptop keeps the main chain; **nothing here blocks or depends on the main
> goal**. Treat Mac results as optional evidence for capacity/seam decisions.

---

## 0. Why the Mac

The 3060 (6 GB) fits this model easily (peak ~0.85 GB) but caps **model capacity, patch
resolution, batch size, and long-window rollouts**. The M5 Pro's 48 GB unified memory
allows experiments that are impossible on the 3060:

| Axis | 3060 6 GB | M5 Pro 48 GB |
|---|---|---|
| dim / depth | 256 / 8 (current) | 384–512 / 12–16 |
| spatial patch | 6×6 | 4×4 (540 tokens) possible |
| batch | 8–16 | 24–64 (memory permitting) |
| long rollouts | 3–5 s eval | 5–10 s eval feasible |

The Mac is **not** expected to replace the 3060 for throughput (PyTorch MPS is usually
slower than CUDA per step), so the goal is **capacity/quality evidence in ~1 h chunks**.

---

## 0.5 GPU policy (codex + user requirement)

**GPU or nothing.** The code refuses to run on CPU: `gamewm.platform.require_accelerator()`
raises `RuntimeError` unless a CUDA or Apple **MPS** accelerator is present. The trainer and
all torch-based eval scripts call it, so a CPU fallback is impossible by accident.
`GAMEWM_ALLOW_CPU=1` exists only for unit tests and must not be set for these runs.

Verify the Mac is using its GPU before anything else:

```bash
source .venv/bin/activate
python -c "import gamewm.platform as p; print(p.get_device(), p.describe(p.get_device()))"
# must print: mps mps (apple silicon)
```

FP32 on MPS (Apple fp16/autocast is unreliable). `PYTORCH_ENABLE_MPS_FALLBACK` may be used
only after a missing-op error is identified, and then only with that exact setting benchmarked.

## 1. What to install (one-time, ~15 min)

```bash
# Homebrew + uv
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install uv

# Clone the private repo (HTTPS; use a GitHub token or gh auth first)
git clone https://github.com/devandrepascoa/gamewm-world-model.git ~/gamewm
cd ~/gamewm

# Python 3.11 env + deps (torch wheel for Apple silicon includes MPS)
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
uv pip install lpips opencv-python-headless
python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
```

Expected last line: `2.x.x True`.

---

## 2. Data + checkpoints — via private Cloudflare R2 (presigned links)

The R2 bucket is **private**. Ask the 3060 side for **presigned URLs** (they are sent in chat,
never committed). The compact pilot bundle is `gamewm_mac_bundle.tar` (~101 MB): 8 training
runs + 4 test runs (shards/valid/actions), the cached engine bank, and the frozen clip
manifest — enough to validate the MPS pipeline and run a short capacity pilot. The full
dataset and the pinned 30k checkpoint are published on request (larger, slower upload).

```bash
cd ~/IdeaProjects/gamewm-world-model   # ALWAYS extract from the repo root
curl -fL "<presigned-url-for-gamewm_mac_bundle.tar>" -o gamewm_mac_bundle.tar
curl -fL "<presigned-url-for-gamewm_mac_metadata.tar>" -o gamewm_mac_metadata.tar
tar -xf gamewm_mac_bundle.tar          # creates ./data/ + reports/clips_val_15.json
tar -xf gamewm_mac_metadata.tar        # adds event_frames.json, manifest.json, novelty/
ls data/supertux_l1_48                 # shards valid actions novelty + event_frames.json + manifest.json
```

Both tars store repo-relative `./data/...` paths — do **not** use `tar -C ...` (it would create
a doubled `data/data/...` layout). If `data/` was deleted, re-download both tars.

If the bundle predates the metadata fix (no `event_frames.json`), fetch the small metadata
tarball (presigned link in chat) and merge it:

```bash
curl -fL "<presigned-url-for-gamewm_mac_metadata.tar>" -o gamewm_mac_metadata.tar
tar -xf gamewm_mac_metadata.tar -C data/supertux_l1_48
```

`scripts/make_mac_bundle.sh` now builds bundles that already include this metadata.

**The checkpoint is optional.** The capacity/patch configs train **from scratch** (an
architecture change cannot load the 256-wide EMA anyway), so you do **not** need
`gamewm_mac_ckpt30k.tar` for the 1-hour pilot. It is only useful later for a warm-start
baseline or a realistic validation smoke test:
```bash
# OPTIONAL — skip for the from-scratch pilot
curl -fL "<presigned-url-for-gamewm_mac_ckpt30k.tar>" -o gamewm_mac_ckpt30k.tar
tar -xf gamewm_mac_ckpt30k.tar         # data/ckpt/l1_clean60k_keep30k/
```

Because the bundle is a subset, treat Mac training/validation as a **plumbing + throughput +
capacity signal**, not a quality claim; the 3060 runs remain the source of truth.

Validation manifest `reports/clips_val_15.json` is now **portable**: scripts resolve
absolute Linux paths by rebasing on the local `data/` root (fallback: matching shard
filename under `shards/train`). Quality eval now uses unit-range PSNR for one-chunk metrics,
LPIPS on `[-1,1]` inputs, and **shared noise between free and reset rollouts**, and records
the 12 clip IDs/starts. Old 3060 numbers will be re-run with this fixed evaluator before
comparison.

Validation data comes inside `data/supertux_l1_48`:
- `shards/val`, `valid/val`, `actions/val` → **val band x ∈ [1600, 2400)** (held-out runs)
- `shards/test`, `valid/test`, `actions/test` → **test band x ∈ [4200, 6000)** (held-out runs)
- `shards/train` + `valid/train` + `actions/train` → training windows

**Every training run below reports validation**: per-eval `val_psnr`, `test_psnr`,
`roll5_h4..h20` (written to `data/ckpt/<run>/metrics.csv`) plus the full quality eval
(`quality_eval` → PSNR/SSIM/LPIPS/edge + 1/3/5 s stability) and the cached engine control
gate. Do not judge a run on train loss alone.

---

## 3. Benchmark first (10 min) — never guess the step budget

```bash
cd ~/gamewm && source .venv/bin/activate
# 1) inference latency (this also verifies MPS execution): batch 1 (interactive target
#    is < 200 ms per 4-frame chunk) and the production batch 8/4
python -m gamewm.scripts.bench_infer --ckpt data/ckpt/l1_clean60k_keep30k/ckpt_030000.pt --batch 1
python -m gamewm.scripts.bench_infer --ckpt data/ckpt/l1_clean60k_keep30k/ckpt_030000.pt --batch 8
# bench_infer timings include the deployed one-step sampler (steps=1) and the
# multi-step variants; report both the 1-step chunk latency and the model forward

# 2) steady-state train bench: production batch + SHORT aux ramp so the generated-context
#    path is actually exercised; measure s/step from log.csv AFTER the ramp
python - <<'PY'
import yaml
c = yaml.safe_load(open("configs/m5_capacity_384.yaml"))
c["train"]["steps"] = 400
c["train"]["sched_sampling"]["start"] = 100
c["train"]["sched_sampling"]["ramp_steps"] = 100
c["train"]["out"] = "/tmp/m5_bench"
yaml.safe_dump(c, open("/tmp/m5_bench.yaml", "w"), sort_keys=False)
PY
python -m gamewm.train --config /tmp/m5_bench.yaml --steps 400 \
  --eval-every 100000 --ckpt-every 100000 --workers 2
# steady-state = mean s_per_step for /tmp/m5_bench/log.csv rows with step > 250
# (the short aux ramp guarantees the generated-context path is included)
# then subtract LATER the measured cost of one routine eval (metrics.csv lines timed
# via the log timestamps) and the checkpoint saves before computing the 1-hour budget
```

Take `s_per_step` from `data/ckpt/l1_m5_capacity/metrics.csv` (or the printed
`xxx s/step`). Then pick the step count for the 1-hour run:

```
steps ≈ (3600 − 600 eval/overhead) / s_per_step
```

Example: `s/step = 0.18` → ~16,000 steps; `0.30` → ~10,000; `0.45` → ~6,600.
Set `train.steps` in the config to the computed value (round down), and keep
Round the step count **down to a multiple of four** and set
`eval_every = steps // 4` so you get exactly four validation points **and the final step
(eval at step == steps) is always evaluated**.

---

## 3.5 Smoke-test the validation path on the Mac before going offline

Do this **once** on the copied pin, on the Mac, before starting the timed run:

```bash
cd ~/IdeaProjects/gamewm-world-model && source .venv/bin/activate
brew install ffmpeg 2>/dev/null || true
# cache LPIPS weights while online (evaluator raises on non-finite LPIPS)
python -c "import lpips; lpips.LPIPS(net='alex', verbose=False); print('lpips cached')"

# MPS smoke: random-init model is enough for the throughput/eval plumbing
python -m gamewm.scripts.bench_infer --batch 1
python -m gamewm.scripts.bench_infer --batch 8
# a 50-step training smoke on the real config (random init, tiny budget)
python - <<'PY'
import yaml
c = yaml.safe_load(open("configs/m5_capacity_384.yaml"))
c["train"]["steps"] = 50
c["train"]["sched_sampling"]["start"] = 0
c["train"]["sched_sampling"]["ramp_steps"] = 10
c["train"]["out"] = "/tmp/m5_smoke"
c["data"]["workers"] = 0
yaml.safe_dump(c, open("/tmp/m5_smoke.yaml", "w"), sort_keys=False)
PY
python -m gamewm.train --config /tmp/m5_smoke.yaml --steps 50 --eval-every 50 --ckpt-every 50 --workers 0
```

The frozen manifest uses portable path resolution (absolute Linux paths are rebased onto the
local `data/` root or matched by shard filename), noise for quality/rollout comparisons is
CPU-generated and moved to the device so CUDA and MPS see identical draws, and LPIPS/SSIM
now use the correct value ranges. If the smoke test passes, the Mac can run offline.

## 4. The 1-hour training run (primary Mac deliverable)

**Experiment name:** `l1_m5_capacity` (config `configs/m5_capacity_384.yaml`).

- Architecture: **dim 384 / depth 12 / heads 6**, patch 6×6 (capacity test, same seams)
- Data: 64-frame windows, C=16, T=4, depth-11 generated-context aux, mirror 0.5,
  edge loss 0.10, action dropout 0.10, t=1 25 % (identical recipe to the 3060 clean run)
- Train **from scratch** (no warm start): dim 384/depth 12 cannot load the 256-wide
  depth-8 EMA; the loader will (correctly) reject it.
- Optimizer: clean-run recipe, peak LR **2e-4**, warmup 500, cosine over the measured budget
- Batch: **8** (try 16 only if the bench shows ≥1.5× examples/sec without memory pressure)
- MPS settings: `fp16: false`, `workers: 2`, **`preload: false`** (macOS spawn workers would
  copy the 7 GB preload instead of sharing it), `seed: 0`
- Validation: **4 evenly spaced evals including the final step**
  (`eval_every = steps // 4`), saving `last.pt`/`ema.pt`; final `final.pt`

Command (after setting `train.steps` and `eval_every = steps // 4`):

```bash
cd ~/gamewm && source .venv/bin/activate
python -m gamewm.train \
  --config configs/m5_capacity_384.yaml --eval-every <computed> --ckpt-every 1000 --workers 2
```

### Deliverable checklist

```bash
# full quality + stability on fixed clips (12 clips, 5.8 s span)
python -m gamewm.scripts.quality_eval --ckpt data/ckpt/l1_m5_capacity/final.pt \
  --chunks 25 --limit 12 --out reports/quality_m5_capacity.json

# engine control gate (cached bank)
python -m gamewm.scripts.engine_bank score \
  --bank data/engine_bank/l1_branch_bank.npz \
  --ckpt data/ckpt/l1_m5_capacity/final.pt --out reports/engine_m5_capacity.md

# 15-chunk drift eval (frozen val clips)
python -m gamewm.scripts.rollout_eval --ckpt data/ckpt/l1_m5_capacity/final.pt \
  --split val --chunks 15 --clips-file reports/clips_val_15.json \
  --out reports/rollout_m5_capacity_val15.json
```

Send back `data/ckpt/l1_m5_capacity/{final.pt,metrics.csv}` and `reports/*m5*` (rsync to
the 3060 laptop under the same paths).

### Success looks like

- Same or better `val_psnr` / `test_psnr` as the 3060 clean run at the **same number of
  new steps** (≈15 k), i.e., capacity is *not* the bottleneck yet → keep 3060 recipe.
- Better LPIPS / moving-edge error at equal steps → capacity matters; schedule a longer
  3060 run at the same size or move the multi-day run to a bigger GPU.
- Worse on all of the above → MPS/epoch issues; stop after this single run.

---

## 5. Optional second run (only if run 1 shows capacity helps)

`configs/m5_patch4.yaml`: **dim 256 / depth 8 / patch 4×4** (540 tokens vs 240), from
scratch, 1 h budget, batch 4, same validation/deliverables renamed `l1_m5_patch4`. Purpose: test whether smaller patches cut 6×6 seams. Gate: moving-edge
error and seam-band error lower, engine/control and 3–5 s rollouts no worse, inference
still < 200 ms per 4-frame chunk (report `bench_infer` timings).

---

## 6. Rules

1. **Nothing is promoted on train loss.** Validation = val PSNR (routine) + quality eval
   (LPIPS/edge) + engine control + 15-chunk drift; report all four.
2. **One 1-hour run at a time**, one variable changed (capacity *or* patch size).
3. **No recipe changes without review** — ping the 3060 side with the config + bench
   numbers before launching run 2.
4. MPS quirks: keep `fp16: false`; if `PYTORCH_ENABLE_MPS_FALLBACK` spam appears, note the
   operator; do not enable `torch.compile`.
5. If anything errors, attach the traceback + the last 20 lines of `log.csv`; data paths
   are the usual suspects (val/test shard names must match `valid/`).

---

## 7. Reporting: commit partial + final results (Mac side)

Use a dedicated experiment branch so main history stays clean:

```bash
cd ~/gamewm
git switch -c m5/$(date +%Y%m%d)
```

Every partial commit should include the **effective config**, the **source commit sha**
(`git rev-parse HEAD` of the code being run), environment (`python -V`, `uv pip freeze |
grep -Ei 'torch|numpy|opencv|pyyaml'`, device string), **timings** (`s_per_step`, evals
included), and the **checkpoint step** (`metrics.csv` last row) — not just the CSV.

`data/` is git-ignored; **`reports/` and `results/` are tracked**, so this is how the 3060
side sees your progress.

**One-time git setup on the Mac**

```bash
cd ~/gamewm
git config user.name "devandrepascoa"
git config user.email "devandrepascoa@users.noreply.github.com"
gh auth login          # or: git remote set-url origin https://<PAT>@github.com/devandrepascoa/gamewm-world-model.git
```

**After every validation point (partial results; commit works offline)**

```bash
cd ~/gamewm
mkdir -p results/l1_m5_capacity
cp data/ckpt/l1_m5_capacity/metrics.csv results/l1_m5_capacity/metrics.csv
cp data/ckpt/l1_m5_capacity/log.csv     results/l1_m5_capacity/log.csv
# metadata promised above: effective config, source sha, env, timings, checkpoint step
cp data/ckpt/l1_m5_capacity/config.yaml results/l1_m5_capacity/config.yaml 2>/dev/null || true
git rev-parse HEAD > results/l1_m5_capacity/source_sha.txt
{ python -V; uv pip freeze | grep -Ei '^(torch|numpy|opencv|pyyaml)'; } \
  > results/l1_m5_capacity/env.txt
tail -1 results/l1_m5_capacity/metrics.csv > results/l1_m5_capacity/checkpoint_step.txt
tail -1 results/l1_m5_capacity/log.csv > results/l1_m5_capacity/last_log_row.txt
git add results reports
git commit -m "m5 partial: l1_m5_capacity step $(tail -1 results/l1_m5_capacity/metrics.csv | cut -d, -f1)"
# push the CURRENT branch (not master), or leave the commit and push when back online
git push -u origin "$(git branch --show-current)"
```

Do this **after each routine eval** (four times in the 1-hour run). Partial commits are
expected — they let me compare your curve live with the 3060 clean run.

**At the end of the run (final results)**

```bash
cd ~/gamewm
# 1) run the end-of-run suite and collect metadata BEFORE committing
python -m gamewm.scripts.quality_eval --ckpt data/ckpt/l1_m5_capacity/final.pt \
  --chunks 25 --limit 12 --out reports/quality_m5_capacity.json
python -m gamewm.scripts.engine_bank score --bank data/engine_bank/l1_branch_bank.npz \
  --ckpt data/ckpt/l1_m5_capacity/final.pt --out reports/engine_m5_capacity.md
python -m gamewm.scripts.rollout_eval --ckpt data/ckpt/l1_m5_capacity/final.pt \
  --split val --chunks 15 --clips-file reports/clips_val_15.json \
  --out reports/rollout_m5_capacity_val15.json
cp data/ckpt/l1_m5_capacity/metrics.csv results/l1_m5_capacity/final_metrics.csv
cp data/ckpt/l1_m5_capacity/log.csv     results/l1_m5_capacity/final_log.csv
# one fixed-clip preview (small, tracked)
cp reports/*m5_capacity* results/l1_m5_capacity/ 2>/dev/null || true
shasum -a 256 data/ckpt/l1_m5_capacity/final.pt | tee results/l1_m5_capacity/final_sha256.txt
git add results reports
git commit -m "m5 final: l1_m5_capacity 1h run (validation + quality + engine + drift)"
git push -u origin "$(git branch --show-current)"

# 2) checkpoint is too big for git -> rsync it back to the 3060 laptop
rsync -av --progress data/ckpt/l1_m5_capacity/final.pt \
  LAPTOP:~/Documents/deepseek-harness/default-workspace/gamewm/data/ckpt/l1_m5_capacity/final.pt
```

If rsync is not possible, push the checkpoint with git-lfs (optional):

```bash
brew install git-lfs && git lfs install
git lfs track "*.pt" && git add .gitattributes
git add data/ckpt/l1_m5_capacity/final.pt
git commit -m "m5 final: checkpoint (lfs)"
git push -u origin "$(git branch --show-current)"
```

**What to send:** the pushed commits (`results/` + `reports/`) are enough for me to
evaluate; the `final.pt` lets me run the full eval suite and compare directly. If a run
crashes, commit `results/<run>/log.csv` + the traceback — that is still useful data.

## 8. Time budget

| Step | Time |
|---|---|
| install + env | ~15 min |
| data/checkpoint rsync | ~10–20 min (LAN) |
| benchmark | ~10 min |
| 1-hour training run | ~60 min |
| evals + rsync back | ~15 min |
| **total** | **~1 h 50 min** |
