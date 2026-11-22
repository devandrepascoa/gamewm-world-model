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

## 2. Data + checkpoints to copy from the 3060 laptop (one-time, ~7.5 GB)

Run **on the Mac** (same LAN as the laptop; replace `LAPTOP` with its local IP):

```bash
cd ~/gamewm
mkdir -p data/ckpt reports
rsync -av --progress LAPTOP:~/Documents/deepseek-harness/default-workspace/gamewm/data/supertux_l1_48 ./data/
rsync -av --progress LAPTOP:~/Documents/deepseek-harness/default-workspace/gamewm/data/engine_bank ./data/
# pinned 30k EMA checkpoint (~165 MB) + config
rsync -av --progress LAPTOP:~/Documents/deepseek-harness/default-workspace/gamewm/data/ckpt/l1_clean60k_keep30k ./data/ckpt/
rsync -av --progress LAPTOP:~/Documents/deepseek-harness/default-workspace/gamewm/reports/clips_val_15.json ./reports/
```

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
# 1) inference bench: batch 8 vs 16, fp16 on MPS is unreliable -> fp32
python -m gamewm.scripts.bench_infer --ckpt data/ckpt/l1_clean60k_keep30k/ckpt_030000.pt --batch 8
python -m gamewm.scripts.bench_infer --ckpt data/ckpt/l1_clean60k_keep30k/ckpt_030000.pt --batch 16

# 2) training-step bench: 200 steps, measure s/step from log.csv
MPS_FALLBACK=1 PYTORCH_ENABLE_MPS_FALLBACK=1 \
python -m gamewm.train --config configs/m5_capacity_384.yaml --steps 200 \
  --eval-every 100000 --ckpt-every 100000 --workers 2
```

Take `s_per_step` from `data/ckpt/l1_m5_capacity/metrics.csv` (or the printed
`xxx s/step`). Then pick the step count for the 1-hour run:

```
steps ≈ (3600 − 600 eval/overhead) / s_per_step
```

Example: `s/step = 0.18` → ~16,000 steps; `0.30` → ~10,000; `0.45` → ~6,600.
Set `train.steps` in the config to the computed value (round down), and keep
`eval_every ≈ steps / 8` so you get ~8 validation points.

---

## 4. The 1-hour training run (primary Mac deliverable)

**Experiment name:** `l1_m5_capacity` (config `configs/m5_capacity_384.yaml`).

- Architecture: **dim 384 / depth 12 / heads 6**, patch 6×6 (capacity test, same seams)
- Data: 64-frame windows, C=16, T=4, depth-11 generated-context aux, mirror 0.5,
  edge loss 0.10, action dropout 0.10, t=1 25 % (identical recipe to the 3060 clean run)
- Warm start: pinned **30k EMA** (`data/ckpt/l1_clean60k_keep30k/ema_030000.pt`)
- Optimizer: fresh, peak LR **5e-5**, warmup 500, cosine over the measured budget
- Batch: 8 (or 16 if the bench shows ≥1.5× examples/sec at batch 16)
- MPS settings: `fp16: false`, `workers: 4`, `preload: true`, `seed: 0`
- Validation: `eval_every = steps/8`, saving `last.pt`/`ema.pt`; final `final.pt`

Command (after setting `train.steps`):

```bash
cd ~/gamewm && source .venv/bin/activate
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m gamewm.train \
  --config configs/m5_capacity_384.yaml --eval-every <computed> --ckpt-every 1000 --workers 4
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

`configs/m5_patch4.yaml`: **dim 256 / depth 8 / patch 4×4** (540 tokens vs 240), warm start
from the same 30k EMA, 1 h budget, same validation/deliverables renamed
`l1_m5_patch4`. Purpose: test whether smaller patches cut 6×6 seams. Gate: moving-edge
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

`data/` is git-ignored; **`reports/` and `results/` are tracked**, so this is how the 3060
side sees your progress.

**One-time git setup on the Mac**

```bash
cd ~/gamewm
git config user.name "devandrepascoa"
git config user.email "devandrepascoa@users.noreply.github.com"
gh auth login          # or: git remote set-url origin https://<PAT>@github.com/devandrepascoa/gamewm-world-model.git
```

**After every validation point (partial results)**

```bash
cd ~/gamewm
mkdir -p results/l1_m5_capacity
cp data/ckpt/l1_m5_capacity/metrics.csv results/l1_m5_capacity/metrics.csv
cp data/ckpt/l1_m5_capacity/log.csv     results/l1_m5_capacity/log.csv
git add results reports
git commit -m "m5 partial: l1_m5_capacity step $(tail -1 results/l1_m5_capacity/metrics.csv | cut -d, -f1)"
git push origin master
```

Do this **every ~15 min** while the 1-hour run is going (or after each eval). Partial
commits are expected — they let me compare your curve live with the 3060 clean run.

**At the end of the run (final results)**

```bash
cd ~/gamewm
# 1) commit all small artifacts
python -m gamewm.scripts.quality_eval --ckpt data/ckpt/l1_m5_capacity/final.pt \
  --chunks 25 --limit 12 --out reports/quality_m5_capacity.json
python -m gamewm.scripts.engine_bank score --bank data/engine_bank/l1_branch_bank.npz \
  --ckpt data/ckpt/l1_m5_capacity/final.pt --out reports/engine_m5_capacity.md
python -m gamewm.scripts.rollout_eval --ckpt data/ckpt/l1_m5_capacity/final.pt \
  --split val --chunks 15 --clips-file reports/clips_val_15.json \
  --out reports/rollout_m5_capacity_val15.json
cp data/ckpt/l1_m5_capacity/metrics.csv results/l1_m5_capacity/final_metrics.csv
cp data/ckpt/l1_m5_capacity/log.csv     results/l1_m5_capacity/final_log.csv
git add results reports
git commit -m "m5 final: l1_m5_capacity 1h run (validation + quality + engine + drift)"
git push origin master

# 2) checkpoint is too big for git -> rsync it back to the 3060 laptop
rsync -av --progress data/ckpt/l1_m5_capacity/final.pt \
  LAPTOP:~/Documents/deepseek-harness/default-workspace/gamewm/data/ckpt/l1_m5_capacity/final.pt
```

If rsync is not possible, install git-lfs and push the checkpoint (optional):

```bash
brew install git-lfs && git lfs install
git lfs track "*.pt" && git add .gitattributes
git add data/ckpt/l1_m5_capacity/final.pt
git commit -m "m5 final: checkpoint (lfs)" && git push origin master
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
