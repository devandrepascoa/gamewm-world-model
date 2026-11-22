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

## 0.9 Acceptance goals — minimum, plus a stretch target

The 3060 project's three minimum goals apply to this Mac pilot too. A run is **not** evaluated
until it reports all three, even if the answers are "fails on the subset":

1. **Render properly (G1):** no checkerboard/patch-seam artefacts, no blurry mean-collapse;
   h1–h4 and 3 s rollouts should approach GT on PSNR/SSIM/**LPIPS** and moving-edge error.
2. **Action-conditioned (G2):** engine same-state bank gates — LEFT/RIGHT ≥ 80 % and
   JUMP/NOOP ≥ 80 % over **≥ 50 distinct eligible states**, with correct direction and at least
   half the engine's camera-corrected displacement; the demo must visibly obey actions.
3. **Stable rollouts (G3):** late 3 s free MSE ≤ 0.088, late 5 s MSE ≥ 20 % better than
   GT-context control, drift ≤ 1.5×, no meltdown. Reliable-horizon ladder:
   **5 s absolute minimum, 10 s actual minimum/target, 30 s ideal**
   (5 s = 25 chunks / 100 frames; 10 s = 50 chunks / 200 frames; 30 s = 150 chunks / 600 frames).

**Horizon target (why we are here):** reliable gameplay **≥ 5 s absolute minimum, ≥ 10 s actual
minimum, > 30 s ideal**. The kit's subset may be too short for full 30 s clips — then report
measured coverage/horizon and evaluate the stretch on the 3060's full data. The Mac's 3 ms/chunk
inference makes long rollouts cheap; training time and data are the limits.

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

## 2. Data — one single download link (private Cloudflare R2)

Everything the Mac needs is in **one tarball** (~297 MB): a validation-eligible subset dataset
(20 train + 12 test runs with shards/valid/actions; 5 s and 10 s Mac manifests included; the builder reports actual coverage), the required dataset metadata (`event_frames.json`, `manifest.json`,
`novelty/`), the cached engine bank, and the frozen clip manifest. The bucket is private; the
link below is a **presigned URL** (committed here at the user's request; expires
**2026-11-29** — regenerate with `rclone link r2:gamewm-mac/gamewm_mac_kit.tar --expire 168h`
and update this file + its sha256).

```bash
cd ~/IdeaProjects/gamewm-world-model   # ALWAYS extract from the repo root
curl -fL "https://4c52a530606031af4f6ca06e32ca1ec5.r2.cloudflarestorage.com/gamewm-mac/gamewm_mac_kit.tar?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=8eb3cfb62490eeb96ec6bd6e6ed2a22a%2F20261122%2Fauto%2Fs3%2Faws4_request&X-Amz-Date=20261122T144313Z&X-Amz-Expires=604800&X-Amz-SignedHeaders=host&X-Amz-Signature=c87d6556a765c37a41efb499c8900ecc029d176fc6bdf803c4b56a538e3da1d9" -o gamewm_mac_kit.tar
# integrity: sha256 must equal 34a650052851cb46b2a2a40f76f9dbd8edb19f76fd60b539273ba177b8e22f9e
shasum -a 256 gamewm_mac_kit.tar
tar -xf gamewm_mac_kit.tar             # creates ./data/ + reports/clips_val_15.json
ls data/supertux_l1_48                 # shards valid actions novelty + event_frames.json + manifest.json
```

The tar stores repo-relative `./data/...` paths — extract from the repo root and do **not**
use `tar -C ...` (that would create a doubled `data/data/...` layout). `scripts/make_mac_bundle.sh`
reproduces this kit locally (including metadata). It selects **validation-eligible runs**
(valid val/test spans >= 116 frames where possible) and writes `reports/clips_val_15_mac.json`
(15-chunk drift manifest) inside the kit; the builder prints actual train/test/val coverage and
clip count. **Report that coverage with every run** - the kit is a subset and its gate numbers
are only meaningful alongside it.

Because the kit is a subset, treat Mac training/validation as a **plumbing + throughput +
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

Measured M5 Pro (MPS) inference on 2026-11-22 with the 256/8 config, batch 1:
**forward 2.35 ms, steps=1 chunk 3.1 ms** (steps=15: 27.7 ms); batch 8: forward 8.31 ms,
steps=1 chunk 10.1 ms. That is ~60× under the 200 ms/chunk realtime budget — the Mac can serve
a playable demo comfortably, and the one-hour pilot is limited by *training* throughput, not
inference.

**Measured 384/12 training speed (2026-11-22, scratch, 33.38 M params):** `s/step` ≈ 0.08
before the aux ramp, then **~0.10–0.20 (steady ≈ 0.15)** with depth-11 aux active; 400 steps ran
clean on MPS. Rough budgets at 0.15 s/step + ~10 % eval/save overhead: **1 h ≈ 20k steps**
(4 evals, every 5k), **2 h ≈ 40k** (6 evals, every ~6.7k), **3 h ≈ 60k** (8 evals, every 7.5k).
Recompute once one real routine eval is timed (the 400-step bench skips evaluation).

**GPU utilization is already saturated (powermetrics, 2026-11-22):** during training steps the
M5 GPU reported **99.8–99.9 % active residency at 1620 MHz** (the 37–45 % samples that show up
mid-sweep are idle gaps *between* training processes, not the step itself). Do **not** chase
utilization — it is maxed. Remaining speed levers are per-step overhead (optional
`train.compile`, commit `9bdbba6`) and examples/sec; if a larger batch improves examples/sec, a
wall-clock-boxed run simply takes fewer steps for the same exposure — report **steps and
examples** (steps × batch). Keep peak LR **2e-4** for the first batch comparison.

```bash
cd ~/IdeaProjects/gamewm-world-model && source .venv/bin/activate
# 1) inference latency (verifies MPS execution) — random-init model is fine
python -m gamewm.scripts.bench_infer --batch 1
python -m gamewm.scripts.bench_infer --batch 8

# 2) steady-state TRAINING bench: production batch + short aux ramp so the depth-11
#    generated-context path is actually exercised; read s/step AFTER the ramp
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
# steady-state = mean s_per_step over /tmp/m5_bench/log.csv rows with step > 250
```

Use **measured end-to-end training wall time per step** on the real 384/12 config with the
**full depth-11 auxiliary schedule** (include batch retrieval; logged `s_per_step` excludes both)
and reserve explicit eval+save overhead. Runs are **boxed by wall-clock target `T`**, with
steps derived; if batch size changes, report both steps and examples (steps x batch).
Budget formula for a target duration `T` seconds:

```
overhead  = measured time of one routine eval (× evals) + measured checkpoint saves
            (× saves) + 120 s buffer; measure wall_s_per_step WITH the full auxiliary schedule on
steps     = floor((T - overhead) / wall_s_per_step)   # round DOWN to a multiple of EVALS
eval_every = steps // EVALS                          # EVALS = 4..8 (final step included)
```

Planned durations (the plan is not limited to one hour):

| target | evals | notes |
|---|---|---|
| **1 h** | 4 | quick capacity/throughput signal |
| **2 h** | 6 | default pilot |
| **3 h** | 8 | strongest same-day signal |
| **day-long** | every 30–60 min (~24–48) | pin best/last, resume-safe; run when a recipe looks promising |

For day-long/resumed runs, keep the **same effective `steps` and `eval_every`** (the cosine
schedule is tied to `steps`; changing it mid-run changes the LR trajectory). The Mac is expected
to be fast (3.1 ms one-step chunk on 256/8), so 2–3 h may reach tens of thousands of steps. Do
not shorten the run just because a smaller model "looked fine" after an hour; report the target
duration actually achieved.

## 3.5 Smoke-test the validation path on the Mac before going offline

Do this **once** on the extracted kit, on the Mac, before starting the timed run:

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

# gate-suite plumbing on the kit (report coverage; expect weak numbers on the subset)
python -m gamewm.scripts.quality_eval --ckpt /tmp/m5_smoke/final.pt --chunks 5 --limit 2 \
  --out /tmp/m5_smoke_quality.json
python -m gamewm.scripts.engine_bank score --bank data/engine_bank/l1_branch_bank.npz \
  --ckpt /tmp/m5_smoke/final.pt --out /tmp/m5_smoke_engine.md
python -m gamewm.scripts.rollout_eval --ckpt /tmp/m5_smoke/final.pt --split val --chunks 15 \
  --clips-file reports/clips_val_15_mac.json --out /tmp/m5_smoke_drift.json
```

The frozen manifest uses portable path resolution (absolute Linux paths are rebased onto the
local `data/` root or matched by shard filename), noise for quality/rollout comparisons is
CPU-generated and moved to the device so CUDA and MPS see identical draws, and LPIPS/SSIM
now use the correct value ranges. If the smoke test passes, the Mac can run offline.

## 3.7 Throughput sweep before the timed run (batch x workers)

The m5 configs are now **116-frame / depth-24 (5 s objective)**, so throughput differs from
the earlier 64-frame measurement. Find the best **examples/sec** first (~10 min):

```bash
for b in 8 16 24; do
  for w in 2 4; do
    python - <<PY
import yaml
c = yaml.safe_load(open("configs/m5_capacity_384.yaml"))
c["train"].update(steps=150, batch_size=$b, out="/tmp/sweep_${b}_${w}")
c["train"]["sched_sampling"].update(start=20, ramp_steps=20)
c["data"].update(workers=$w, preload=False)
yaml.safe_dump(c, open("/tmp/sweep_${b}_${w}.yaml", "w"), sort_keys=False)
PY
    python -m gamewm.train --config /tmp/sweep_${b}_${w}.yaml --steps 150 \
      --eval-every 100000 --ckpt-every 100000 --workers $w
  done
done
# rank by synchronized WALL-CLOCK examples/sec including batch retrieval, not s/step alone
```

Rules (codex-reviewed):
- keep **peak LR 2e-4 for the first batch comparison**; no LR scaling until a batch is chosen
- keep **`preload: false`** on macOS; 2 workers baseline, try 4 only if loader-bound
- `s_per_step` excludes loader wait, so **rank by wall-clock examples/sec after warmup**; use the
  150-step sweep to shortlist, then rerun the winners long enough to sample the depth-24
  distribution and complete one full eval + save before deciding
- at the depth-24 cap the mix averages ~**4.56 extra prefix forwards per update** before aux
  supervision, so **recompute the 1-3 h step budgets from the winning depth-24 measurement**
- verify real GPU busyness with `sudo powermetrics --samplers gpu_power -i 1000` (or Activity
  Monitor GPU history) during the actual timed run
- keep `train.compile` **off**: the wrapper changes state-dict keys (`_orig_mod.*`) and breaks
  eager checkpoint/EMA interop; only an in-place `model.compile()` with eager-owned
  weights/EMA/serialization would be acceptable later
- patch4 starts at **batch 4** and is benchmarked separately

Report the chosen batch/workers and wall-clock examples/sec with the results.

## 4. The 1–3 hour training run (primary Mac deliverable; scales to day-long runs)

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
- Validation: **4–8 evenly spaced evals including the final step** (default 4 for 1 h,
  6–8 for 2–3 h; `eval_every = steps // EVALS`), saving `last.pt`/`ema.pt`; final `final.pt`
  (checkpoints are resume-safe: a day-long run can be continued with `--resume`)

Command (after setting `train.steps` and `eval_every`):

```bash
cd ~/IdeaProjects/gamewm-world-model && source .venv/bin/activate
python -m gamewm.train \
  --config configs/m5_capacity_384.yaml --eval-every <computed> --ckpt-every 1000 --workers 2
# resume an interrupted / extended run:
# python -m gamewm.train --config configs/m5_capacity_384.yaml --resume --workers 2
```

Because MPS inference is ~3 ms/chunk, this pilot is also the first real check that a playable
realtime demo will fit the 200 ms/chunk budget on the Mac.

### Fair/fast comparison run (64-frame / depth-11 recipe)

`configs/m5_capacity_384_cmp64.yaml` replicates the RTX 3060 clean-60k recipe (window_extra 44,
aux depth 11, context noise 0.3 / stale 0.1, lr 2e-4 cosine, batch 8) on the Mac subset, with
MPS-safe settings (`fp16: false`, `workers: 2`, `preload: false`), 50k steps for a ~2 h budget,
eval every 2500, media every 1500, auto-commit + per-eval push on. Use it to get an
apples-to-apples short-horizon number against `l1_clean60k`; the 116-frame/depth-24 run remains
the long-horizon candidate.

### Win attempt from scratch (batch-16, clean-60k recipe)

`configs/m5_win_b16_64f.yaml`: same 256x8x4 model and 64-frame/depth-11 recipe as
`l1_clean60k`, but **batch 16** with lr scaled to 2.8e-4 for 45k steps (~2-2.5 h on M5;
720k window samples vs the 3060's 480k at 60k x batch 8). Goal: match/beat the 3060 short-horizon
numbers (val PSNR 24.8, quality render 27.2) plus its h20 16.56 with a fresh model. Timed run:
eval every 2500, media 1500, auto-commit on, push only at the final step.

### Results branch (do this before launching / committing)

Create the experiment branch first so every partial commit lands on it, never on `master`:

```bash
cd ~/IdeaProjects/gamewm-world-model
git checkout -b "m5/$(date +%Y%m%d)"
```

Push it once with the first commit (`git push -u origin "$(git branch --show-current)"`).

### Deliverable checklist

```bash
# G1 render: quality + 1/3/5 s stability
python -m gamewm.scripts.quality_eval --ckpt data/ckpt/l1_m5_capacity/final.pt \
  --chunks 25 --limit 6 --out reports/quality_m5_capacity.json

# G2 action control: same-state bank (LEFT/RIGHT + JUMP/NOOP + displacement)
python -m gamewm.scripts.engine_bank score \
  --bank data/engine_bank/l1_branch_bank.npz \
  --ckpt data/ckpt/l1_m5_capacity/final.pt --out reports/engine_m5_capacity.md

# G3 stability: 15-chunk (3 s) drift on the kit's Mac manifest
python -m gamewm.scripts.rollout_eval --ckpt data/ckpt/l1_m5_capacity/final.pt \
  --split val --chunks 15 --clips-file reports/clips_val_15_mac.json \
  --out reports/rollout_m5_capacity_val15.json

# HORIZON actual-minimum: 10 s (50 chunks) on the 216-frame Mac manifest
python -m gamewm.scripts.rollout_eval --ckpt data/ckpt/l1_m5_capacity/final.pt \
  --split val --chunks 50 --clips-file reports/clips_val_50_mac.json \
  --out reports/rollout_m5_capacity_10s.json

# HORIZON ideal: 30 s (150 chunks, need=616). The kit has ZERO 616-frame valid spans, so this
# is UNEVALUATED on the Mac — run it on the 3060 with the full dataset. Do not use `|| true`:
# a real eval error must fail the deliverable.

# realtime claim for THIS architecture (256/8 timing does not transfer to 384/12)
python -m gamewm.scripts.bench_infer --ckpt data/ckpt/l1_m5_capacity/final.pt --batch 1
```

Report G1/G2/G3 explicitly (numbers + kit coverage) and the longest coherent horizon measured
(5 s absolute minimum, 10 s actual minimum, 30 s ideal).
If seams remain the main visual defect after the 384/12 run, the next step is **4x4 patches**,
not a jump to 512-wide.

Send back `reports/*m5*` and `results/` via git; optionally upload the final weights to R2 (`rclone copy data/ckpt/l1_m5_capacity/final.pt r2:gamewm-mac/mac_results/`) and note it in the commit (no rsync to
the 3060 laptop under the same paths; the final commit must use the SAME canonical block above).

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

**Post-training evaluator reports are not auto-committed:** quality/engine/rollout reports
created *after* the trainer's final publish must be committed separately, e.g.
`git add reports results && git commit -m "m5 gates: <run>"`.

Push cadence: `auto_commit_push_every: true` pushes after **every eval commit** (partials
visible on GitHub immediately); `auto_commit_push: true` alone pushes only at the final
milestone. Base m5 configs enable both; a failed push is nonfatal and reported as
`committed locally, push pending`.

**Automatic commits (macOS only — the trainer refuses on other platforms):** when `train.auto_commit: true` (default in
`configs/m5_capacity_384*.yaml`), the trainer itself commits `results/<run>/` (metrics, log,
config, runtime, env, source sha, step) plus `reports/` after every eval and at the end, on an
`m5/<date>` branch, and pushes it. No watcher needed; no manual copy commands.

Use a dedicated experiment branch so main history stays clean:

```bash
cd ~/gamewm
git checkout -b "m5/$(date +%Y%m%d)"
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
  --split val --chunks 15 --clips-file reports/clips_val_15_mac.json \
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
| download kit (109 MB, R2) | ~1–2 min |
| benchmark | ~5–10 min |
| 1-hour training run | ~60 min |
| evals + commit/R2 upload | ~10–15 min |
| **total** | **~1 h 50 min** |
