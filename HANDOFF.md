# HANDOFF — SuperTux level-1 world model (EDM96 native track)

Last updated: 2026-11-22 21:36 UTC+0. Multiple agents work in this repo concurrently: do not
`rm -rf data/`, `runs96/`, or kill unknown processes; coordinate through the lead.

## Where things are
- Laptop repo: `~/Documents/deepseek-harness/default-workspace/gamewm` (venv `.venv/bin/python`).
- Active branch/worktree: `feat/edm96` at `/tmp/gw-edm96` (code), docs/master via `/tmp/gw-docs`.
- Dashboard: `:7860` (run dirs under `data/ckpt/<run>` with config/log/metrics + `samples/*.mp4`).
- Long jobs: always `scripts/detach.sh <log> <cmd>`; GPU only; lid-suspend masked.

## Current status (short)
1. **Native data**: original 963 level-1 runs regenerated at native 96×64 / 16 Hz via engine capture
   every 4th tick (`supertux_bot/regen_from_originals.py`), input scripts inferred from the original
   run dirs (same groups/patterns/probes/spawns/splits). 961/963 captured. **Problem:** ~526 runs have
   ffmpeg video-frame drops (frames < capture ticks) even with `-fps_mode passthrough`; engine phantom
   tick logging was fixed. Full build currently at `data/supertux_l1_96_16` (961 runs, ~1.04M frames,
   mixed ~15%). Aligned-only subset (435 runs, 308,607 frames) was built with
   `build96_from_runs.py --require-aligned`.
2. **Code (feat/edm96)**: vendored DIAMOND `5bcd159` + five-slot action adapter (5.663M base /
   5.722M with adapter), native loader (`src/gamewm/data/native96.py`), trainer
   (`src/gamewm/train/edm96_train.py`), playable demo (`src/gamewm/scripts/edm_play.py`), evaluator
   (`src/gamewm/scripts/edm96_eval.py`), tests (68 passing earlier). Probe: 0.316 s/update,
   1.04 GiB reserved. Demo: 3-step p95 49.5 ms, 4/960 misses (passes). 2-step needs idle-GPU measure.
3. **Training**: first preliminary run was killed by a concurrent dataset rebuild (deleted data under
   it); no checkpoint. A 501-step preview run now exists: `data/ckpt/edm96_preview`
   (0.384 s/update, checkpoints + media at step 500). Final full-schedule run has NOT started.
4. **Media standard**: `AGENTS.md` (master `41682c6`) now mandates every run writes 3 s GT|model
   videos, model-only 3 s videos, PNG grids, and metrics every ≤500 steps. Trainer emits these
   (`samples/compare_step*_ctx*_3s.mp4`, `long_*_3s.mp4`, `*_grid.png`) — commit `386f5f5`.
5. **Open media bug (user correction)**: rollouts must start at the START of the run/clip, not a random
   window (current code randomly picks eligible starts; videos looked like end-of-run). Fix in
   `write_media()`: deterministic sorted test runs, first eligible start `s0>=5`
   (`not mixed[s0-5:s0+horizon+1].any()`), same contexts/noise across checkpoints, add
   `--media-start-mode start|random`; mirror in `edm96_eval.py`; regenerate preview artifacts.
   Details in `docs/HANDOFF_EDM96_MEDIA.md`.
6. **Plan/review**: plan v8 is `docs/plans/2026-11-22_edm96_16hz_plan_v8.md` (native capture supersedes
   upscaling; five-slot adapter; training/player/eval contracts). A final-run plan was sent to
   gpt-6.2-sol medium; verdict may be pending — check with lead. User explicitly allowed the
   preliminary run without waiting for code review, but the final run should use reviewed code.

## What's missing before the FINAL run
1. Dataset: robust capture that cannot drop frames (engine writes raw frames directly to disk instead of
   ffmpeg pipe), recapture the ~526 misaligned runs, rebuild full dataset, re-audit (100% frame/tick
   alignment, clean intervals ≥100k, all 12 IDs ≥500, jump/reversal command-timeline events ≥5k,
   content hashes, valid_val coverage). Do not rebuild while training is reading data.
2. Media fix above (start-of-run rollouts) + validate on dashboard.
3. Run `edm96_eval` on preview/final checkpoints (1/3/5 s GT-action PSNR, GT|model, action differential).
4. Final run: full schedule 80–120k updates, ordinary 75/25 length-5/6 then 75/25 ordinary/generated-
   history after 0.8T, micro 8×4 (4×8 generated), bf16, EMA, atomic 5k checkpoints, media every 500,
   dashboard + thermal monitoring; doubles as the 6–10 h stage if extended.
5. 16 Hz action-certification bank (≥50 groups, real telemetry positive control) and matched
   GT-context control arm for the late-5 s claim.

## Key commands
```
ssh laptop
cd /tmp/gw-edm96
export GAMEWM_ROOT=/home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
export PYTHONPATH=/tmp/gw-edm96/src
R=$GAMEWM_ROOT
# rebuild aligned dataset (only when no training is reading it)
rm -rf $R/data/supertux_l1_96_16
$R/.venv/bin/python $R/../gw-edm96/supertux_bot/build96_from_runs.py --runs-root runs96 \
  --out $R/data/supertux_l1_96_16 --require-aligned   # adjust paths: script is in /tmp/gw-edm96
# preview/train run with media every 500 steps (detached)
$R/scripts/detach.sh /tmp/edm96_preview2.log bash -lc "cd /tmp/gw-edm96 && \
  GAMEWM_ROOT=$R PYTHONPATH=/tmp/gw-edm96/src $R/.venv/bin/python -m gamewm.train.edm96_train \
  --steps 501 --media-every 500 --out $R/data/ckpt/edm96_preview --ckpt-every 500"
# media smoke test (writes /tmp/edm96_media_test/samples)
/tmp/test_media.sh
# playable demo
$R/.venv/bin/python -m gamewm.scripts.edm_play --ckpt <run>/last.pt --steps 3 --scale 6
```
## Gotchas
- Never `pkill -f <pattern>` blindly (patterns match your own ssh command); use PIDs or bracket
  patterns (`[e]dm96`).
- `sample_next_frame` needs obs `(B,4,3,64,96)` and act `(B,5)`; missing batch dim raises
  "not enough values to unpack".
- Video must be H.264/libx264 + yuv420p for browser playback; 16 Hz means 3 s = 48 frames.
- `data/supertux_l1_48` is the old 48×36/20 fps dataset (baseline only); do not upscale it for training —
  user directive is native 96×64.
- Dashboard hides a run without `config.yaml`/`log.csv`/`metrics.csv`; media alone is not enough.
