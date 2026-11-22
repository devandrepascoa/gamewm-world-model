# HANDOFF — EDM96 media artifacts (3 s rollouts on dashboard)

Branch: `feat/edm96` (worktree `/tmp/gw-edm96`), master docs merged. Owner of this handoff: any agent
finishing the "training runs must always produce dashboard videos" work. Do NOT touch `runs96/`,
`data/supertux_l1_96_16/`, or other agents' training jobs; several agents work concurrently on data/training.

## Goal (user requirement)
Every training run must write 3 s GT|model rollout videos + model-only videos + PNG grids to its run
directory every ≤500 steps, so the dashboard always shows them. **Correction from the user (open):**
rollouts must ALWAYS start at the START of the run/clip, not at a random/end window, and should be the
same fixed contexts across checkpoints so progress is comparable.

## What is done (verified)
1. `src/gamewm/train/edm96_train.py` (branch `feat/edm96`, commit 386f5f5):
   - New config/CLI: `media_every` (default 500), `media_horizon` (default 48 frames = 3 s @16 Hz),
     `media_contexts` (default 2).
   - Every `media_every` steps (after saving `last.pt`) writes into `<out>/samples/`:
     `compare_step<NNNNNNN>_ctx<K>_3s.mp4` (GT|model side-by-side, H.264/libx264, ffmpeg pipe),
     `long_<NNNNNNN>_ctx<K>_3s.mp4` (model-only), `step<NNNNNNN>_ctx<K>_3s_grid.png` (GT|model grid).
   - Uses upstream sampler via `gamewm.models.edm96.sample_next_frame` (3 Euler steps, uint8 feedback).
   - Dataset: reads test runs directly from `data/supertux_l1_96_16/{shards,actions,mixed}/test`.
   - Known-good: tiny smoke run produced all artifacts (verified `/tmp/edm96_media_test`); preview run
     `data/ckpt/edm96_preview` (501 steps, 0.384 s/update) produced media at step 500.
2. `src/gamewm/scripts/edm96_eval.py`: standalone evaluator (GT-action 1/3/5 s rollouts, PSNR,
   GT|model mp4, LEFT/RIGHT/JUMP/NOOP phase-correlation differential). Load-tested only.
3. `AGENTS.md` (master, commit 41682c6): added the MANDATORY dashboard-media standard:
   every run writes 3 s GT|model videos, model-only 3 s videos, PNG grids, metrics rows every ≤500
   steps; "a run without videos is a bug".
4. Preview run with artifacts: `data/ckpt/edm96_preview/samples/` (now stale w.r.t. the start-of-run fix).

## Open issue #1 (the only required code change now)
`write_media()` currently:
- `names = [test runs]; rng.shuffle(names)` — random clip order;
- `ok = [s0 ...]; s0 = int(rng.choice(ok))` — random start window (this is why videos looked like the
  END of a run).
Fix to deterministic start-of-run contexts:
- sort test runs deterministically (e.g. by name), take the first `media_contexts` runs that are
  eligible;
- for each, pick the **first** eligible start window from the beginning: lowest `s0 >= 5` with
  `not mixed[s0-5 : s0+horizon+1].any()` (equivalently `ok[0]` after scanning from 5);
- keep the same fixed contexts/noise seeds across checkpoints so videos are comparable;
- add CLI `--media-start-mode {start,random}` default `start` (keep random only for debugging);
- regenerate `data/ckpt/edm96_preview` artifacts (rerun command below) and confirm visually that frame
  0 of the GT context is the run start, not level end.
Optional: mirror the same start policy in `edm96_eval.py` (it uses `start = 8` for the first usable run;
make it first-eligible-from-start and log the chosen start in results.json).

## Open issue #2 (data, owned elsewhere — do not fix here)
`data/supertux_l1_96_16` currently has 961 runs but ~526 have video-frame/capture-tick mismatches
(ffmpeg drops). Builder has `--require-aligned` (drops unaligned runs). Rebuild command (only if nobody
else is doing it):
```
cd ~/Documents/deepseek-harness/default-workspace/gamewm
rm -rf data/supertux_l1_96_16
GAMEWM_ROOT=$PWD PYTHONPATH=/tmp/gw-edm96/src .venv/bin/python \
  /tmp/gw-edm96/supertux_bot/build96_from_runs.py --runs-root runs96 \
  --out data/supertux_l1_96_16 --require-aligned
```
Do NOT run this while a training run is reading the dataset (deleting it crashes training — that is what
killed the first preliminary run).

## Commands
Env for everything:
```
ssh laptop
cd /tmp/gw-edm96
export GAMEWM_ROOT=/home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm
export PYTHONPATH=/tmp/gw-edm96/src
R=$GAMEWM_ROOT
```
Preview run that regenerates videos (detached; use scripts/detach.sh):
```
$R/scripts/detach.sh /tmp/edm96_preview2.log  bash -lc "cd /tmp/gw-edm96 && \
  GAMEWM_ROOT=$R PYTHONPATH=/tmp/gw-edm96/src $R/.venv/bin/python -m gamewm.train.edm96_train \
  --steps 501 --media-every 500 --out $R/data/ckpt/edm96_preview --ckpt-every 500"
```
Quick media unit test (~5 s, writes to /tmp):
```
/tmp/test_media.sh   # steps 2, media every 1, horizon 16; check /tmp/edm96_media_test/samples/
```
Dashboard: already running on `:7860`; it lists `data/ckpt/<run>` dirs that have config/log/metrics and
shows `samples/*.mp4`. Verify after regenerating that `edm96_preview` shows GT|model videos.

## Definition of done for this handoff
- [ ] `write_media` uses deterministic start-of-run contexts (default), same across checkpoints.
- [ ] `edm96_eval.py` start policy matches (optional but preferred).
- [ ] Preview (and any running/final run) produces `samples/compare_*_3s.mp4`, `long_*_3s.mp4`,
  `*_grid.png` every ≤500 steps; dashboard shows them.
- [ ] Commit on `feat/edm96` (+ push); mention commit hash in AGENTS/investigations if relevant.
- [ ] Report exact artifact paths and the code diff to the delegating agent.

## Gotchas
- Don't `pkill -f <pattern>` blindly: patterns can match your own ssh command; use explicit PIDs or
  bracket patterns (`[e]dm96`).
- `sample_next_frame` expects obs shape `(B,4,3,64,96)` (add batch dim) and `act` `(B,5)`;
  a missing batch dim raises "not enough values to unpack (expected 5, got 4)".
- ffmpeg pipe expects RGB bytes, `-pix_fmt rgb24`.
- Run artifacts must be H.264 (`libx264 -pix_fmt yuv420p`) for browser playback; `mp4v` does not play.
- The 16 Hz control rate means 3 s = 48 frames, 1 s = 16 frames.
