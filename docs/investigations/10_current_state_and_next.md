# 10 — Current state and exact next actions

Last updated 2026-11-29 (Europe/Lisbon). [goal v8](../goals/2026-11-29_08_residual-world.md) is active. Entries below through the v7 status are historical.

## What is running

- **EDM U-Net long continuation** (`data/ckpt/edm_unet_pilot`, branch `feat/edm-unet` code in
  `/tmp/gw-edm`, run with `GAMEWM_SRC`): 24k -> 144k steps (~80 min at 0.037 s/step), microbatch
  32, EDM U-Net 48x36 + 4-frame history + bank-mixed batches; checkpoint eval every 10k writes
  1 s clips, 3 s `long_*` rollouts, PNG grids, one-step/rollout PSNR into `metrics.csv`, and
  `action_diff.json`; H.264 videos so the dashboard can play them.
- GPU: ~30% util, ~315 MiB, thermal firmware fans / 90 W.

## What is done

- long-horizon pilot `l1_long5s60k` finished (15k): val 24.51, h1–h4 27.23/25.38/23.95/22.73,
  roll5 h4 24.62, h20 16.53. It is the staged action base.
- `fix/trainer-eval` merged to master (eval reproducibility, CSV minimal, per-horizon metrics,
  final-only test, RNG isolation, ckpt rotation, idle bounds, render manifest).
- `fix/bank-scorer` has: round-7/8 gate work, matched-pair loader, builder fork-pause onset fix
  (`c3ed33c`). **Not yet approved/merged.**
- Demo input fix `fix/play-input` in progress (subagent; latch semantics + tests).

## Active goal (binding)

`docs/goals/2026-11-22_04_action-first-gating.md`: jump + walking must visibly work and the
certified action gate must pass **before** the mandatory 6–10 h run. The gate's real positive
control currently fails on new real footage (LR 12%, JUMP 10%), so certification is blocked until
the tracker is fixed; pilot training can proceed meanwhile (only the long run is gated).

## Blocked / in review (sol medium)

`fix/bank-scorer` tip `c3ed33c` was BLOCKED with:
1. Gate: failed real positive control rewrites JSON/MD but leaves the previous manifest (stale
   evidence); median-ratio CI drops zero ratios and bootstraps a mean (e.g. [0,0,1] → median 0,
   CI [1,1]); sub-floor direction still emits EVALUATED with pass=false (status rule); legacy
   scorer JSON still emits `gate_status`/`decision.pass`.
2. Loader: audit writes `<bank>.npz.frozen.json` while loader checks `<bank>.frozen.json` → bad SHA
   accepted; `sample_matched(2)` resets the pair cycle every call → always LEFT/RIGHT offset 0,
   never JUMP/NOOP; needs persistent pair-type state.
3. Builder: accepted skew (LEFT at 22 vs RIGHT/JUMP/NOOP at 20) and took context through LEFT frame
   21; needs exact common pre-fork context and verified fork state agreement (x/y/vx/on_ground),
   not just prefix tolerance.
Round-9 (bank-fixer) is fixing these; then sol re-review and merge.

## Exact next actions (ordered)

1. Confirm bank build completed (`BANK_BUILD_DONE` in `/tmp/build_banks_final.log`); check
   `audit_eligible` and distinct counts for both banks; validate stored onsets are all equal and
   context pre-fork for a sample of states.
2. Merge bank-fixer round-9 after sol approval; ensure master and the build branch point at the
   approved commit; return the shared worktree to master.
3. Run certified baseline on the 60k EMA (`action_gate_v2`):
   `python -m gamewm.scripts.action_gate_v2 --bank data/engine_bank/l1_branch_bank_v10_distinct.npz --train-bank ... --ckpt data/ckpt/l1_clean60k/final.pt --steps 1 --out reports/gate_60k_dev.json --counterfactual`
   at 1 and 4 steps; record LEFT/RIGHT separately, per-direction ratios, coverage, tracking fails.
4. Launch the visible-walking pilot (both arms) from `l1_long5s60k/final.pt` with
   `configs/l1_act5s_gen_v2.yaml` / `ctl_v2`, detached, 15k steps; eval every 1.5k.
5. Assess first success = visible directional motion in the counterfactual/demo; then certified
   gates (≥80% joint, each direction ≥50% displacement, JUMP/NOOP). If still flat: displacement
   loss / centered embedding gain (plan Step 2), re-pilot.
6. When jump+walking visibly work and render/stability guardrails hold → **mandatory 6–10 h run**
   (hard-gated launch; no fallback), then multi-day if slope positive.
7. Keep this folder updated after every significant result/decision (AGENTS.md rule).

## Useful commands

```bash
ssh laptop
cd ~/Documents/deepseek-harness/default-workspace/gamewm
tail -f /tmp/build_banks_final.log
scripts/detach.sh /tmp/<name>.log .venv/bin/python -m gamewm.train --config configs/<cfg>.yaml
python -m gamewm.scripts.action_gate_v2 --help
python -m gamewm.scripts.quality_eval --ckpt <ck> --chunks 25 --limit 12 \
  --render-clips-file reports/clips_short_12.json --out reports/<name>.json
python -m gamewm.scripts.rollout_eval --ckpt <ck> --split val --chunks 25 \
  --clips-file reports/clips_val_25.json --out reports/<name>.json
```

CPU tests: `GAMEWM_ALLOW_CPU=1 PYTHONPATH=src .venv/bin/python -m pytest tests/ -q`.

## 2026-11-29 — latent96 status

Goal v7 implementation is present in the new `latent96_*` modules. Real dataset alignment and synthetic media encoding passed. The local environment lacks CUDA device access, the laptop hostname did not resolve, and the standing Codex review could not initialize on the read-only filesystem. The next experiment step is standing review followed by tokenizer GPU training, the 20-update smoke, and a timing-based production step count within one nine-hour run. See [design and launch](../latent96_design.md).

## 2026-11-29 — v8 architecture proposal

The user reported the v7 run at roughly 7k updates and requested a fresh 48–72 h quality campaign. The v8 proposal is recorded. Its implementation and laptop profiling are pending. Before a v8 production job, verify eligible six- and seven-frame pools, RGB8 round trips, action alignment, fused SDPA, worst-case late-mixture memory, thermal steady-state throughput, dashboard media and batch-one latency. The v7 job state beyond the supplied snapshot has not been checked.

## 2026-11-29 — active v9

Use [goal v9](../goals/2026-11-29_09_vae-latent-world.md) and the [run note](../vae96_design.md). The existing codec run finished and exported `data/ckpt/vae96/codec.pt`. Its held-out 29.80 dB pooled and 29.77 dB frame-five reconstruction allows a dynamics plumbing smoke but misses the 35 dB production gate. Both v9 Python modules import and the synthetic CPU entry-point smoke passes, including recovery of a missing final report. No model training was started by the agent.

## 2026-11-29 — active v10

The selected step-128,000 codec passes the new 30.0 dB production gate on both export scores. The launcher admits the real export and rejects low, non-finite and smoke variants. At 0.313 s/update, 44 h with the one-hour reserve and 5% margin allows 469,840 updates. The measured batch-one p95 remains above the 16 Hz target. No training was launched by the agent.

## 2026-11-29 — v10 operations update

The occupied-run logging path is protected, and CPU smoke and legacy-checkpoint continuation passed with the added timing schema and window prefetch. The production process was left running. Resume only after a checkpoint and the current process has exited. Compare the first full timed block's host staging, active wall time and cooldown before changing thermal settings.

## 2026-11-29 — active v11

The evaluator implements the codec-relative gates from [goal v11](../goals/2026-11-29_11_codec-relative-evaluation.md). Restart from the next saved checkpoint to collect the first report under the new protocol. Older raw records remain available. No production process was stopped or launched by the agent.

## 2026-11-29 — active v12

The production process keeps its loaded v11 behavior until restart. The current source retains NVIDIA telemetry but removes sleeps and stops based on temperature. Resume preserves the recorded deadline and step count. Use the next full report's `wall_with_reporting_s_per_update` to capture the first on-device unpaced result, and measure late self-forcing separately before sizing another campaign.

The VAE media path now writes the entire five-context EDM dashboard set. An existing process continues to use its loaded writer. The expanded set appears at the first scheduled report after restart. The quantitative rollout and its metrics retain their original inputs.

## 2026-11-29 — active v13

The running process is unaffected by the worktree change. Resume the existing run after its operator stops it at a checkpoint. The resumed trainer preserves saved step, deadline, optimizer and EMA, with four new conditioner columns and corresponding moments padded with zeros. Check two full report intervals for measured throughput. Use the feedback ablation and stop thresholds in [goal v13](../goals/2026-11-29_13_two-target-feedback.md). No production job was started or stopped for this change.

## 2026-11-29 — active v14

The VAE player is available at the one-evaluation default with the seven-call baseline selectable. Batch-one player memory was 408 MiB reserved by PyTorch and 552 MiB in the NVIDIA process list. The trainer kept running. The fixed replay and short same-state pan check cover one checkpoint and one held-out scene. They do not certify the full action and release suite.

## 2026-11-29 — active v15

New reports use one-call deployment for primary rollout scores, gates and dashboard media. Existing CSV columns keep their Heun values for continuity. The live process retains its imported v13 evaluator. Its next operator-managed restart picks up v15 reporting without a model or optimizer migration. See [the replay audit](../vae96_design.md#deployment-aligned-rollout-evaluation).
