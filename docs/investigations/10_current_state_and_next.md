# 10 — Current state and exact next actions

Last updated 2026-11-22 ~17:15 (Europe/Lisbon). Update this file whenever state changes.

## What is running

- **Aligned v10 bank rebuild** (main worktree temporarily on branch `bank-build` at commit
  `c3ed33c`): `scripts/build_banks_final.sh` detached, log `/tmp/build_banks_final.log`. Builds
  58-state train bank → audit → 60-state fresh bank → audit into
  `data/engine_bank/l1_branch_bank_v10*.npz` / `*_fresh_v10*.npz`.
- GPU: idle (pilots finished). Thermal: firmware fans, 90 W limit, gaming profile.

## What is done

- long-horizon pilot `l1_long5s60k` finished (15k): val 24.51, h1–h4 27.23/25.38/23.95/22.73,
  roll5 h4 24.62, h20 16.53. It is the staged action base.
- `fix/trainer-eval` merged to master (eval reproducibility, CSV minimal, per-horizon metrics,
  final-only test, RNG isolation, ckpt rotation, idle bounds, render manifest).
- `fix/bank-scorer` has: round-7/8 gate work, matched-pair loader, builder fork-pause onset fix
  (`c3ed33c`). **Not yet approved/merged.**
- Demo input fix `fix/play-input` in progress (subagent; latch semantics + tests).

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
