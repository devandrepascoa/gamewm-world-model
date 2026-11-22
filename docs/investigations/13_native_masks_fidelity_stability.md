# 13 — Native 96×64 masks, dataset rebuild, replay fidelity, stability measurement (2026-11-22)

Status: corrected + measured. Supersedes the "valid/valid_val all-true" state in the 21:27 build.

## 1. Sol review BLOCKED the 80k launch at `77505ec` (standing gpt-6.2-sol-medium session)

Three required-edit groups: (1) dataset/audit (validity masks, val isolation, replay fidelity,
incomplete intervals); (2) resume safety (bind real content incl. `valid_val`, gen depth,
precision; resume parity); (3) qualification preflight (numbered slot fixture, frozen validation
selection + test-only cohort, render tolerances/noise/MSE units, paired free/reset scoring on
frames 33–48 and 65–80, separate preview cohort).

Verdict: 80k pilot blocked; certified action bank + warmed live-demo latency block the ≥6–10 h
run; matched GT-context arm may follow the pilot; late-5 s gain gate stays PENDING.

Sol's own probe printed `0` clean windows for every horizon, but that was a probe bug: it tested
`invalid_count == L` (all frames invalid) instead of `== 0`. Corrected counts (valid & unmixed,
L = horizon + 4): train windows 69,838 (1 s) / 31,479 (3 s) / 20,927 (5 s) / 7,589 (30 s);
test 18,229 / 9,368 / 6,404 / 2,358.

## 2. The mask bug was real (and fatal to validation)

`build96_from_runs.py` looked validity up by **bare** run name (`run_000`) while the manifests use
full level names (`runs_l1_run_000`); every lookup missed and `map_mask()` fell back to all-True.
A second, order-dependent `setdefault` over an unordered `iterdir()` also let the `val` masks win.
Net effect: `valid` and `valid_val` were both 1.0 — no frame validity and **zero** validation
isolation (validation windows were training windows).

Fix (commit `9439fe0`): masks loaded per directory (`train`/`test` → `valid`, `val` →
`valid_val`), lookups by full name, `map_mask()` returns `None` on a miss and the run is
**rejected** (fail closed), intervals missing any of the 4 logged ticks are flagged mixed (they
were silently clean), test runs get an explicit empty `valid_val`.

Rebuilt dataset `data/supertux_l1_96_16` (audit `reports/dataset96_native_audit.{json,md}`):

| metric | value |
|---|---|
| runs | 958 (train 849 / test 109), 5 skipped with reasons (3 lacked original masks) |
| frames | 1,032,809 |
| train valid | 83.7% (was 100%) · val overlap **0** (490/849 runs carry val blocks) |
| clean train intervals | 668,675 (mixed 18.0%) |
| pools L5/6/7 | 310,150 / 249,143 / 196,724 |
| pool jump/rev windows | 46,367/5,376 · 51,448/5,502 · 55,824/5,372 |
| audit gate | all 9 true, `launch_blocked=False` (added `val_isolation_ok`, `valid_fraction_sane`) |

## 3. Replay fidelity: the re-simulation DIVERGES from the originals

The 96×64 data is a **bot re-simulation** (same groups/names/splits, inferred session args), not a
re-render of the 48×36 trajectories. Measured against the original `runs_*/<run>/actions.csv`:

- 8/8 sampled runs mismatch: 4–39 mask changes in the first 600 ticks, telemetry max |Δ| of
  345–1320 px, 8–25 `on_ground` flips. First divergence ~tick 133 for `run_002`.
- Arg search over explore ∈ {0, 0.15, 0.4} × seed ∈ {0, 1002, 2002, 3002, 5002}: **no config
  reproduces the original** (explore 0.15/0.4 diverge by tick <10; explore 0 matches longest,
  first diff tick 133). The original bot parameters are unrecoverable from `bot.log`.
- The vendored engine has **no** `--script-file`/mask-injection support (grep finds nothing), so
  `supertux_bot/replay_96_16.py` never actually replayed masks — it silently re-ran the bot.

Consequence: "regenerated from the ORIGINAL 963 runs" is only true at the level of
groups/level/spawn intent, **not trajectory**. Exact equivalence requires patching the engine to
inject the recorded per-tick masks and re-capturing (decision pending with the user).

## 4. Resume safety now binds content, not just inventory

Commit `9439fe0`: every checkpoint stores a sha256 over **every** dataset array (shards, actions,
states, valid, `valid_val`, mixed; cached per process on the manifest stat) plus generated-history
depth (`gen_k_min/max`) and `amp`. `--resume` refuses on any change; budget extension is the
explicit `--allow-config-change`.

## 5. Free/reset stability measurement (commit `87268f2`)

`edm96_eval.py --stability` runs paired rollouts over the same GT actions: one free, one with the
history replaced by GROUND-TRUTH at i=32 and i=64 (relative to rollout start — the first version
used absolute frame indices, never fired, and reported ratio 1.0). Bands: 0–16, 16–48, 48–80,
33–48, 65–80; reports MSE per arm and `free/reset` (gate ≤ 1.5).

On `data/ckpt/edm96_prelim/last.pt` (step 2000, 3 windows, 3 Euler steps):

| band | free MSE | reset MSE | free/reset |
|---|---|---|---|
| 0–16 | 0.157 | 0.157 | 1.00 |
| 16–48 | 0.290 | 0.194 | 1.50 |
| 48–80 | 0.355 | 0.194 | 1.83 |
| 33–48 | 0.329 | 0.142 | 2.32 |
| 65–80 | 0.357 | 0.139 | 2.56 |

Reading: re-grounding recovers most late error (drift, not collapse). The ≤1.5 gate is NOT met at
2k steps (expected); late-3 s target is MSE ≤ 0.088 (currently 0.329).

## 6. Preliminary run (restarted on the corrected dataset)

`--steps 20000 --gen-frac 0.25` (boundary 16k), `data/ckpt/edm96_prelim`, log
`/tmp/edm96_prelim3.log`; pools `{5: 310150, 6: 249143, 7: 196724}` valid 0.837. Loss 1.520 →
0.061 by step 3300 at ~0.30–0.45 s/step. Media verified 48 frames / 3.0 s; dashboard :7860 → 200.

## Open items

1. Replay fidelity decision: accept + relabel, or patch the engine for mask-injection replay and
   re-capture (blocking sol's dataset sign-off).
2. Preflight: numbered frame/action fixture through train/eval/player; frozen validation
   selection + test-only cohort document; preview cohort (media currently draws test runs);
   resume parity across the 0.8 boundary; thermal soak; warmed player latency.
3. Certified native 16 Hz action bank + gate (≥50 groups) — blocks the action claim and the
   ≥6–10 h long run.
4. Matched GT-context control arm (late-5 s gain gate stays PENDING).
