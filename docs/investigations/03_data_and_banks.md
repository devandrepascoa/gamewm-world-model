# 03 — Data, engine bank, and the bank-production bugs

## Dataset

- SuperTux level `welcome_antarctica`, captured with the vendored engine + `supertux_bot`.
- 48×36 RGB, 20 fps, 6-bit action masks. Shards in `data/supertux_l1_48/shards`, actions in
  `data/supertux_l1_48/actions`, holdout masks in `data/supertux_l1_48/valid`, level-run metadata in
  `data/supertux_l1_48/event_frames.json`, novelty in `data/supertux_l1_48/novelty`.
- Splits are per-run (train/val/test), with validation-eligible windows held out; never train on
  val/test masks.
- Removed from the repo early: a stale Minecraft/MineRL template (README, `data/download.py`,
  `data/preprocess.py`, `configs/base32.yaml`, legacy shard dirs). The repo is SuperTux-only.

## Why the engine bank exists

Action-conditioning cannot be measured from real data alone (no counterfactuals). The bank forks
the SAME engine state into LEFT / RIGHT / JUMP / NOOP branches and caches the frames:

- pick a prefix (prefix length P, `prefix_dir=right`), replay it to a settled state,
- fork into four 60-frame constant-action branches,
- store context (last 16 frames), the four branch videos, telemetry and ground-truth displacement
  (`gt_dx_left/right`, `gt_jump`, `gt_noop`).

### The bugs that made the old bank unusable

1. **All branches sliced at LEFT's onset.** The old builder found the LEFT and JUMP transitions but
   sliced RIGHT/JUMP/NOOP at LEFT's onset → misaligned clips. This is almost certainly why the
   model never learned LEFT/RIGHT: the branch video used to teach "RIGHT" did not start at the
   fork. Real LEFT footage in the old bank even measures ~0 displacement.
2. **Duplicate states.** 58 states but only ~19 visually distinct (near-static/duplicate prefixes);
   pipeline treated them as independent rows, inflating accuracy and making train/confirmation
   overlap likely.
3. **No group/audit metadata** (`audit_group`), so certification/confirmation rules could not be
   enforced; train/holdout split by row index leaked duplicates.
4. **Prefix mask collision.** The prefix uses RIGHT (mask 2) to walk through the level, so the
   RIGHT branch has no detectable onset (mask 2 before and after fork). The fixed builder first
   rejected **every state** ("no states built") for this reason.
5. **Skew tolerance accepted misalignment.** After a fork-pause-based onset fix, a 2-frame skew
   tolerance could accept LEFT at 22 while RIGHT/JUMP/NOOP were at 20, with context taken through
   LEFT frame 21 → "same state" not actually same. This is still being tightened (require an exact
   common pre-fork context and fork state agreement).

### Fixed design: scripted fork with a NOOP pause

- Script: prefix frames with RIGHT mask, then a ~20-tick **NOOP pause**, then K=60 frames of the
  branch mask. The pause is the fork marker: all four branches are NOOP/aligned there.
- Onset detection anchors on the **end of the last all-branch mask-0 run** and takes each branch's
  onset as the first frame with its own mask at/after that fork. Verified on a real capture:
  left/right/jump/noop onsets all = 20, full-window mask checks pass.
- Build stores per-branch onsets (`branch_onset_left/right/jump/noop`), context from frames before
  the fork, and per-branch branch frames; rejects missing/NaN telemetry, short captures,
  mask mismatches and (after the pending fix) any skew without a verified common fork state.

## Audit (`bank_audit`)

- Deduplicates by settled engine state + 8×8 visual signature; writes `*_distinct.npz` with
  `audit_group` (group ids per filtered row) and `audit_group_source` provenance.
- Exit codes: `0` ok, `2` insufficient distinct states (<50), other = crash; pipelines must
  propagate these (previously swallowed).
- Writes a SHA-bound manifest; the loader/gate must verify the actual sidecar path
  (`<bank>.npz.frozen.json` — pending fix: the loader currently checks `<bank>.frozen.json`).
- Positive control must run on the **filtered distinct rows**, not the raw bank.

## Bank rebuild cost

Each state = 4 engine launches (boot, replay prefix at turbo, capture 60 frames, ffmpeg encode).
With 12 workers a 58-state bank takes ~10 min; a 60-state fresh bank similar. Build script is
serialized with a lock and skips already-audited banks.

## Legacy vs v10 banks

- Legacy: `data/engine_bank/l1_branch_bank.npz` — unusable for certification (misaligned,
  unaudited, duplicates). Use only for smoke diagnostics.
- v10: `data/engine_bank/l1_branch_bank_v10_distinct.npz` (train) and
  `l1_branch_bank_fresh_v10_distinct.npz` (independent confirmation), built with the fixed builder +
  audit + fork-pause onsets. These are the banks the action pilot and certified gate must use.
