"""Native 96x64 / 16 Hz window sampler used by the EDM-96 trainer and the playable demo.

Dataset (plan v8 §11.2, built by ``supertux_bot/build96_from_runs.py``)::

    data/supertux_l1_96_16/
      manifest.json                     run inventory, split, frame counts
      shards/<split>/<name>.npy         uint8 (T, 64, 96, 3)
      actions/<split>/<name>.npy        uint8 (T,)   12-ID *outgoing* action a[k] (drives k -> k+1)
      valid/<split>/<name>.npy          bool  (T,)   training validity
      valid_val/<split>/<name>.npy      bool  (T,)   validation masks on train runs
      mixed/<split>/<name>.npy          bool  (T,)   interval had a mid-interval mask change

Window / action alignment (plan v8 §3, identity timing map for the native capture):

* ``a[k]`` is the outgoing action of frame ``k`` (producing frame ``k+1``).
* An ordinary window has context frames ``s..s+3`` and target ``s+4``; its action slots are
  ``act = a[s-1..s+3]`` (5 IDs, the predecessor ``a[s-1]`` must exist).
* A 6-frame feedback window has frames ``s..s+5`` (targets ``s+4, s+5``) and slots
  ``a[s-1..s+4]`` (6 IDs). The generated-history branch uses 6/7-frame clips
  (4 context + ``k`` generated frames + 1 aligned GT target).

Eligibility is **fail closed** (:meth:`Native96.is_eligible`, plan v8 §10.1/§10.2):

* every needed frame is valid under the selected mask mode (``valid`` or ``valid_val``),
* every needed action slot is unmixed (``mixed[k] == False``) — action IDs on mixed intervals
  are not trustworthy supervision,
* the predecessor slot ``a[s-1]`` exists (``s >= 1``) and the window fits exactly in the run.

Usage::

    ds = Native96("train", "train")           # training: valid masks
    batch = ds.sample(8, rng, seq_targets=1)  # obs (8,4,3,64,96), targets (8,1,...), act (8,5)
    clip = ds.sample_clip(4, rng, length=7)   # generated-history: 7 aligned frames
    ds_val = Native96("train", "val")         # validation windows: valid_val masks
"""
import json
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

DATA_SUBDIR = Path("data") / "supertux_l1_96_16"
SPLITS = ("train", "test")
# ``which`` selects the validity-mask directory, mirroring ``gamewm.data.dataset``'s
# ``files_split`` / ``valid_split`` convention: train shards can be reused for validation by
# switching the masks (plan v8 §2/§10.2: validation sampling uses valid_val masks on train runs).
WHICH_TO_VALID_DIR = {"train": "valid", "valid": "valid", "val": "valid_val",
                      "valid_val": "valid_val"}
CONTEXT = 4
HEIGHT = 64
WIDTH = 96
CHANNELS = 3
#: Valid lengths: 5 = ordinary, 6 = single-step feedback or gen k=1 clip, 7 = gen k=2 clip.
LENGTHS = (5, 6, 7)
MAX_LENGTH = 7
#: Bounded mmap cache (the process fd limit is ~1024; the dataset has 852+ runs).
SHARD_CACHE = 192


class DataFrameError(RuntimeError):
    """Dataset is missing/misaligned relative to its manifest (fail closed)."""


@dataclass
class NativeWindow:
    """A batch of ordinary / feedback windows.

    ``obs`` ``(B,4,3,H,W)`` float32 in ``[-1,1]``, ``targets`` ``(B,seq,3,H,W)`` float32 in
    ``[-1,1]``, ``act`` ``(B,4+seq)`` int64 slots ``a[s-1..s+seq+2]``, ``ok`` ``(B,)`` bool
    (fail-closed eligibility flag; every row from an eligible pool is ``True``), plus
    ``starts``/``run_ids`` for provenance/tests.
    """

    obs: np.ndarray
    targets: np.ndarray
    act: np.ndarray
    ok: np.ndarray
    starts: np.ndarray
    run_ids: np.ndarray


@dataclass
class NativeClip:
    """A batch of aligned clips (generated-history / eval / player seeding).

    ``frames`` ``(B,L,3,H,W)`` float32 in ``[-1,1]``, ``act`` ``(B,L)`` int64 slots
    ``a[s-1..s+L-2]`` (one per frame: the producing action of each frame), ``ok`` ``(B,)`` bool,
    plus ``starts``/``run_ids``.
    """

    frames: np.ndarray
    act: np.ndarray
    ok: np.ndarray
    starts: np.ndarray
    run_ids: np.ndarray


class Native96:
    """Eligible-window sampler over the native 96x64 / 16 Hz dataset.

    Args:
        split: ``"train"`` or ``"test"`` — the shards/actions/mixed directory.
        which: ``"train"`` (use ``valid/<split>``) or ``"val"`` (use ``valid_val/<split>``).
            ``"valid"``/``"valid_val"`` are accepted aliases.
        root: repo root containing ``data/supertux_l1_96_16`` (default: ``$GAMEWM_ROOT`` or the
            repo worktree root).
        context: number of conditioning frames; the five-slot adapter requires 4.
    """

    def __init__(self, split="train", which="train", root=None, context=CONTEXT):
        if split not in SPLITS:
            raise ValueError("split must be one of %s, got %r" % (SPLITS, split))
        if which not in WHICH_TO_VALID_DIR:
            raise ValueError("which must be one of %s, got %r"
                             % (tuple(WHICH_TO_VALID_DIR), which))
        if context != CONTEXT:
            raise ValueError("native dataset / five-slot adapter requires context=%d" % CONTEXT)
        self.split = split
        self.which = which
        self.context = context
        self.root = Path(root or os.environ.get("GAMEWM_ROOT")
                         or Path(__file__).resolve().parents[3])
        self.data = self.root / DATA_SUBDIR
        self.valid_dir = WHICH_TO_VALID_DIR[which]

        manifest_path = self.data / "manifest.json"
        if not manifest_path.is_file():
            raise DataFrameError("missing dataset manifest: %s (set GAMEWM_ROOT)" % manifest_path)
        manifest = json.loads(manifest_path.read_text())
        entries = [e for e in manifest.get("levels", []) if e.get("split") == split]
        if not entries:
            raise DataFrameError("no %r runs in %s" % (split, manifest_path))
        expected = manifest.get("counts", {}).get(split)
        if expected is not None and len(entries) != int(expected):
            raise DataFrameError("manifest counts[%s]=%d but %d runs listed"
                                 % (split, expected, len(entries)))
        if int(manifest.get("width", WIDTH)) != WIDTH or int(manifest.get("height", HEIGHT)) != HEIGHT:
            raise DataFrameError("manifest resolution %sx%s != 96x64"
                                 % (manifest.get("width"), manifest.get("height")))

        self.names = [e["name"] for e in entries]
        self._manifest_entries = entries
        self._shard_paths = {}     # name -> Path to shards/<split>/<name>.npy
        self._shard_cache = OrderedDict()  # name -> np.memmap, bounded LRU
        self._actions = {}         # name -> np.ndarray int64 (T,)
        self._masks = {}           # valid dir name -> {name: bool array}
        self._masks["valid"] = {}
        self._masks["valid_val"] = {}
        self._mixed = {}           # name -> bool array
        self._pools = {}           # (valid_dir, length) -> (run_idx int32, starts int32)
        self._load_annotations()

    # ------------------------------------------------------------------ loading / fail-closed
    def _load_annotations(self):
        # both mask dirs are loaded so callers can override the mode per call
        used_valid = {"valid", "valid_val"}
        for idx, name in enumerate(self.names):
            shard_path = self.data / "shards" / self.split / (name + ".npy")
            act_path = self.data / "actions" / self.split / (name + ".npy")
            mix_path = self.data / "mixed" / self.split / (name + ".npy")
            for p in (shard_path, act_path, mix_path):
                if not p.is_file():
                    raise DataFrameError("missing dataset file: %s" % p)
            shard = np.load(shard_path, mmap_mode="r")
            if shard.ndim != 4 or shard.shape[1:] != (HEIGHT, WIDTH, CHANNELS):
                raise DataFrameError("bad shard shape %s in %s" % (shard.shape, shard_path))
            if shard.dtype != np.uint8:
                raise DataFrameError("bad shard dtype %s in %s" % (shard.dtype, shard_path))
            n = int(shard.shape[0])
            acts = np.load(act_path)
            mix = np.load(mix_path).astype(bool)
            if len(acts) != n or len(mix) != n:
                raise DataFrameError("length mismatch in %s: frames=%d actions=%d mixed=%d"
                                     % (name, n, len(acts), len(mix)))
            if acts.dtype not in (np.uint8, np.int64) or acts.min() < 0 or acts.max() > 11:
                raise DataFrameError("action IDs out of range in %s" % act_path)
            self._shard_paths[name] = shard_path
            self._actions[name] = acts.astype(np.int64)
            self._mixed[name] = mix
            for vdir in used_valid:
                vpath = self.data / vdir / self.split / (name + ".npy")
                if not vpath.is_file():
                    raise DataFrameError("missing validity file: %s" % vpath)
                valid = np.load(vpath).astype(bool)
                if len(valid) != n:
                    raise DataFrameError("validity length mismatch in %s: frames=%d valid=%d"
                                         % (name, n, len(valid)))
                self._masks[vdir][name] = valid
        if not self.names:
            raise DataFrameError("no runs for split %r" % self.split)

    def _valid(self, name, valid_dir):
        if valid_dir not in self._masks or name not in self._masks[valid_dir]:
            raise DataFrameError("validity masks %r not loaded for %s" % (valid_dir, name))
        return self._masks[valid_dir][name]

    def _shard(self, name):
        mm = self._shard_cache.pop(name, None)
        if mm is None:
            mm = np.load(self._shard_paths[name], mmap_mode="r")
        self._shard_cache[name] = mm
        while len(self._shard_cache) > SHARD_CACHE:
            self._shard_cache.popitem(last=False)
        return mm

    def shard(self, run_idx):
        """Read-only ``(T,64,96,3)`` uint8 memmap for ``run_idx`` (in :attr:`names` order)."""
        return self._shard(self.names[int(run_idx)])

    def actions(self, run_idx):
        return self._actions[self.names[int(run_idx)]]

    def mixed(self, run_idx):
        return self._mixed[self.names[int(run_idx)]]

    # ------------------------------------------------------------------ eligibility
    def is_eligible(self, run, start, length, val=None):
        """Fail-closed eligibility of an aligned ``length``-frame clip at ``start``.

        ``run`` may be a run index or a run name. ``val`` overrides the mask mode
        (``True`` -> ``valid_val``, ``False`` -> ``valid``, ``None`` -> this dataset's ``which``).
        """
        if not 5 <= int(length) <= MAX_LENGTH:
            return False
        name = self.names[int(run)] if isinstance(run, (int, np.integer)) else str(run)
        if name not in self._actions:
            return False
        start = int(start)
        length = int(length)
        acts = self._actions[name]
        mixed = self._mixed[name]
        n = len(acts)
        if start < 1 or start + length - 1 > n - 1:
            return False  # predecessor action required + exact fit
        valid = self._valid(name, self._valid_dir(val))
        if not bool(valid[start:start + length].all()):
            return False
        # action slots for frames start..start+length-1 are a[start-1..start+length-2]
        if bool(mixed[start - 1:start + length - 1].any()):
            return False
        return True

    def _valid_dir(self, val):
        if val is None:
            return self.valid_dir
        return "valid_val" if val else "valid"

    def _pool(self, length, valid_dir):
        """(run_idx, start) int32 arrays for every eligible window of ``length`` frames."""
        if length not in LENGTHS:
            raise ValueError("length must be one of %s, got %r" % (LENGTHS, length))
        key = (valid_dir, int(length))
        if key in self._pools:
            return self._pools[key]
        run_ids, starts = [], []
        for idx, name in enumerate(self.names):
            acts = self._actions[name]
            valid = self._valid(name, valid_dir)
            mixed = self._mixed[name]
            n = len(acts)
            hi = n - length  # start + length - 1 <= n - 1  =>  start <= n - length
            if hi < 1:
                continue
            # valid frames [s, s+length-1] for s in 1..hi
            bad = np.concatenate(([0], np.cumsum((~valid).astype(np.int64))))
            valid_ok = (bad[1 + length:hi + 1 + length] - bad[1:hi + 1]) == 0
            # mixed slots [s-1, s+length-2] for s in 1..hi
            cmix = np.concatenate(([0], np.cumsum(mixed.astype(np.int64))))
            mixed_ok = (cmix[length:hi + length] - cmix[0:hi]) == 0
            ok = valid_ok & mixed_ok
            s = np.flatnonzero(ok) + 1
            if len(s):
                run_ids.append(np.full(len(s), idx, dtype=np.int32))
                starts.append(s.astype(np.int32))
        if run_ids:
            run_ids = np.concatenate(run_ids)
            starts = np.concatenate(starts)
        else:
            run_ids = np.zeros(0, dtype=np.int32)
            starts = np.zeros(0, dtype=np.int32)
        self._pools[key] = (run_ids, starts)
        return self._pools[key]

    def pool_size(self, length=5, val=None):
        key = (self._valid_dir(val), int(length))
        return int(len(self._pool(int(length), key[0])[1]))

    def __len__(self):
        """Number of eligible 5-frame (ordinary) windows for this dataset's mask mode."""
        return self.pool_size(5)

    # ------------------------------------------------------------------ sampling
    def _clip_arrays(self, run_idx, start, length):
        """Load one clip: frames (length,3,H,W) float32 [-1,1] and act slots (length,)."""
        name = self.names[int(run_idx)]
        shard = self._shard(name)
        frames = np.asarray(shard[start:start + length])
        # (L,H,W,C) uint8 -> (L,C,H,W) float32 in [-1,1]
        frames = np.ascontiguousarray(frames.transpose(0, 3, 1, 2)).astype(np.float32)
        frames = frames / 127.5 - 1.0
        # slots are the actions producing frames start..start+length-1; a group window may
        # legitimately start at 0 (its first frames are the shared context), so clamp and pad
        if start < 1:
            raise IndexError("clip start must be >= 1 (outgoing slot needs a predecessor)")
        acts = self._actions[name][start - 1:start + length - 1].astype(np.int64)
        return frames, acts

    #: Stratified sampling order: (jump onset, no-direction/no-jump, LEFT, RIGHT).
    #: A window's stratum is the label of its SUPERVISED outgoing action (the one producing the
    #: target frame), with jump-onset taking priority because it is the rarest event (2.8%).
    #: invariant (audited at startup): RIGHT => direction == RIGHT, LEFT => direction == LEFT,
    #: NOOP => no direction and no jump, JUMP => jump is on (onset preferred, held-folded in).
    STRATA = ("jump_onset", "noop", "left", "right")

    def _strata_for_pool(self, valid_dir, length, run_ids, starts):
        """int8 stratum label per pooled window, cached with the pool."""
        key = ("strata", valid_dir, int(length))
        if key in self._pools:
            return self._pools[key]
        labels = np.full(len(starts), 3, dtype=np.int8)
        for rid in np.unique(run_ids):
            m = run_ids == rid
            acts = self._actions[self.names[int(rid)]]
            tgt = acts[starts[m] + length - 2]
            prv = acts[starts[m] + length - 3]
            jt = (tgt >> 1) & 1
            jp = (prv >> 1) & 1
            d = tgt >> 2
            lab = np.full(int(m.sum()), -1, dtype=np.int8)     # -1 = unassigned
            lab[d == 2] = 3                                    # right: strictly d == 2
            lab[d == 1] = 2                                    # left
            lab[(d == 0) & (jt == 0)] = 1                      # noop (no dir, no jump)
            lab[(jt == 1) & (jp == 0)] = 0                     # jump onset (any direction)
            # jump held with NO direction used to fall through to the RIGHT bucket; it belongs
            # with the jump stratum (it is a jumping window, just not an onset)
            lab[(lab < 0) & (jt == 1)] = 0
            labels[m] = lab
        self._pools[key] = labels
        return labels

    def strata_report(self, length=5, val=None):
        """Audit: per-stratum window counts and how many are NOT that action on the supervised slot."""
        vdir = self._valid_dir(val)
        run_ids, starts = self._pool(int(length), vdir)
        lab = self._strata_for_pool(vdir, int(length), run_ids, starts)
        tgt = np.empty(len(starts), np.int64)
        for rid in np.unique(run_ids):
            m = run_ids == rid
            acts = self._actions[self.names[int(rid)]]
            tgt[m] = acts[starts[m] + int(length) - 2]
        d = tgt >> 2
        jt = (tgt >> 1) & 1
        out = []
        for k, name in enumerate(self.STRATA):
            sel = lab == k
            if not sel.any():
                out.append((name, 0, 0))
                continue
            if name == "right":
                bad = int((d[sel] != 2).sum())
            elif name == "left":
                bad = int((d[sel] != 1).sum())
            elif name == "noop":
                bad = int(((d[sel] != 0) | (jt[sel] != 0)).sum())
            else:  # jump
                bad = int((jt[sel] != 1).sum())
            out.append((name, int(sel.sum()), bad))
        return out

    def _stratified_picks(self, run_ids, starts, length, batch, rng, weights, valid_dir):
        labels = self._strata_for_pool(valid_dir, length, run_ids, starts)
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape[0] != len(self.STRATA):
            raise ValueError("strata_weights must have %d entries %s, got %s"
                             % (len(self.STRATA), self.STRATA, w))
        w = np.clip(w, 0.0, None)
        if w.sum() <= 0:
            raise ValueError("strata_weights must have a positive sum")
        w = w / w.sum()
        counts = rng.multinomial(int(batch), w)
        picks = []
        for k, c in enumerate(counts):
            if c <= 0:
                continue
            idx = np.flatnonzero(labels == k)
            if len(idx) == 0:                    # fail open per stratum, never crash
                idx = np.arange(len(starts))
            picks.append(rng.choice(idx, size=int(c), replace=True))
        out = np.concatenate(picks)
        rng.shuffle(out)
        try:
            self.last_strata_mix = np.bincount(labels[out], minlength=len(self.STRATA))
        except Exception:
            self.last_strata_mix = None
        return out

    # ------------------------------------------------------------------ counterfactual groups
    def load_groups(self, path):
        """Register paired-branch groups (``groups.json``) for grouped sampling."""
        import json as _json
        raw = _json.loads(Path(path).read_text())
        self._groups = [g for g in raw
                        if all(("%s__%s" % (g["seed"], b)) in self.names
                               for b in ("left", "right", "jump", "noop"))]
        return len(self._groups)

    def sample_base(self, batch, rng, seq_targets=1, strata_weights=None):
        """Sample windows from NON-paired runs only, so the base half of a paired batch is real.

        The merged pool contains branch rows too; drawing the "base" half from it would leak paired
        windows into both halves of the batch.
        """
        groups = getattr(self, "_groups", None) or []
        paired = set()
        for g in groups:
            for br in ("left", "right", "jump", "noop"):
                paired.add("%s__%s" % (g["seed"], br))
        base_idx = [i for i, n in enumerate(self.names) if n not in paired]
        if not base_idx:
            raise RuntimeError("no non-paired runs available for base sampling")
        length = CONTEXT + int(seq_targets)
        # strata labels live on the FULL cached pool, so pick from the intersection of
        # "non-paired" and each stratum here rather than handing a filtered pool to the helper
        run_ids_all, starts_all = self._pool(length, self._valid_dir(None))
        is_base = np.isin(run_ids_all, np.asarray(base_idx, dtype=run_ids_all.dtype))
        if strata_weights is not None:
            labels = self._strata_for_pool(self._valid_dir(None), length, run_ids_all, starts_all)
            w = np.clip(np.asarray(strata_weights, dtype=np.float64).reshape(-1), 0.0, None)
            w = w / w.sum()
            counts = rng.multinomial(int(batch), w)
            chosen = []
            for k, c in enumerate(counts):
                if c <= 0:
                    continue
                idx = np.flatnonzero((labels == k) & is_base)
                if len(idx) == 0:
                    idx = np.flatnonzero(is_base)
                if len(idx) == 0:
                    raise RuntimeError("no base windows available")
                chosen.append(rng.choice(idx, size=int(c), replace=True))
            picks = np.concatenate(chosen) if chosen else np.flatnonzero(is_base)[:batch]
            rng.shuffle(picks)
            run_picks = [int(run_ids_all[int(p)]) for p in picks]
            start_picks = [int(starts_all[int(p)]) for p in picks]
        else:
            pos = np.flatnonzero(is_base)
            chosen = rng.choice(pos, size=int(batch), replace=True)
            run_picks = [int(run_ids_all[int(p)]) for p in chosen]
            start_picks = [int(starts_all[int(p)]) for p in chosen]

        rows, acts, rids, sts = [], [], [], []
        for r, st in zip(run_picks, start_picks):
            r = int(r)
            frames, slots = self._clip_arrays(r, st, length)
            rows.append(frames)
            acts.append(slots)
            rids.append(r)
            sts.append(st)
        frames = np.stack(rows).astype(np.float32)
        return NativeWindow(
            obs=np.ascontiguousarray(frames[:, :CONTEXT]),
            targets=np.ascontiguousarray(frames[:, CONTEXT:]),
            act=np.asarray(acts, dtype=np.int64),
            ok=np.ones(len(rows), dtype=bool),
            starts=np.asarray(sts, dtype=np.int64),
            run_ids=np.asarray(rids, dtype=np.int64),
        )

    def sample_groups(self, n_groups, rng, seq_targets=1):
        """Sample complete four-branch groups at a matched window offset (4*n windows).

        All four windows of a group start at the same offset relative to that group's
        intervention, so they share the four context frames and differ only in the command.
        """
        groups = getattr(self, "_groups", None)
        if not groups:
            raise RuntimeError("no counterfactual groups loaded (call load_groups first)")
        length = CONTEXT + int(seq_targets)
        picks = [groups[int(i)] for i in rng.integers(0, len(groups), size=int(n_groups))]
        rows, acts, rids, sts = [], [], [], []
        for g in picks:
            # windows start exactly at the shared context: the four branches then share the same
            # four frames and differ only in the command, which is the whole point of the group
            off = 0
            # first_affected is array-relative; the window starts CONTEXT frames before it so the
            # loader's outgoing slot actions[start-1] is the true predecessor of target frame
            first = int(g.get("first_affected_frame", CONTEXT + 1))
            st = first - CONTEXT
            if st < 1:
                raise RuntimeError("group %s: window would start at %d (needs >=1)"
                                   % (g["seed"], st))
            for br in ("left", "right", "jump", "noop"):
                name = "%s__%s" % (g["seed"], br)
                r = int(self.names.index(name))
                if st + length > len(self._actions[name]):
                    raise RuntimeError("group %s/%s: window past the end" % (g["seed"], br))
                frames, slots = self._clip_arrays(r, st, length)
                rows.append(frames)
                acts.append(slots)
                rids.append(r)
                sts.append(st)
        frames = np.stack(rows).astype(np.float32)
        return NativeWindow(
            obs=np.ascontiguousarray(frames[:, :CONTEXT]),
            targets=np.ascontiguousarray(frames[:, CONTEXT:]),
            act=np.asarray(acts, dtype=np.int64),
            ok=np.ones(len(rows), dtype=bool),
            starts=np.asarray(sts, dtype=np.int64),
            run_ids=np.asarray(rids, dtype=np.int64),
        )

    def sample_clip(self, batch, rng, length=6, val=None, strata_weights=None):
        """Sample ``batch`` eligible aligned ``length``-frame clips. See :class:`NativeClip`."""
        length = int(length)
        run_ids, starts = self._pool(length, self._valid_dir(val))
        if len(starts) == 0:
            raise RuntimeError("no eligible %d-frame windows in %s/%s"
                               % (length, self.split, self._valid_dir(val)))
        if strata_weights is not None:
            picks = self._stratified_picks(run_ids, starts, length, int(batch), rng,
                                           strata_weights, self._valid_dir(val))
        else:
            picks = rng.integers(0, len(starts), size=int(batch))
        out = np.empty((batch, length, CHANNELS, HEIGHT, WIDTH), dtype=np.float32)
        act = np.empty((batch, length), dtype=np.int64)
        ok = np.ones(batch, dtype=bool)
        for i, p in enumerate(picks):
            r, s = int(run_ids[p]), int(starts[p])
            if not self.is_eligible(r, s, length, val=val):
                # fail closed: the cached pool must never disagree with the predicate
                raise RuntimeError("eligibility pool/predicate mismatch for run %d start %d"
                                   % (r, s))
            frames, slots = self._clip_arrays(r, s, length)
            out[i] = frames
            act[i] = slots
        return NativeClip(out, act, ok, starts[picks].astype(np.int64),
                          run_ids[picks].astype(np.int64))

    @staticmethod
    def _mirror_actions(act):
        """Swap LEFT and RIGHT ids, keeping the jump and action bits."""
        a = act.astype(np.int64).copy()
        d = a // 4
        rest = a % 4
        new_d = np.where(d == 1, 2, np.where(d == 2, 1, d))
        return new_d * 4 + rest

    def sample(self, batch, rng, seq_targets=1, val=None, strata_weights=None,
               mirror_prob=0.0):
        """Sample ordinary (``seq_targets=1``) / feedback (``seq_targets=2``) windows.

        Returns :class:`NativeWindow`. Deterministic given ``rng``.
        """
        seq_targets = int(seq_targets)
        if seq_targets not in (1, 2):
            raise ValueError("seq_targets must be 1 or 2 (use sample_clip for 6/7-frame clips)")
        length = CONTEXT + seq_targets
        clip = self.sample_clip(batch, rng, length=length, val=val,
                                strata_weights=strata_weights)
        frames = clip.frames.reshape(int(batch), length, CHANNELS, HEIGHT, WIDTH)
        act = clip.act
        if mirror_prob and mirror_prob > 0.0:
            # Mirroring a window horizontally and swapping LEFT/RIGHT turns a rightward segment into a
            # statistically identical leftward one. This is the only way to obtain leftward camera
            # motion at full quality: the game pans left at ~0.25-0.8 px/frame against ~1.2-1.5 right,
            # and the corpus is R/L 4-6, so the real leftward examples are both rare and weak.
            pick = rng.random(int(batch)) < float(mirror_prob)
            if pick.any():
                frames = frames.copy()
                frames[pick] = frames[pick][:, :, :, ::-1, :]
                act = act.copy()
                act[pick] = self._mirror_actions(act[pick])
        frames = np.ascontiguousarray(frames)
        return NativeWindow(
            obs=np.ascontiguousarray(frames[:, :CONTEXT]),
            targets=np.ascontiguousarray(frames[:, CONTEXT:]),
            act=act,
            ok=clip.ok,
            starts=clip.starts,
            run_ids=clip.run_ids,
        )

    # ------------------------------------------------------------------ diagnostics
    def stats(self):
        """Counts used by the trainer log: eligible windows / mixed & invalid frame rates."""
        out = {"split": self.split, "valid_dir": self.valid_dir, "runs": len(self.names),
               "eligible": {}, "pool_size": {}}
        frames = valid_frames = mixed_frames = 0
        for name in self.names:
            valid = self._valid(name, self.valid_dir)
            frames += len(valid)
            valid_frames += int(valid.sum())
            mixed_frames += int(self._mixed[name].sum())
        out["frames"] = frames
        out["valid_fraction"] = valid_frames / max(1, frames)
        out["mixed_fraction"] = mixed_frames / max(1, frames)
        for length in LENGTHS:
            run_ids, starts = self._pool(length, self.valid_dir)
            out["pool_size"][length] = int(len(starts))
        out["eligible"] = dict(out["pool_size"])
        return out
