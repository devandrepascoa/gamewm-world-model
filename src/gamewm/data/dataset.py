"""Window-indexed, weighted dataset for the world model.

Samples are flat indices into a global list of *valid* ``context+target``
windows. Weights implement:
  * event boosting: rare transition/state events (from ``event_frames.json``)
  * dedup: windows whose frames are mostly near-duplicates (mean novelty < 0.5)
  * optional idle windows (all action masks zero) mixed by the batch sampler

Layout::

    <shards>/<files_split>/*.npy          uint8 (T,H,W,3)
    <actions>/<files_split>/*.npy         int64 (T,)
    <valid>/<valid_split>/*.npy           bool  (T,)
    <novelty>/<files_split>/*.npy         uint8 (T,)   (optional)

``files_split`` is the directory used for shards/actions; ``valid_split`` is the
directory used for valid masks. This lets the val split reuse the train shards.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

TRANSITION_BOOST = {"transform_0_1": 8.0, "transform_1_2": 8.0,
                    "transform_1_0": 6.0, "transform_2_1": 6.0,
                    "transform_0_2": 8.0}
STATE_BOOST = {"damage": 6.0, "stomp": 3.0, "block_hit": 3.0,
               "block": 3.0, "powerup": 4.0, "coin": 2.0, "death": 2.0}


class WindowDataset(Dataset):
    def __init__(self, shards_root, context=16, target=4, files_split="train",
                 valid_root=None, valid_split=None, actions_root=None,
                 event_frames=None, novelty_root=None,
                 use_event_weights=True, use_dedup=True, dedup_threshold=0.5,
                 dedup_factor=0.1, idle_starts=None, preload_shards=False,
                 extra=0):
        self.root = Path(shards_root)
        self.files_split = files_split
        self.context = context
        self.target = target
        self.extra = int(extra)
        self.window = context + target + self.extra
        self.actions_root = Path(actions_root) / files_split if actions_root else None
        self.valid_root = Path(valid_root) / valid_split if valid_root else None
        self.novelty_root = Path(novelty_root) / files_split if novelty_root else None
        self.files = sorted(
            f for f in (self.root / files_split).glob("*.npy")
            if not f.name.endswith("_actions.npy")
        )
        if not self.files:
            raise FileNotFoundError(f"no shards under {self.root / files_split}")
        self._cache = {}
        self._valid_cache = {}
        # optional in-RAM shard cache: created before DataLoader worker fork, so
        # workers share it copy-on-write instead of each opening mmaps per item
        self._preload = {}
        self._preload_actions = {}
        if preload_shards:
            for f in self.files:
                self._preload[f] = np.load(f)
                if self.actions_root is not None and (self.actions_root / f.name).exists():
                    self._preload_actions[f] = np.load(self.actions_root / f.name)

        self.event_frames = {}
        if event_frames:
            ev = json.loads(Path(event_frames).read_text())
            # map full run name -> events; files are named by run name
            self.event_frames = {
                Path(k).stem if Path(k).suffix else k: v for k, v in ev.items()
            }

        shard_of, start_of = [], []
        weights = []
        for i, f in enumerate(self.files):
            T = int(np.load(f, mmap_mode="r").shape[0])
            v = self._valid_array(i, T)
            if v is None or len(v) != T:
                starts = np.arange(max(0, T - self.window + 1), dtype=np.int64)
            else:
                if T < self.window:
                    continue
                c = np.convolve(v.astype(np.int32), np.ones(self.window, dtype=np.int32),
                                "valid")
                starts = np.where(c == self.window)[0].astype(np.int64)
            if not len(starts):
                continue
            w = np.ones(len(starts), dtype=np.float32)
            if use_event_weights:
                self._apply_event_weights(w, starts, f.stem)
            if use_dedup:
                self._apply_dedup(w, starts, f.stem, dedup_threshold, dedup_factor)
            shard_of.append(np.full(len(starts), i, dtype=np.int32))
            start_of.append(starts.astype(np.int32))
            weights.append(w)

        self.shard_of = np.concatenate(shard_of) if shard_of else np.zeros(0, np.int32)
        self.start_of = np.concatenate(start_of) if start_of else np.zeros(0, np.int32)
        self.weights = np.concatenate(weights) if weights else np.ones(0, np.float32)

        # idle windows: (shard, start) regardless of validity, all action masks 0
        self.idle_shard = np.zeros(0, np.int32)
        self.idle_start = np.zeros(0, np.int32)
        if idle_starts:
            shard_ids, starts = [], []
            for name, ss in idle_starts.items():
                stem = Path(name).stem if Path(name).suffix else name
                try:
                    i = self.files_by_stem.index(stem)
                except ValueError:
                    continue
                for s in ss:
                    shard_ids.append(i)
                    starts.append(s)
            self.idle_shard = np.asarray(shard_ids, dtype=np.int32)
            self.idle_start = np.asarray(starts, dtype=np.int32)
        elif actions_root:
            self._build_idle_index()

    # ------------------------------------------------------------------ utils
    @property
    def files_by_stem(self):
        if not hasattr(self, "_stems"):
            self._stems = [f.stem for f in self.files]
        return self._stems

    def _valid_array(self, i, T):
        if self.valid_root is None:
            return None
        f = self.valid_root / self.files[i].name
        arr = self._valid_cache.get(f)
        if arr is None:
            try:
                arr = np.load(f, mmap_mode="r")
            except FileNotFoundError:
                return None
            if len(self._valid_cache) >= 16:
                self._valid_cache.pop(next(iter(self._valid_cache)))
            self._valid_cache[f] = arr
        return arr

    def _apply_event_weights(self, w, starts, stem):
        evs = self.event_frames.get(stem)
        if not evs:
            return
        base = int(starts[0])
        for kind, idx in evs:
            if kind in TRANSITION_BOOST:
                # event must be in the *target* frames: idx in [s+C, s+C+T-1]
                s_lo = idx - (self.context + self.target - 1)
                s_hi = idx - self.context
                boost = TRANSITION_BOOST[kind]
            elif kind in STATE_BOOST:
                s_lo = idx - (self.window - 1)
                s_hi = idx
                boost = STATE_BOOST[kind]
            else:
                continue
            # starts is a sorted array of *frame indices*, not contiguous
            lo = int(np.searchsorted(starts, s_lo, side="left"))
            hi = int(np.searchsorted(starts, s_hi, side="right"))
            if hi <= lo:
                continue
            np.maximum(w[lo:hi], boost, out=w[lo:hi])

    def _apply_dedup(self, w, starts, stem, threshold, factor):
        if self.novelty_root is None:
            return
        p = self.novelty_root / f"{stem}.npy"
        if not p.exists():
            return
        nov = np.load(p, mmap_mode="r")
        if len(nov) < int(starts[-1]) + self.window:
            return
        c = np.convolve(nov.astype(np.float32), np.ones(self.window, dtype=np.float32) / self.window,
                        "valid")
        means = c[starts]
        w[means < threshold] *= factor

    def _build_idle_index(self):
        """Windows whose 20 action masks are all zero (relaxed validity)."""
        local_shard, local_start = [], []
        for i, f in enumerate(self.files):
            if len(local_shard) > 4000:
                break
            ap = None if self.actions_root is None else self.actions_root / f.name
            if ap is None or not ap.exists():
                continue
            a = np.load(ap, mmap_mode="r")
            if len(a) < self.window:
                continue
            zero = (np.asarray(a) == 0).astype(np.int32)
            c = np.convolve(zero, np.ones(self.window, dtype=np.int32), "valid")
            ss = np.where(c == self.window)[0]
            # idle windows must also satisfy the split's validity mask (holdout)
            if len(ss) and self.valid_root is not None:
                vp = self.valid_root / f.name
                if vp.exists():
                    valid = np.load(vp, mmap_mode="r")
                    if len(valid) >= len(a):
                        ss = np.array([t for t in ss if valid[t:t + self.window].all()],
                                      dtype=np.int64)
            if len(ss):
                take = ss[:: max(1, len(ss) // 50)]
                local_shard += [i] * len(take)
                local_start += take.tolist()
        self.idle_shard = np.asarray(local_shard, dtype=np.int32)
        self.idle_start = np.asarray(local_start, dtype=np.int32)

    # --------------------------------------------------------------- dataset
    def __len__(self):
        return len(self.shard_of)

    def _shard(self, i):
        f = self.files[i]
        if self._preload:
            return self._preload[f]
        arr = self._cache.get(f)
        if arr is None:
            arr = np.load(f, mmap_mode="r")
            if len(self._cache) >= 16:
                self._cache.pop(next(iter(self._cache)))
            self._cache[f] = (arr, None)
            return arr
        return arr[0]

    def _actions(self, i):
        f = self.files[i]
        if self._preload_actions and f in self._preload_actions:
            return self._preload_actions[f]
        if f not in self._cache or self._cache[f][1] is None:
            if self.actions_root is None:
                return None
            a = np.load(self.actions_root / f.name, mmap_mode="r")
            arr = self._shard(i)
            self._cache[f] = (arr, a)
            return a
        return self._cache[f][1]

    def _window(self, shard_i, start):
        arr = self._shard(shard_i)
        frames = np.asarray(arr[start:start + self.window])
        x = torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 127.5 - 1.0
        a = self._actions(shard_i)
        if a is not None:
            act = torch.from_numpy(np.asarray(a[start:start + self.window])).long()
            return x, act
        return x

    def __len__(self):
        return int(len(self.weights) + len(self.idle_shard))

    def __getitem__(self, idx):
        idx = int(idx)
        if idx < 0:  # legacy idle placeholder (kept for compatibility)
            return self.get_idle(1)
        n = len(self.weights)
        if idx >= n:
            # deterministic idle row chosen in the parent sampler (resume-safe);
            # decoded range is exactly [n, n + len(idle_shard))
            j = idx - n
            if j >= len(self.idle_shard):
                raise IndexError(
                    f"index {idx} out of range for dataset with {n} windows "
                    f"and {len(self.idle_shard)} idle rows")
            return self._window(int(self.idle_shard[j]), int(self.idle_start[j]))
        return self._window(int(self.shard_of[idx]), int(self.start_of[idx]))

    def stats(self):
        w = self.weights
        return {
            "windows": int(len(w)),
            "runs": int(len(np.unique(self.shard_of))) if len(w) else 0,
            "weight_min": float(w.min()) if len(w) else 0.0,
            "weight_max": float(w.max()) if len(w) else 0.0,
            "weight_mean": float(w.mean()) if len(w) else 0.0,
            "boosted_frac": float((w > 1.0).mean()) if len(w) else 0.0,
            "idle_windows": int(len(self.idle_shard)),
        }

    def get_idle(self, k):
        if len(self.idle_shard) == 0:
            return None
        j = int(np.random.randint(0, len(self.idle_shard)))
        return self._window(int(self.idle_shard[j]), int(self.idle_start[j]))


class WeightedWindowSampler:
    """Batch sampler: event/dedup-weighted windows + idle mixing."""

    def __init__(self, dataset, batch_size, num_batches, seed=0, idle_frac=0.05,
                 skip=0):
        self.weights = torch.from_numpy(dataset.weights.astype(np.float32))
        self.batch_size = batch_size
        self.num_batches = num_batches
        self.idle_frac = idle_frac if len(dataset.idle_shard) else 0.0
        self.skip = skip
        self.gen = torch.Generator().manual_seed(seed)
        self.dataset = dataset
        self.base = int(len(dataset.weights))
        self.n_idle = int(len(dataset.idle_shard)) if self.idle_frac > 0.0 else 0

    def _draw_batch(self):
        """One batch; idle rows are chosen HERE (parent sampler), using self.gen.

        This keeps idle-row selection out of DataLoader workers so resume with
        idle_frac>0 and workers>0 replays the same idle rows.
        """
        n = self.batch_size
        idx = torch.multinomial(self.weights, n, replacement=True, generator=self.gen)
        batch = idx.tolist()
        k = int(round(n * self.idle_frac)) if self.n_idle else 0
        if k > 0:
            jj = torch.randint(0, self.n_idle, (k,), generator=self.gen).tolist()
            for pos, j in enumerate(jj):
                batch[pos] = self.base + int(j)
        return batch

    def __iter__(self):
        for _ in range(self.skip):
            self._draw_batch()
        for _ in range(self.num_batches):
            yield self._draw_batch()

    def __len__(self):
        return self.num_batches


class ShardDataset(WindowDataset):
    """Backwards-compatible wrapper: same valid windows, uniform weights."""

    def __init__(self, root, context=8, target=4, samples_per_shard=64, split="train",
                 valid_root=None, actions_root=None):
        super().__init__(root, context=context, target=target, files_split=split,
                         valid_root=valid_root, valid_split=split,
                         actions_root=actions_root, use_event_weights=False,
                         use_dedup=False)


def load_clip(path):
    """Return a contiguous uint8 clip ``(T, H, W, 3)`` for eval/sampling."""
    return np.asarray(np.load(path, mmap_mode="r"))
