"""Native training window pools and bounded RGB8 staging for goal v8."""
from dataclasses import dataclass

import numpy as np
import torch

MIRROR_ACTION = np.array([0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7])


@dataclass
class Pool:
    runs: np.ndarray
    starts: np.ndarray
    changes: dict
    motion: np.ndarray

    def sample(self, count, rng):
        uniform, change, motion = rng.multinomial(count, (0.7, 0.2, 0.1))
        by_action = tuple(self.changes.values())
        selections = [rng.integers(len(self.starts), size=uniform),
                      rng.choice(self.motion, size=motion)]
        for bucket, size in zip(by_action, rng.multinomial(change, np.full(len(by_action), 1 / len(by_action)))):
            selections.append(rng.choice(bucket, size=size))
        indices = np.concatenate(selections)
        rng.shuffle(indices)
        return zip(self.runs[indices], self.starts[indices])


def build_pools(dataset, lengths=(5, 6, 7)):
    """Audit eligible runs, action changes and within-run top motion for each length."""
    if dataset.split != "train" or dataset.valid_dir != "valid":
        raise ValueError("History pools require the native train split and train validity mask")
    eligible = {length: dataset._pool(length, "valid") for length in lengths}
    parts = {length: [] for length in eligible}
    for run, name in enumerate(dataset.names):
        # Measure each final pair once across all lengths.
        per_length = {}
        val = np.r_[0, dataset._valid(name, "valid_val").cumsum()]
        for length, (runs, starts) in eligible.items():
            lo, hi = runs.searchsorted((run, run + 1))
            starts = starts[lo:hi]
            per_length[length] = starts[val[starts + length] == val[starts]]
        smaller = [starts + length - 2 for length, starts in per_length.items()]
        pairs = np.unique(np.concatenate(smaller))
        if not len(pairs):
            continue
        shard = dataset.shard(run)
        motion = np.empty(len(pairs), dtype=np.int64)
        for offset in range(0, len(pairs), 64):
            sl = slice(offset, offset + 64)
            indices = pairs[sl]
            diff = shard[indices + 1].astype(np.int16) - shard[indices]
            motion[sl] = np.abs(diff, out=diff).sum(axis=(1, 2, 3))
        actions = dataset.actions(run)
        for length, starts in per_length.items():
            if not len(starts):
                continue
            pair_indices = starts + length - 2
            # RGB sum ranks exactly like mean since all frames have the same size.
            scores = motion[pairs.searchsorted(pair_indices)]
            # Resolve ties chronologically within a run and keep ceil(n / 10).
            ranks = np.argsort(-scores, kind="stable")[:(len(starts) + 9) // 10]
            ids = np.where(actions[pair_indices] != actions[pair_indices - 1],
                           actions[pair_indices], -1)
            parts[length].append((run, starts, ids, ranks))
    pools, audit = {}, {}
    for length, entries in parts.items():
        if not entries:
            raise RuntimeError(f"No eligible {length}-frame training windows")
        runs, starts, labels, high = [], [], [], []
        offset = 0
        for run, indices, ids, top in entries:
            runs.append(np.full(len(indices), run, dtype=np.int32))
            starts.append(indices)
            labels.append(ids)
            high.append(top + offset)
            offset += len(indices)
        labels = np.concatenate(labels)
        changes = {int(i): np.flatnonzero(labels == i) for i in np.unique(labels) if i >= 0}
        if not changes:
            raise RuntimeError(f"No final destination action changes in the {length}-frame training pool")
        pool = Pool(np.concatenate(runs), np.concatenate(starts), changes, np.concatenate(high))
        pools[length] = pool
        audit[f"length_{length}"] = {"eligible": len(pool.starts), "runs": len(entries),
                                     "final_action_changes": {i: len(ix) for i, ix in changes.items()},
                                     "top_motion": len(pool.motion)}
    return pools, audit


class Staging:
    """One pinned slab reused after the preceding synchronized update."""
    def __init__(self, dataset, pools, batch, max_length=7):
        self.dataset, self.pools = dataset, pools
        self.frames = torch.empty((batch, max_length, 3, 64, 96), dtype=torch.uint8, pin_memory=True)
        self.slots = torch.empty((batch, max_length), dtype=torch.int64, pin_memory=True)

    def fill(self, offset, count, length, rng):
        frames = self.frames[offset:offset + count, :length]
        slots = self.slots[offset:offset + count, :length]
        out, ids = frames.numpy(), slots.numpy()
        flips = rng.random(count) < 0.5
        for row, (run, start) in enumerate(self.pools[length].sample(count, rng)):
            pixels = self.dataset.shard(run)[start:start + length]
            act = self.dataset.actions(run)[start - 1:start + length - 1]
            if flips[row]:
                pixels = pixels[:, :, ::-1]
                act = MIRROR_ACTION[act]
            out[row] = pixels.transpose(0, 3, 1, 2)
            ids[row] = act
        return frames, slots

    def clip(self, offset, count, length, rng):
        return tuple(t.cuda(non_blocking=True) for t in self.fill(offset, count, length, rng))

    def prepare(self, counts, rng):
        clean, corrupt, one, two = counts
        ordinary = clean + corrupt
        clips = [self.fill(0, ordinary, 5, rng)]
        if one + two:
            clips.extend((self.fill(ordinary, one, 6, rng),
                          self.fill(ordinary + one, two, 7, rng)))
        return clips
