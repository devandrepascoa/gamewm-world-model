"""Balanced real action-branch windows mined from the cached engine bank.

FAIL CLOSED: an audited bank is required (audit_group present and aligned), a
present sidecar manifest must match the bank sha256, and the group-aware split
raises instead of silently training on held-out groups.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

BRANCHES = (
    ("left", 0b000001),
    ("right", 0b000010),
    ("jump", 0b000100),
    ("noop", 0b000000),
)
_MASK = dict(BRANCHES)
_MANIFEST_SUFFIXES = (".frozen.json", ".json", "_distinct.json")


def sidecar_candidates(path):
    """Actual writer path first: audit writes `<bank>.npz.frozen.json`."""
    p = Path(path)
    return [Path(str(p) + ".frozen.json"), Path(str(p) + ".json"),
            p.with_name(p.stem + "_distinct.json")]
_PAIR_CYCLE = (("left", "right"), ("left", "right"), ("jump", "noop"))


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ActionBankDataset:
    """Random windows: real 16-frame prefix followed by a 60-frame constant-action branch.

    Window layout matches training: context C frames then target T frames; the
    action logged at frame f drives the transition f -> f+1, so target actions
    are act[C-1:C-1+T].  For offset 0 the last context frame is the real prefix
    settle frame (NOOP); all target frames lie inside the branch clip.
    """

    def __init__(self, npz_path, context=16, target=4, holdout_from=48, seed=0,
                 holdout_frac=0.2, holdout_groups=None):
        path = Path(npz_path)
        z = np.load(path, allow_pickle=True)
        if "audit_group" not in z.files:
            raise ValueError(
                f"action bank {path} has no audit_group (unaudited/legacy bank); "
                "run bank_audit and use the audited distinct bank")
        groups = np.asarray(z["audit_group"], np.int64)
        self.ctx = torch.from_numpy(np.asarray(z["ctx"]))
        self.n_states = int(self.ctx.shape[0])
        if groups.shape[0] != self.n_states:
            raise ValueError("audit_group is not aligned to the bank rows")
        # sidecar manifest integrity (if one is present)
        for mp in sidecar_candidates(path):
            if not mp.exists():
                continue
            man = json.loads(mp.read_text())
            want = man.get("sha256")
            if not want:
                raise ValueError(f"sidecar manifest {mp} has no sha256")
            if want != _sha256(path):
                raise ValueError(f"sidecar manifest {mp} sha256 does not match bank")
            break
        self.branches = {}
        for name, mask in BRANCHES:
            key = f"frames_{name}"
            if key in z:
                self.branches[name] = (torch.from_numpy(np.asarray(z[key])), mask)
        uniq = sorted({int(g) for g in groups})
        if holdout_groups is None:
            n_hold = max(1, int(round(len(uniq) * float(holdout_frac)))) \
                if len(uniq) > 1 else 0
            holdout_groups = uniq[-n_hold:] if n_hold else []
        self.holdout_groups = set(int(g) for g in holdout_groups)
        self.train_groups = [g for g in uniq if g not in self.holdout_groups]
        self.train_ids = [i for i in range(self.n_states)
                          if int(groups[i]) in self.train_groups]
        if not self.train_ids:
            raise ValueError("group split leaves no training rows; refusing to "
                             "train on held-out groups")
        self.items = [(i, name) for i in self.train_ids for name in self.branches]
        self.C, self.T = int(context), int(target)
        self.win = self.C + self.T
        self.rng = np.random.default_rng(seed)
        self.last_matched = []
        self._pair_idx = 0   # persists across sample_matched calls

    def __len__(self):
        return len(self.items)

    def _actions(self, mask, offset):
        act = np.zeros(self.win, dtype=np.int64)
        for j in range(self.C - 1, self.C - 1 + self.T):
            act[j] = 0 if (j == self.C - 1 and offset == 0) else mask
        return torch.from_numpy(act)

    def _clip(self, state, name, offset):
        frames, mask = self.branches[name]
        full = torch.cat([self.ctx[state], frames[state]], 0)
        win = full[offset:offset + self.win]
        img = win.permute(3, 0, 1, 2).float() / 127.5 - 1.0
        return img, self._actions(mask, offset)

    def _offset(self, n_full):
        if self.rng.random() < 0.6:  # >=50% of pairs share the real fork context
            return 0
        return int(self.rng.integers(1, n_full - self.win + 1))

    def sample(self, n):
        imgs, acts = [], []
        for _ in range(int(n)):
            i, name = self.items[int(self.rng.integers(len(self.items)))]
            n_full = int(self.ctx[i].shape[0]) + int(self.branches[name][0][i].shape[0])
            a, b = self._clip(i, name, self._offset(n_full))
            imgs.append(a)
            acts.append(b)
        return torch.stack(imgs), torch.stack(acts)

    def sample_matched(self, n, pairs=None, return_meta=False):
        """Matched-state pairs: same bank row, same window offset, same draws.

        Default pair allocation cycles LR, LR, JN (so >=50% LEFT/RIGHT pairs);
        the LEFT and RIGHT members differ only in their target action masks.
        """
        n = int(n)
        cycle = pairs or _PAIR_CYCLE
        imgs, acts = [], []
        self.last_matched = []
        k = 0
        while k < n:
            tags = cycle[self._pair_idx % len(cycle)]
            pair_idx = self._pair_idx
            self._pair_idx += 1
            state = int(self.train_ids[int(self.rng.integers(len(self.train_ids)))])
            name0 = tags[0]
            n_full = int(self.ctx[state].shape[0]) + int(self.branches[name0][0][state].shape[0])
            # >=50% of pairs MUST fork at the real prefix context: every odd
            # pair is forced to offset 0; the rest draw randomly.
            if pair_idx % 2 == 1 or self.rng.random() < 0.5:
                o = 0
            else:
                o = int(self.rng.integers(1, n_full - self.win + 1))
            for name in tags:
                if k >= n:
                    break
                img, act = self._clip(state, name, o)
                imgs.append(img)
                acts.append(act)
                self.last_matched.append({"state": state, "offset": o,
                                          "branch": name, "mask": int(_MASK[name])})
                k += 1
        out = torch.stack(imgs), torch.stack(acts)
        return (*out, self.last_matched) if return_meta else out
