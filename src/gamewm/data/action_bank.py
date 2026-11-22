"""Balanced real action-branch windows mined from the cached engine bank."""
import numpy as np
import torch

BRANCHES = (
    ("left", 0b000001),
    ("right", 0b000010),
    ("jump", 0b000100),
    ("noop", 0b000000),
)


class ActionBankDataset:
    """Random windows: real 16-frame prefix followed by a 60-frame constant-action branch.

    Window layout matches training: context C frames then target T frames; the
    action logged at frame f drives the transition f -> f+1, so target actions
    are act[C-1:C-1+T].  For offset 0 the last context frame is the real prefix
    settle frame (NOOP); all target frames lie inside the branch clip.
    """

    def __init__(self, npz_path, context=16, target=4, holdout_from=48, seed=0,
                 holdout_frac=0.2, holdout_groups=None):
        z = np.load(npz_path, allow_pickle=True)
        self.ctx = torch.from_numpy(np.asarray(z["ctx"]))
        self.branches = {}
        for name, mask in BRANCHES:
            key = f"frames_{name}"
            if key in z:
                self.branches[name] = (torch.from_numpy(np.asarray(z[key])), mask)
        self.n_states = int(self.ctx.shape[0])
        # GROUP-AWARE SPLIT: duplicate/near-identical settled states must stay on
        # one side of the split, otherwise "held-out" scoring can leak training
        # states.  audit_group is written by bank_audit.
        if "audit_group" in z.files:
            groups = np.asarray(z["audit_group"], np.int64)
            if groups.shape[0] != self.n_states:
                raise ValueError("audit_group must be aligned to filtered bank rows")
            has_groups = True
        else:
            groups = np.arange(self.n_states, dtype=np.int64)
            has_groups = False
        self.groups = groups
        uniq = sorted({int(g) for g in groups})
        if not has_groups:
            # unaudited bank: fall back to the explicit id cutoff, never train all
            self.train_ids = [i for i in range(self.n_states)
                              if i < int(holdout_from)]
            self.train_groups = uniq
            self.holdout_groups = set(int(g) for g in groups[int(holdout_from):])
            if not self.train_ids:
                raise ValueError("action bank: no training rows under holdout_from; "
                                 "refusing to train on held-out states")
        else:
            if holdout_groups is None:
                n_hold = max(1, int(round(len(uniq) * float(holdout_frac)))) \
                    if len(uniq) > 1 else 0
                holdout_groups = uniq[-n_hold:] if n_hold else []
            self.holdout_groups = set(int(g) for g in holdout_groups)
            self.train_groups = [g for g in uniq if g not in self.holdout_groups]
            self.train_ids = [i for i in range(self.n_states)
                              if int(groups[i]) in self.train_groups]
            if not self.train_ids:
                raise ValueError("action bank: group split leaves no training rows; "
                                 "refusing to train on held-out groups")
        self.items = [(i, name) for i in self.train_ids for name in self.branches]
        self.C, self.T = int(context), int(target)
        self.win = self.C + self.T
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.items)

    def _one(self):
        i, name = self.items[int(self.rng.integers(len(self.items)))]
        frames, mask = self.branches[name]
        full = torch.cat([self.ctx[i], frames[i]], 0)  # (76,36,48,3)
        n = full.shape[0]
        if self.rng.random() < 0.5:
            o = 0  # real prefix as context, first target frames at action onset
        else:
            o = int(self.rng.integers(1, n - self.win + 1))
        win = full[o:o + self.win]
        act = np.zeros(self.win, dtype=np.int64)
        for j in range(self.C - 1, self.C - 1 + self.T):
            if j == self.C - 1 and o == 0:
                act[j] = 0  # transition from prefix settle frame into branch
            else:
                act[j] = mask
        img = win.permute(3, 0, 1, 2).float() / 127.5 - 1.0
        return img, torch.from_numpy(act)

    def sample(self, n):
        imgs, acts = [], []
        for _ in range(int(n)):
            a, b = self._one()
            imgs.append(a)
            acts.append(b)
        return torch.stack(imgs), torch.stack(acts)
