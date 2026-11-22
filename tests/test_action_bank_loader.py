"""CPU tests for the fail-closed, group-aware, matched-pair action-bank loader."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gamewm.data.action_bank import ActionBankDataset  # noqa: E402

H, W = 36, 48


def make_bank(n=12, groups=None):
    rng = np.random.default_rng(0)
    ctx = rng.integers(0, 255, (n, 16, H, W, 3), np.uint8)
    frames = {tag: rng.integers(0, 255, (n, 60, H, W, 3), np.uint8)
              for tag in ("left", "right", "jump", "noop")}
    meta = {"states": n, "branch_len": 60, "context": 16, "px_per_unit": 0.15}
    bank = {"ctx": ctx, "meta": np.array(json.dumps(meta)),
            "audit_group": np.asarray(groups if groups is not None
                                      else list(range(n)), np.int64)}
    for tag, arr in frames.items():
        bank[f"frames_{tag}"] = arr
    return bank


def save(tmp_path, bank, name="bank.npz"):
    p = tmp_path / name
    np.savez_compressed(p, **bank)
    return p


def test_matched_pairs_share_state_and_offset_but_differ_in_mask(tmp_path):
    ds = ActionBankDataset(str(save(tmp_path, make_bank())), seed=1)
    imgs, acts, meta = ds.sample_matched(8, return_meta=True)
    assert imgs.shape[0] == acts.shape[0] == 8
    # consecutive pairs: same row, same offset, different branch/mask
    for k in range(0, 8, 2):
        a, b = meta[k], meta[k + 1]
        assert a["state"] == b["state"]
        assert a["offset"] == b["offset"]
        assert a["branch"] != b["branch"]
        assert a["mask"] != b["mask"]
        assert not torch.equal(acts[k], acts[k + 1])
    # at least half the pairs fork from the real prefix context (offset 0)
    offsets = [meta[k]["offset"] for k in range(0, len(meta), 2)]
    assert sum(o == 0 for o in offsets) >= len(offsets) / 2


def test_odd_n_handles_leftover_slot(tmp_path):
    ds = ActionBankDataset(str(save(tmp_path, make_bank())), seed=2)
    imgs, acts, meta = ds.sample_matched(7, return_meta=True)
    assert imgs.shape[0] == 7
    assert len(meta) == 7
    # first six are three pairs; the seventh is a single slot
    for k in range(0, 6, 2):
        assert meta[k]["state"] == meta[k + 1]["state"]


def test_fail_closed_on_missing_audit_group(tmp_path):
    bank = make_bank()
    del bank["audit_group"]
    with pytest.raises(ValueError, match="audit_group"):
        ActionBankDataset(str(save(tmp_path, bank)))


def test_fail_closed_on_manifest_sha_mismatch(tmp_path):
    p = save(tmp_path, make_bank())
    (tmp_path / "bank.npz.frozen.json").write_text(json.dumps({"sha256": "0" * 64}))
    with pytest.raises(ValueError, match="sha256"):
        ActionBankDataset(str(p))


def test_matching_manifest_passes(tmp_path):
    import hashlib
    p = save(tmp_path, make_bank())
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    (tmp_path / "bank.npz.frozen.json").write_text(json.dumps({"sha256": sha}))
    ds = ActionBankDataset(str(p))
    assert len(ds.train_ids) > 0


def test_group_aware_split_excludes_held_out_groups(tmp_path):
    groups = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    ds = ActionBankDataset(str(save(tmp_path, make_bank(groups=groups))),
                           holdout_frac=1 / 3, seed=3)
    assert ds.holdout_groups, "expected a nonempty held-out group set"
    held = set(ds.holdout_groups)
    assert not any(int(groups[i]) in held for i in ds.train_ids)
    assert len(ds.train_ids) == 8


def test_empty_train_split_fails_closed(tmp_path):
    groups = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    with pytest.raises(ValueError, match="held-out"):
        ActionBankDataset(str(save(tmp_path, make_bank(groups=groups))),
                          holdout_groups=[0, 1, 2, 3, 4, 5])


def test_backward_compatible_sample(tmp_path):
    ds = ActionBankDataset(str(save(tmp_path, make_bank())), seed=4)
    imgs, acts = ds.sample(6)
    assert imgs.shape[0] == 6 and acts.shape[0] == 6
    assert imgs.shape[1] == 3
    assert acts.shape[1] == ds.win
