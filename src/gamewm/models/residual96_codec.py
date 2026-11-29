"""Fit and verify the lossless RGB8 residual codec from goal v8."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gamewm.data.native96 import Native96

RMS_FLOOR = 0.04


def rgb_float(rgb):
    return rgb.float().mul(2 / 255).sub(1)


def rgb8(rgb):
    return rgb.clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8)


def manifest_digest(dataset):
    return hashlib.sha256((dataset.data / "manifest.json").read_bytes()).hexdigest()


class ResidualCodec(nn.Module):
    """Rows of basis are orthonormal eigenvectors ordered by descending RMS."""

    def __init__(self, basis, rms):
        super().__init__()
        basis = torch.as_tensor(basis, dtype=torch.float32)
        rms = torch.as_tensor(rms, dtype=torch.float32, device=basis.device)
        if (basis.shape != (12, 12) or rms.shape != (12,)
                or not torch.isfinite(rms).all() or (rms < 0).any()):
            raise ValueError("Invalid residual codec basis or RMS")
        torch.testing.assert_close(basis @ basis.T, torch.eye(12, device=basis.device),
                                   rtol=0, atol=1e-6)
        self.register_buffer("basis", basis)
        self.register_buffer("rms", rms)

    @property
    def scale(self):
        return 2 * self.rms.clamp_min(RMS_FLOOR)

    def encode(self, target, last):
        return self.encode_difference(rgb_float(target) - rgb_float(last))

    def encode_difference(self, difference):
        with torch.autocast(device_type=difference.device.type, enabled=False):
            patches = F.pixel_unshuffle(difference.float(), 2).movedim(1, -1)
            return ((patches @ self.basis.T) / self.scale).movedim(-1, 1)

    def decode(self, residual, last):
        with torch.autocast(device_type=residual.device.type, enabled=False):
            patches = (residual.float().movedim(1, -1) * self.scale) @ self.basis
            return rgb8(F.pixel_shuffle(patches.movedim(-1, 1), 2) + rgb_float(last))

    def report(self):
        return {
            "component_rms": self.rms.tolist(),
            "floor_components_zero_based": (self.rms <= RMS_FLOOR).nonzero().flatten().tolist(),
            "rms_floor": RMS_FLOOR,
        }


def fit_codec(train):
    """Stream all valid adjacent training pairs, equally weighted with their mirrors."""
    if train.split != "train" or train.valid_dir != "valid":
        raise ValueError("Codec fitting requires the native train split and train validity mask")
    gram = np.zeros((12, 12), dtype=np.float64)
    blocks = 0
    for run, name in enumerate(train.names):
        mask = train._valid(name, "valid") & ~train._valid(name, "valid_val")
        starts = np.flatnonzero(mask[:-1] & mask[1:])
        shard = train.shard(run)
        for chunk in range(0, starts.size, 32):
            indices = starts[chunk:chunk + 32]
            diff = shard[indices + 1].astype(np.float64) - shard[indices]
            patches = diff.reshape(-1, 32, 2, 48, 2, 3).transpose(0, 1, 3, 5, 2, 4)
            patches = patches.reshape(-1, 12)
            gram += patches.T @ patches
            blocks += len(patches)
    if blocks == 0:
        raise RuntimeError("No valid adjacent training pairs for the residual codec")
    # A whole-frame horizontal flip reverses the block columns and swaps each
    # block's two pixel columns. The aggregate Gram only needs the latter.
    mirror = np.arange(12).reshape(3, 2, 2)[..., ::-1].ravel()
    moment = (gram + gram[np.ix_(mirror, mirror)]) * ((2 / 255) ** 2 / (2 * blocks))
    eigenvalues, eigenvectors = np.linalg.eigh(moment)
    order = np.argsort(eigenvalues)[::-1]
    basis = eigenvectors[:, order].T
    signs = np.sign(basis[np.arange(12), np.abs(basis).argmax(axis=1)])
    rms = np.sqrt(eigenvalues[order].clip(min=0))
    return ResidualCodec(basis * signs[:, None], rms), blocks // (32 * 48)


def self_test(codec, heldout, batch=32):
    """Check every adjacent pair of held-out native windows and their mirrors."""
    if heldout.split != "test" or batch <= 0:
        raise ValueError("Codec self-test requires a positive batch from the native test split")
    windows = heldout.sample_clip(batch, np.random.default_rng(807), length=5)
    frames = np.stack([heldout.shard(run)[start:start + 5]
                       for run, start in zip(windows.run_ids, windows.starts)])
    frames = torch.from_numpy(frames).permute(0, 1, 4, 2, 3).to(codec.basis.device)
    for pixels in (frames, frames.flip(-1)):
        last = pixels[:, :-1].flatten(0, 1)
        target = pixels[:, 1:].flatten(0, 1)
        restored = codec.decode(codec.encode(target, last), last)
        if not torch.equal(restored, target):
            raise RuntimeError("Residual codec failed exact held-out RGB8 round trip")
    return {"heldout_windows": batch, "exact_pairs_with_flips": batch * 8, **codec.report()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train = Native96(root=args.root)
    codec, pairs = fit_codec(train)
    report = self_test(codec, Native96("test", "train", root=train.root))
    state = {"codec": codec.state_dict(), "manifest_sha256": manifest_digest(train),
             "fit_pairs": pairs, "self_test": report}
    with args.out.open("xb") as stream:
        torch.save(state, stream)
    print(json.dumps({"fit_pairs": pairs, **report}), flush=True)


if __name__ == "__main__":
    main()
