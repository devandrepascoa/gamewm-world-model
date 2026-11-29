"""One loader/sampler interface for both architectures, so every evaluator scores either checkpoint.

The gates in goal v6 must compare a diffusion-forcing transformer against the EDM U-Net parent on the
same instrument, so the evaluators need a single call: given 4 clean context frames and 5 action slots,
produce the next frame. ``load_net`` returns an adapter with that method regardless of checkpoint type.
"""
from __future__ import annotations

import hashlib
from pickle import UnpicklingError
from pathlib import Path

import torch

from gamewm.models import edm96
from gamewm.train import edm96_train as T

SIGMA_MIN, SIGMA_MAX, RHO = 0.002, 5.0, 7.0


def _is_dit(ck) -> bool:
    return "ema" in ck and any(k.startswith("embed.weight") for k in ck["ema"].keys())


class UNetNet:
    kind = "unet"

    def __init__(self, ck, dev):
        self.model = T.FiveSlotDenoiser(edm96.make_denoiser_config()).to(dev)
        self.model.load_state_dict({k: v.to(dev) for k, v in (ck.get("ema") or ck["model"]).items()})
        self.model.eval()
        self.sampler = edm96.build_sampler(self.model, steps=3)
        self.step = ck.get("step")

    @torch.no_grad()
    def next(self, obs, slots, noise_seed=0, steps=3):
        return edm96.sample_next_frame(self.model, self.sampler, obs, slots, noise_seed=noise_seed)


class DitSampler:
    """3-step Euler around a diffusion-forcing transformer (no checkpoint needed)."""

    kind = "dit96"

    def __init__(self, model):
        self.model = model
        self.step = None

    @torch.no_grad()
    def next(self, obs, slots, noise_seed=0, steps=3, init="unit"):
        return _dit_next(self.model, obs, slots, noise_seed, steps, init)


class DiTNet(DitSampler):
    def __init__(self, ck, dev):
        from gamewm.models.dit96 import DiffForcingTransformer
        m = DiffForcingTransformer().to(dev)
        m.load_state_dict({k: v.to(dev) for k, v in (ck.get("ema") or ck["model"]).items()})
        m.eval()
        super().__init__(m)
        self.step = ck.get("step")


@torch.no_grad()
def _dit_next(model, obs, slots, noise_seed=0, steps=3, init="unit"):
    """3-step Euler from 4 clean context frames. obs (1,4,3,H,W); slots (1,5)."""
    if True:
        dev = obs.device
        b = obs.shape[0]
        gen = torch.Generator(device=dev); gen.manual_seed(int(noise_seed))
        idx = torch.arange(steps, device=dev, dtype=torch.float32)
        t = (SIGMA_MAX ** (1 / RHO) + idx / max(steps - 1, 1) *
             (SIGMA_MIN ** (1 / RHO) - SIGMA_MAX ** (1 / RHO))) ** RHO
        t = torch.cat([t, torch.zeros(1, dtype=torch.float32, device=dev)])
        _eps = torch.randn(obs[:, -1].shape, device=dev, generator=gen)
        if init == "unit":
            x = _eps                      # what the vendored U-Net sampler does
        elif init == "sigma":
            x = _eps * t[0]               # standard EDM: x ~ N(0, sigma_max^2)
        else:
            x = obs[:, -1] + _eps * t[0]  # last-frame anchored (the previous transformer default)
        ctx_sig = torch.full((b, obs.shape[1]), SIGMA_MIN, device=dev)
        for i in range(steps):
            sig = torch.cat([ctx_sig, t[i].reshape(1, 1).expand(b, 1)], dim=1)
            full = torch.cat([obs, x.unsqueeze(1)], dim=1)
            d = model.denoise(full, sig, slots)[:, -1]
            x = x + (t[i + 1] - t[i]) * (x - d) / t[i]
        return x          # (B,3,H,W) to match edm96.sample_next_frame


def codec_sha256(weights):
    digest = hashlib.sha256()
    for name, value in sorted(weights.items()):
        header = repr((name, str(value.dtype), tuple(value.shape))).encode()
        digest.update(len(header).to_bytes(4, "big"))
        digest.update(header)
        data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(data.numpy())
    return digest.hexdigest()


class VAENet:
    kind = "vae96_world"

    def __init__(self, state, dev, *, path, manifest=None, codec_path=None, expected_codec_sha=None):
        from gamewm.models.vae96 import KIND as CODEC_KIND
        from gamewm.models.vae96_world import restore_world

        saved_manifest = state.get("manifest_sha256")
        if not saved_manifest or (manifest is not None and saved_manifest != manifest):
            raise ValueError("VAE96 checkpoint manifest hash mismatch")
        if not state.get("codec"):
            raise ValueError("VAE96 world checkpoint is missing its frozen codec")
        self.codec_sha256 = codec_sha256(state["codec"])
        declared = state.get("codec_sha256")
        for expected in (declared, expected_codec_sha):
            if expected is not None and self.codec_sha256 != expected.lower():
                raise ValueError("VAE96 embedded codec SHA-256 mismatch")
        if codec_path is None and expected_codec_sha is None:
            codec_path = path.parent.parent / "vae96" / "codec.pt"
        if codec_path is not None:
            export = torch.load(codec_path, map_location="cpu", weights_only=True)
            if (export.get("kind") != CODEC_KIND or export.get("manifest_sha256") != saved_manifest
                    or export.get("step") != state.get("codec_step")):
                raise ValueError("VAE96 codec export kind, manifest hash or step mismatch")
            if not export.get("codec") or codec_sha256(export["codec"]) != self.codec_sha256:
                raise ValueError("VAE96 embedded codec hash differs from the trusted export")
        self.model, self.codec, self.step = restore_world(state, dev)

    def next_rgb8(self, obs, slots, noise_seed=0, steps=None):
        from gamewm.models.vae96_world import DEPLOY_EVALUATIONS, next_frame

        generator = torch.Generator(device=obs.device).manual_seed(int(noise_seed))
        return next_frame(self.model, self.codec, obs, slots, generator,
                          check_finite=True, evaluations=DEPLOY_EVALUATIONS if steps is None else steps)

    def next(self, obs, slots, noise_seed=0, steps=None):
        from gamewm.models.residual96_codec import rgb8, rgb_float

        if obs.dtype == torch.uint8:
            return self.next_rgb8(obs, slots, noise_seed, steps)
        return rgb_float(self.next_rgb8(rgb8(obs), slots, noise_seed, steps))


def load_vae_net(ckpt, dev, *, manifest=None, codec_path=None, expected_checkpoint_sha=None,
                 expected_codec_sha=None):
    path = Path(ckpt)
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if expected_checkpoint_sha is None and sidecar.is_file():
        fields = sidecar.read_text().split()
        if not fields:
            raise ValueError("Empty VAE96 checkpoint SHA-256 sidecar")
        expected_checkpoint_sha = fields[0]
    # Hash and load the same inode while the training process may replace latest.pt.
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if expected_checkpoint_sha is not None and digest != expected_checkpoint_sha.lower():
            raise ValueError("VAE96 checkpoint SHA-256 mismatch")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("kind") != VAENet.kind:
        raise ValueError("Expected a VAE96 world checkpoint with EMA and frozen codec")
    net = VAENet(state, dev, path=path, manifest=manifest, codec_path=codec_path,
                 expected_codec_sha=expected_codec_sha)
    net.checkpoint_sha256 = digest
    net.checkpoint_hash_verified = expected_checkpoint_sha is not None
    return net


def load_net(ckpt, dev):
    path = Path(ckpt)
    try:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except (UnpicklingError, RuntimeError):
        state = T.load_checkpoint(path, dev)
    if isinstance(state, dict) and state.get("kind") == VAENet.kind:
        del state
        return load_vae_net(path, dev)
    if not isinstance(state, dict) or "model" not in state:
        raise ValueError(f"Checkpoint is missing model weights: {path}")
    return DiTNet(state, dev) if _is_dit(state) else UNetNet(state, dev)


def patch_evaluator(path: Path):
    """Rewrite one evaluator to use load_net/net.next instead of the U-Net-only construction."""
    s = Path(path).read_text()
    if "load_net" in s:
        return False
    old_build = """    ck = T.load_checkpoint(Path(args.ckpt), dev)
    model = T.FiveSlotDenoiser(edm96.make_denoiser_config()).to(dev)
    model.load_state_dict({k: v.to(dev) for k, v in (ck.get("ema") or ck["model"]).items()})
    model.eval()
    sampler = edm96.build_sampler(model, steps=3)"""
    new_build = """    from gamewm.models.loader96 import load_net
    net = load_net(args.ckpt, dev)
    print("[eval] arch %s step %s" % (net.kind, net.step))"""
    if old_build in s:
        s = s.replace(old_build, new_build)
    s = s.replace("ckpt %s step %s\" % (Path(args.ckpt).name, ck.get(\"step\"))",
                  "ckpt %s arch %s step %s\" % (Path(args.ckpt).name, net.kind, net.step)")
    # call sites
    import re
    s = re.sub(r"edm96\.sample_next_frame\(model, sampler, obs, slots, noise_seed=([^)]+)\)",
               r"net.next(obs, slots, \1)", s)
    s = re.sub(r"edm96\.sample_next_frame\(model, sampler, obs,\s*\n\s*torch\.tensor\(\[aids\], dtype=torch\.long, device=dev\),\s*\n\s*noise_seed=([^)]+)\)",
               r"net.next(obs, torch.tensor([aids], dtype=torch.long, device=dev), \1)", s)
    Path(path).write_text(s)
    return True
