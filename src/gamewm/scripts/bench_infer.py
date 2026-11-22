"""Benchmark inference latency for the playable pipeline.

    python -m gamewm.scripts.bench_infer --ckpt data/ckpt/l1_act2_pilot/ema.pt
"""

import argparse
import time

import torch

from gamewm.train.loop import build_model
from gamewm.platform import describe, get_device, require_accelerator, sync


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--context", type=int, default=16)
    ap.add_argument("--target", type=int, default=4)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--batch", type=int, default=1)
    args = ap.parse_args()

    dev = require_accelerator("bench_infer")
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg = ck["cfg"]
        model = build_model(cfg).to(dev)
        model.load_state_dict(ck.get("ema") or ck["model"])
    else:
        cfg = {"data": {"context": args.context, "target": args.target},
               "model": {"res": [36, 48], "patch": [4, 6, 6], "dim": 256,
                         "depth": 8, "heads": 4, "in_ch": 9, "action_embed": True}}
        model = build_model(cfg).to(dev)
    model.eval()
    if args.compile:
        model = torch.compile(model)

    C, T = cfg["data"]["context"], cfg["data"]["target"]
    x = torch.randn((args.batch, 9, C + T, 36, 48), device=dev)
    t = torch.rand(args.batch, device=dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
        for _ in range(5):
            model(x, t)
        sync(dev)
        s = time.time()
        for _ in range(30):
            model(x, t)
        sync(dev)
        fwd = (time.time() - s) / 30 * 1000

        from gamewm.diffusion.flow import sample_chunk
        ctx = torch.randn((args.batch, 3, C, 36, 48), device=dev)
        act = torch.zeros(args.batch, T, dtype=torch.long, device=dev)
        for steps in (1, 2, 4, 8, 15):
            sample_chunk(model, ctx, steps=steps, actions=act)
            sync(dev)
            s = time.time()
            for _ in range(5):
                sample_chunk(model, ctx, steps=steps, actions=act)
            sync(dev)
            ms = (time.time() - s) / 5 * 1000
            print(f"steps={steps:2d} chunk={ms:6.1f} ms")
        print(f"forward batch{args.batch}: {fwd:.2f} ms | tokens {(C+T)//4 * 6 * 8}")


if __name__ == "__main__":
    main()
