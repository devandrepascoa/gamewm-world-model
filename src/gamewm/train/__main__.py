"""Entry point: ``python -m gamewm.train --config configs/supertux.yaml``."""

import argparse

import yaml

from gamewm.train.loop import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/supertux.yaml")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--ckpt-every", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.steps is not None:
        cfg["train"]["steps"] = args.steps
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.out is not None:
        cfg["train"]["out"] = args.out
    if args.eval_every is not None:
        cfg["train"]["eval_every"] = args.eval_every
    if args.ckpt_every is not None:
        cfg["train"]["ckpt_every"] = args.ckpt_every
    if args.workers is not None:
        cfg["data"]["workers"] = args.workers
    train(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
