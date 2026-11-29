"""Play goal v8 at 16 Hz, or measure batch-one sampler plus RGB8 decode latency."""
import argparse
import json
from pathlib import Path

import torch

from gamewm.data.native96 import Native96
from gamewm.models.residual96_world import latency, load_world, next_frame
from gamewm.train.residual96_eval import frozen_rollout
from gamewm.train.residual96_runtime import ThermalGuard


def play(model, codec, frames, slots, step, guard):
    import pygame
    from gamewm.scripts.edm_play import held_to_action_id

    pygame.init()
    try:
        display = pygame.display.set_mode((96 * 6, 64 * 6))
        pygame.display.set_caption(f"SuperTux residual world model · step {step:,}")
        clock = pygame.time.Clock()
        keys = {pygame.K_LEFT: "left", pygame.K_RIGHT: "right",
                pygame.K_SPACE: "jump", pygame.K_a: "action"}
        rng = torch.Generator(device="cuda").manual_seed(1234)
        history = frames
        commands = slots.clone()
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    return
            held = pygame.key.get_pressed()
            commands[:, -1] = held_to_action_id({name for key, name in keys.items() if held[key]})
            with guard.burst():
                frame = next_frame(model, codec, history, commands, rng)
                history = torch.cat((history[:, 1:], frame[:, None]), dim=1)
                commands[:, :-1] = commands[:, 1:].clone()
                pixels = frame[0].permute(2, 1, 0).contiguous().cpu().numpy()
            screen = pygame.surfarray.make_surface(pixels)
            display.blit(pygame.transform.scale(screen, display.get_size()), (0, 0))
            pygame.display.flip()
            clock.tick(16)
    finally:
        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--play", action="store_true", help="open the live action-controlled demo after timing")
    args = parser.parse_args()
    try:
        model, codec, step = load_world(args.ckpt)
        with ThermalGuard(None) as guard:
            clip, actions, meta = frozen_rollout(Native96("test", "train", root=args.root))
            history, slots = clip[:, :4].cuda(), actions[:, :5].cuda()
            measurements = latency(model, codec, history, slots, guard)
            guard.check()
            print(json.dumps({**measurements, **guard.memory(), "step": step, "clip": meta}), flush=True)
            if args.play:
                play(model, codec, history, slots, step, guard)
    except (RuntimeError, OSError, ValueError) as exc:
        raise SystemExit(f"Goal v8: {exc}") from exc


if __name__ == "__main__":
    main()
