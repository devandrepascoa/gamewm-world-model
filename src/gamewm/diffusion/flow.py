"""Rectified-flow objective and action-conditioned samplers.

We use x0-parameterization: the network predicts the clean target frames x0
from the noisy path point x_t=(1-t)x0+t*eps.

Why: the DiT head maps a ``dim=256`` token vector to ``out_ch=3*4*6*6=432``
values, so each token's output lives in a <=256-dim affine subspace.  The
velocity target ``eps-x0`` contains a full-rank, unit-variance ``eps`` that such
a head cannot represent (measured held-out floor ~0.41/element, matching the
observed velocity-loss plateau of ~0.45 at every t).  The clean ``x0`` target is
near rank-114 per token and representable (held-out residual ~2e-4), so x0
regression is well-posed for this architecture.  (Measured: copy-task overfit
velocity loss 0.52 vs x0 loss 0.014 with identical inputs/seeds.)
"""

import torch


def corrupt(x0, t, generator=None):
    """Return ``(x_t, target)`` for x0-parameterized flow matching.

    ``x_t = (1 - t) * x0 + t * eps``; the regression target is the clean
    ``x0`` (not the velocity). Pass ``generator`` for reproducible eval noise;
    without it the ambient device RNG is used (training behavior).
    """
    if generator is None:
        eps = torch.randn_like(x0)
    else:
        eps = torch.randn(x0.shape, generator=generator, device=x0.device,
                          dtype=x0.dtype)
    tt = t.view(-1, 1, 1, 1, 1)
    return (1.0 - tt) * x0 + tt * eps, x0


def target_actions(actions, context, target):
    """Return the masks that drive the target frames.

    The engine logs mask a[f] with frame f and applies it during f -> f+1, so
    the mask producing context+target frame (s+C) is a[s+C-1].
    """
    return actions[..., context - 1:context - 1 + target]


def action_bits(actions):
    """(B, T) int masks -> (B, T, 6) float bits."""
    return torch.stack([((actions >> i) & 1).float() for i in range(6)], dim=-1)


@torch.no_grad()
def sample_chunk(model, context, steps=15, t_start=1.0, clamp=1.0, actions=None, eps=None):
    """Generate the next ``model.target`` frames conditioned on ``context``.

    ``actions`` is an optional ``(B, target)`` int tensor of action masks for
    the frames being generated.  The sampler keeps a fixed noise ``eps`` and
    reparameterizes ``x_t = (1-t) * x0_hat + t * eps`` at every step.
    """
    target = model.target
    b, c, _, h, w = context.shape
    if eps is None:
        eps = torch.randn(b, c, target, h, w, device=context.device, dtype=context.dtype)
    x = t_start * eps
    cond = None
    model_act = None
    if actions is not None:
        bits = action_bits(actions.to(context.device))  # (B,T,6)
        cond = bits.permute(0, 2, 1)[:, :, :, None, None].expand(-1, -1, -1, h, w)
        if getattr(model, "action_embed", False):
            model_act = bits
    elif getattr(model, "in_ch", 3) > 3:
        cond = torch.zeros(b, 6, target, h, w, device=context.device, dtype=context.dtype)

    ts = torch.linspace(t_start, 0.0, steps + 1, device=context.device)
    x0_hat = torch.zeros_like(x)
    for i in range(steps):
        t = ts[i].expand(b)
        inp = torch.cat([context, x], dim=2)
        if cond is not None:
            zero_ctx = torch.zeros(
                b, 6, context.shape[2], h, w,
                device=context.device, dtype=context.dtype,
            )
            inp = torch.cat([inp, torch.cat([zero_ctx, cond], dim=2)], dim=1)
        out = model(inp, t, act=model_act)[:, :, -target:]
        x0_hat = out.clamp(-clamp, clamp) if clamp else out
        t_next = ts[i + 1]
        x = (1.0 - t_next) * x0_hat + t_next * eps
    return x0_hat


@torch.no_grad()
def rollout(model, context, chunks, steps=15, clamp=1.0, actions=None):
    """Autoregressively extend ``context`` by ``chunks`` target chunks.

    ``actions`` is ``(B, chunks*model.target)`` int masks (one per generated
    frame). Returns ``(B, C, T_total, H, W)`` with the context frames first.
    """
    target = model.target
    frames = [context[:, :, i] for i in range(context.shape[2])]
    ctx = context
    for k in range(chunks):
        if actions is None:
            act_k = None
        else:
            act_k = actions[:, k * target:(k + 1) * target]
        nxt = sample_chunk(model, ctx, steps=steps, clamp=clamp, actions=act_k)
        frames.extend(nxt[:, :, i] for i in range(nxt.shape[2]))
        ctx = torch.cat([ctx[:, :, nxt.shape[2]:], nxt], dim=2)
    return torch.stack(frames, dim=2)
