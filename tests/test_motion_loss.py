import torch
from gamewm.train.loop import _motion_loss


def _seq(frames):
    # frames: list of (H, W) tensors -> (1, 3, T, H, W)
    return torch.stack([h.expand(3, *h.shape) for h in frames], dim=1)[None]


def test_static_prediction_against_moving_target_has_positive_loss():
    stat = torch.zeros(4, 4)
    pred = _seq([stat, stat, stat])
    target = _seq([torch.zeros(4, 4), torch.ones(4, 4), torch.zeros(4, 4)])
    assert float(_motion_loss(pred, target)) > 1e-3


def test_matching_motion_has_zero_loss():
    target = _seq([torch.zeros(4, 4), torch.ones(4, 4), torch.zeros(4, 4)])
    assert float(_motion_loss(target.clone(), target)) < 1e-6


def test_static_target_static_prediction_is_zero():
    stat = _seq([torch.zeros(4, 4), torch.zeros(4, 4)])
    assert float(_motion_loss(stat, stat)) < 1e-6
