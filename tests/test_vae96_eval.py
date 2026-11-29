"""Codec-relative evaluation contracts on CPU."""
import math

import pytest
import torch

from gamewm.models.vae96 import SHAPE, VAE96
from gamewm.train.vae96_eval import dynamics_gates, error_components, scores_from_errors


def metrics(prediction, truth, ceiling):
    return scores_from_errors(error_components(prediction, truth, ceiling, (0,))).tolist()


def test_identity_codec_reference():
    truth = torch.tensor([0, 80, 170, 255], dtype=torch.uint8)
    raw, ceiling, dynamics, headroom = metrics(truth, truth, truth)
    assert raw == ceiling == dynamics and math.isfinite(ceiling)
    assert headroom == 0
    raw, _, dynamics, _ = metrics(torch.zeros_like(truth), truth, truth)
    assert raw == dynamics


def test_perfect_latents_have_zero_headroom_and_pass_gates():
    truth = torch.tensor([10, 170], dtype=torch.uint8)
    ceiling = torch.tensor([20, 160], dtype=torch.uint8)
    raw, ceiling_score, dynamics, headroom = metrics(ceiling, truth, ceiling)
    assert raw == ceiling_score and raw < 34.5 and headroom == 0
    scores = {"val_dynamics_psnr": dynamics, **{f"rollout_dynamics_h{i}_psnr": dynamics for i in range(1, 6)}}
    assert dynamics_gates(scores) == {"val_dynamics_gate_pass": 1, "rollout_dynamics_gate_pass": 1}
    _, _, _, equal_error_headroom = metrics(truth, truth, ceiling)
    assert equal_error_headroom == pytest.approx(10 * math.log10(2))


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf])
def test_nonfinite_errors_and_predictions_fail_closed(invalid):
    with pytest.raises(ValueError, match="Invalid MSE"):
        scores_from_errors(torch.tensor([0, 0, invalid]))
    scores = {"val_dynamics_psnr": invalid, **{f"rollout_dynamics_h{i}_psnr": invalid for i in range(1, 6)}}
    assert dynamics_gates(scores) == {"val_dynamics_gate_pass": 0, "rollout_dynamics_gate_pass": 0}


def test_checked_decode_rejects_nonfinite_pixels_before_rgb8(monkeypatch):
    codec = VAE96()
    monkeypatch.setattr(codec, "decode_pixels", lambda _: torch.tensor([math.inf]))
    with pytest.raises(ValueError, match="before RGB8 quantization"):
        codec.decode(torch.zeros(1, *SHAPE), check_finite=True)
