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


def test_deploy_and_heun_rollout_scores_stay_separate():
    from gamewm.train.vae96_eval import prefixed_rollout, rollout_scores

    truth = torch.full((1, 48, 1, 1, 1), 100, dtype=torch.uint8)
    ceiling = truth + 5
    deploy = prefixed_rollout("rollout_deploy", rollout_scores(ceiling, truth, ceiling))
    heun = prefixed_rollout("rollout_heun", rollout_scores(torch.zeros_like(truth), truth, ceiling))
    assert deploy["rollout_deploy_dynamics_gate_pass"] == 1
    assert heun["rollout_heun_dynamics_gate_pass"] == 0
    assert deploy["rollout_deploy_headroom_h48_db"] == 0.0
    assert heun["rollout_heun_headroom_h48_db"] > 0.0
    assert deploy.keys().isdisjoint(heun)


def test_evaluation_adapter_preserves_legacy_sampler_aliases(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from gamewm.models import vae96_world

    calls = []

    def next_frame(model, codec, obs, slots, generator, *, evaluations):
        calls.append(evaluations)
        return obs[:, -1]

    monkeypatch.setattr(vae96_world, "next_frame", next_frame)
    adapter = vae96_world.EvaluationAdapter(None, None, 1, SimpleNamespace(burst=nullcontext))
    obs, actions = torch.zeros(1, 4, 3, 64, 96), torch.zeros(1, 5, dtype=torch.int64)
    adapter.next(obs, actions)
    adapter.next(obs, actions, steps=3)
    adapter.next(obs, actions, steps=4)
    adapter.next(obs, actions, evaluations=3)
    assert calls == [1, 7, 7, 3]


def test_matched_comparison_does_not_merge_same_directory_checkpoints(tmp_path):
    from gamewm.scripts.vae96_matched_rollout import checkpoint_id

    scores = {checkpoint_id(tmp_path / file): step for file, step in (("first.pt", 5), ("last.pt", 10))}
    assert len(scores) == 2
    assert set(scores.values()) == {5, 10}
