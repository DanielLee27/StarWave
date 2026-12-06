"""Tests for model.py, plus a tiny end-to-end check of train.py and predict.py.

Everything runs on the CPU in a few seconds and needs no trained checkpoints.
"""

import json
import math

import numpy as np
import pytest
import torch

from starpulse.model import (
    LOG_VAR_MIN,
    ModelConfig,
    StarPulseNet,
    count_parameters,
    denormalise,
    gaussian_nll,
    normalise_targets,
)
from starpulse.predict import load_predictor
from starpulse.simulate import simulate
from starpulse.train import TrainConfig, train_member, train_step, Batch

# A deliberately tiny network so the tests are fast.
TINY = ModelConfig(n_grid=256, channels=(8, 16), kernel_size=5, pool_bins=4, hidden=16)


def test_forward_shapes():
    model = StarPulseNet(TINY)
    mean, log_var = model(torch.randn(5, 256), torch.rand(5))
    assert mean.shape == (5, 2)
    assert log_var.shape == (5, 2)


def test_default_model_is_under_one_million_parameters():
    model = StarPulseNet()
    n = count_parameters(model)
    assert 100_000 < n < 1_000_000
    mean, log_var = model(torch.randn(2, 2048), torch.rand(2))
    assert mean.shape == (2, 2) and log_var.shape == (2, 2)


def test_target_normalisation_round_trip_and_range():
    numax = torch.tensor([10.0, 50.0, 250.0])
    dnu = 0.26 * numax**0.77
    z = normalise_targets(numax, dnu)
    # The ends of the prior range map to -1 and +1.
    assert torch.allclose(z[0], torch.tensor([-1.0, -1.0]), atol=1e-5)
    assert torch.allclose(z[2], torch.tensor([1.0, 1.0]), atol=1e-5)
    ln_mean, ln_sigma = denormalise(z, torch.zeros_like(z))
    assert torch.allclose(torch.exp(ln_mean[:, 0]), numax, rtol=1e-5)
    assert torch.allclose(torch.exp(ln_mean[:, 1]), dnu, rtol=1e-5)
    assert (ln_sigma > 0).all()


def test_gaussian_nll_matches_hand_computation():
    mean = torch.tensor([[0.0, 1.0]])
    log_var = torch.tensor([[0.0, math.log(4.0)]])
    target = torch.tensor([[1.0, 3.0]])
    # element 1: 0.5 * (ln 2pi + 0 + 1^2 / 1);  element 2: 0.5 * (ln 2pi + ln 4 + 2^2 / 4)
    first = 0.5 * (math.log(2 * math.pi) + 0.0 + 1.0)
    second = 0.5 * (math.log(2 * math.pi) + math.log(4.0) + 1.0)
    expected = 0.5 * (first + second)
    assert abs(gaussian_nll(mean, log_var, target).item() - expected) < 1e-6


def test_gaussian_nll_is_minimised_at_the_true_sigma():
    """Data drawn with sigma = 0.3: the loss as a function of the claimed
    sigma must be smallest at 0.3, i.e. over- and under-confidence both cost."""
    generator = torch.Generator().manual_seed(0)
    true_sigma = 0.3
    target = true_sigma * torch.randn(20000, 1, generator=generator)
    mean = torch.zeros_like(target)

    trial_sigmas = [0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.6]
    losses = []
    for sigma in trial_sigmas:
        log_var = torch.full_like(target, 2.0 * math.log(sigma))
        losses.append(gaussian_nll(mean, log_var, target).item())
    assert trial_sigmas[int(np.argmin(losses))] == true_sigma


def test_gaussian_nll_clamps_extreme_log_variance():
    mean = torch.zeros(1, 1)
    target = torch.zeros(1, 1)
    loss_extreme = gaussian_nll(mean, torch.full((1, 1), -1000.0), target)
    loss_at_clamp = gaussian_nll(mean, torch.full((1, 1), LOG_VAR_MIN), target)
    assert torch.isfinite(loss_extreme)
    assert abs(loss_extreme.item() - loss_at_clamp.item()) < 1e-6


def test_one_optimisation_step_reduces_the_loss():
    torch.manual_seed(0)
    model = StarPulseNet(TINY)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    features = torch.randn(8, 256)
    obs_feature = torch.rand(8)
    targets = torch.rand(8, 2) * 2.0 - 1.0
    batch = Batch(features, obs_feature, targets, torch.ones(8), torch.ones(8))

    loss_before = train_step(model, optimizer, batch, grad_clip=5.0)
    with torch.no_grad():
        loss_after = gaussian_nll(*model(features, obs_feature), targets).item()
    assert loss_after < loss_before


def test_load_predictor_without_checkpoints_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_predictor(tmp_path, device="cpu")


def test_train_then_predict_end_to_end(tmp_path):
    """Two 3-step members on the CPU, then the predict() contract of the app."""
    config = TrainConfig(steps=3, batch_size=4, warmup_steps=1, val_every=3,
                         val_stars_per_length=4, sim_chunk=4)  # fmt: skip
    for member in range(2):
        log = train_member(seed=member, train_config=config, model_config=TINY,
                           checkpoint_dir=tmp_path, log_dir=tmp_path, device="cpu",
                           verbose=False)  # fmt: skip
        assert math.isfinite(log["final_val_nll"])
        assert (tmp_path / f"member_{member}.pt").exists()
        assert (tmp_path / f"train_log_member_{member}.json").exists()

    predictor = load_predictor(tmp_path, device="cpu")
    assert predictor.n_members == 2

    freq, observed, _, _ = simulate(1, 27, torch.Generator().manual_seed(5))
    result = predictor.predict(freq.numpy(), observed[0].numpy(), obs_days=27)

    expected_keys = {
        "numax", "dnu", "numax_rel_sigma", "dnu_rel_sigma", "aleatoric", "epistemic",
        "numax_interval68", "dnu_interval68", "numax_interval95", "dnu_interval95",
        "members", "n_members", "abstain", "abstain_reasons", "calibrated",
    }  # fmt: skip
    assert set(result) == expected_keys
    assert isinstance(result["numax"], float) and isinstance(result["dnu"], float)
    assert isinstance(result["abstain"], bool)
    assert result["n_members"] == 2 and len(result["members"]) == 2
    assert set(result["members"][0]) == {"numax", "dnu", "numax_sigma", "dnu_sigma"}
    low, high = result["dnu_interval68"]
    assert low < result["dnu"] < high
    assert result["dnu_interval95"][0] < low and high < result["dnu_interval95"][1]

    # Mixture rule: total^2 = aleatoric^2 + epistemic^2.
    total = result["numax_rel_sigma"]
    parts = math.hypot(result["aleatoric"]["numax"], result["epistemic"]["numax"])
    assert abs(total - parts) < 1e-6

    # A calibration.json next to the weights is picked up: intervals become
    # q * sigma, and the abstention threshold comes from the file.
    assert result["calibrated"] is False
    q = {"numax": {"0.68": 2.0, "0.95": 5.0}, "dnu": {"0.68": 2.0, "0.95": 5.0}}
    calibration = {"multipliers": {"27": q, "365": q}, "abstain_dnu_rel_sigma": 1e-9}
    (tmp_path / "calibration.json").write_text(json.dumps(calibration))
    calibrated = load_predictor(tmp_path, device="cpu").predict(
        freq.numpy(), observed[0].numpy(), obs_days=27
    )
    assert calibrated["calibrated"] is True
    assert abs(calibrated["dnu_rel_sigma"] - 2.0 * result["dnu_rel_sigma"]) < 1e-6
    low95, high95 = calibrated["dnu_interval95"]
    assert abs(math.log(high95 / low95) - 10.0 * result["dnu_rel_sigma"]) < 1e-5
    assert calibrated["abstain"] and "threshold" in calibrated["abstain_reasons"][0]
