"""Tests for features.py: the resampling must not invent or lose power."""

import numpy as np
import torch

from starpulse.features import (
    log_frequency_grid,
    obs_length_feature,
    rebin_power,
    to_features,
)
from starpulse.simulate import frequency_grid, mean_psd, sample_prior


def test_grid_is_log_spaced_and_covers_the_range():
    grid = log_frequency_grid(n_points=2048, f_min=1.0, f_max=283.0)
    assert grid.shape == (2048,)
    assert abs(grid[0].item() - 1.0) < 1e-9
    assert abs(grid[-1].item() - 283.0) < 1e-6
    ratios = grid[1:] / grid[:-1]
    assert torch.allclose(ratios, ratios[0].expand_as(ratios))


def test_flat_spectrum_keeps_its_level():
    """A constant spectrum must stay exactly constant after rebinning."""
    grid = log_frequency_grid()
    for obs_days in (27, 365):
        freq = frequency_grid(obs_days)
        power = torch.full((1, freq.shape[0]), 7.0, dtype=torch.float64)
        rebinned = rebin_power(freq, power, grid)
        assert torch.allclose(rebinned, torch.full_like(rebinned, 7.0), rtol=1e-9)
        # ... and its features are zero everywhere (level removed by the median).
        features = to_features(freq, power, grid)
        assert features.abs().max().item() < 1e-6


def test_averaging_power_is_unbiased_under_exponential_noise():
    """Mean of Exp(1) noise is 1, so the average rebinned power must be ~1.

    (Averaging LOG power instead would give exp(-0.577) = 0.56.)
    """
    generator = torch.Generator().manual_seed(0)
    grid = log_frequency_grid()
    freq = frequency_grid(365)
    noise = -torch.log1p(-torch.rand(8, freq.shape[0], dtype=torch.float64, generator=generator))
    rebinned = rebin_power(freq, noise, grid)
    wide_bins = grid > 100.0  # here each log bin averages ~10-25 linear bins
    assert abs(rebinned[:, wide_bins].mean().item() - 1.0) < 0.03


def test_narrow_peak_lands_at_the_right_grid_position():
    grid = log_frequency_grid()
    for obs_days in (27, 365):
        freq = frequency_grid(obs_days)
        power = torch.ones(freq.shape[0], dtype=torch.float64)
        peak_bin = int(torch.argmin((freq - 50.0).abs()))
        power[peak_bin] = 1000.0
        features = to_features(freq, power, grid)
        expected = int(torch.argmin((grid - freq[peak_bin]).abs()))
        assert abs(int(torch.argmax(features)) - expected) <= 1


def test_same_star_at_27_and_365_days_gives_same_shape():
    """Different input resolutions, identical output size; and for a smooth
    (noise-free, mode-free) spectrum nearly identical values too."""
    grid = log_frequency_grid()
    theta = sample_prior(1, torch.Generator().manual_seed(3), numax_range=(100.0, 100.0))
    theta["env_height"] = torch.zeros_like(theta["env_height"])  # background only

    features = {}
    for obs_days in (27, 365):
        freq = frequency_grid(obs_days)
        features[obs_days] = to_features(freq, mean_psd(freq, theta)[0], grid)

    assert features[27].shape == features[365].shape == (2048,)
    assert (features[27] - features[365]).abs().max().item() < 0.05


def test_features_ignore_absolute_units():
    """Multiplying the spectrum by a constant must not change the features."""
    grid = log_frequency_grid()
    freq = frequency_grid(54)
    generator = torch.Generator().manual_seed(1)
    power = torch.rand(freq.shape[0], dtype=torch.float64, generator=generator) + 0.5
    a = to_features(freq, power, grid)
    b = to_features(freq, 1000.0 * power, grid)
    assert torch.allclose(a, b, atol=1e-5)


def test_numpy_and_batch_inputs():
    grid = log_frequency_grid(n_points=256)
    freq = frequency_grid(27).numpy()
    power = np.ones((3, freq.shape[0]))
    batch = to_features(freq, power, grid.numpy())
    single = to_features(freq, power[0], grid.numpy())
    assert isinstance(batch, np.ndarray) and batch.shape == (3, 256)
    assert isinstance(single, np.ndarray) and single.shape == (256,)
    assert batch.dtype == np.float32


def test_spectrum_shorter_than_the_grid_is_padded_with_nearest_value():
    """Data that stop at 200 uHz still give finite features up to 283 uHz."""
    grid = log_frequency_grid()
    freq = torch.arange(1, 401, dtype=torch.float64) * 0.5  # 0.5 .. 200 uHz
    power = torch.full((freq.shape[0],), 3.0, dtype=torch.float64)
    features = to_features(freq, power, grid)
    assert torch.isfinite(features).all()
    assert features.abs().max().item() < 1e-6


def test_obs_length_feature_runs_from_zero_to_one():
    assert abs(obs_length_feature(27)) < 1e-12
    assert abs(obs_length_feature(365) - 1.0) < 1e-12
    assert 0.0 < obs_length_feature(80) < 1.0
