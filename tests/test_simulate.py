"""Tests for the synthetic spectrum generator (simulate.py)."""

from __future__ import annotations

import math

import torch

from starpulse import simulate
from starpulse.constants import KEPLER_LC_NYQUIST, NUMAX_MAX, NUMAX_MIN, bin_width_uhz
from starpulse.fisher import typical_star


def make_generator(seed: int = 0) -> torch.Generator:
    """A seeded random generator so every test run sees the same numbers."""
    return torch.Generator().manual_seed(seed)


def test_frequency_grid_spacing_and_nyquist():
    """Bins are 1/T apart, start at 1/T and never go past the Nyquist frequency."""
    obs_days = 27.0
    freq = simulate.frequency_grid(obs_days)
    df = bin_width_uhz(obs_days)
    assert math.isclose(float(freq[0]), df, rel_tol=1e-12)
    assert torch.allclose(freq[1:] - freq[:-1], torch.full_like(freq[1:], df))
    assert float(freq[-1]) <= KEPLER_LC_NYQUIST
    assert float(freq[-1]) + df > KEPLER_LC_NYQUIST


def test_longer_observation_gives_proportionally_more_bins():
    """Number of bins grows like T: this is why information grows with T."""
    n_short = simulate.frequency_grid(27.0).numel()
    n_long = simulate.frequency_grid(270.0).numel()
    assert abs(n_long / n_short - 10.0) < 0.05


def test_nyquist_value_for_kepler_long_cadence():
    """Kepler long cadence (29.4 min) has a Nyquist frequency of about 283 uHz."""
    assert abs(KEPLER_LC_NYQUIST - 283.2) < 0.1


def test_sinc_attenuation_limits():
    """eta^2 is 1 at zero frequency, (2/pi)^2 at Nyquist, and decreases in between."""
    freq = torch.linspace(1e-6, KEPLER_LC_NYQUIST, 500, dtype=torch.float64)
    eta2 = simulate.attenuation(freq)
    assert math.isclose(float(eta2[0]), 1.0, abs_tol=1e-9)
    assert math.isclose(float(eta2[-1]), (2.0 / math.pi) ** 2, rel_tol=1e-9)
    assert bool((eta2[1:] < eta2[:-1]).all())


def test_mean_of_many_noise_realisations_matches_model():
    """Averaging many noisy spectra must give back the mean model (E[Exp(1)] = 1)."""
    star = typical_star(80.0)
    freq = simulate.frequency_grid(27.0)
    mean = simulate.mean_psd(freq, star)  # [1, F]
    n_realisations = 4000
    noisy = simulate.add_noise(mean.expand(n_realisations, -1), make_generator(1))
    ratio = noisy.mean(dim=0) / mean[0]
    # Each bin's average has a standard error of 1/sqrt(4000) = 1.6%.
    assert float((ratio - 1.0).abs().max()) < 0.10
    assert abs(float(ratio.mean()) - 1.0) < 0.005


def test_noise_is_exponential():
    """Exp(1) noise has mean 1 AND variance 1; a wrong distribution would fail one of them."""
    mean = torch.ones(1, 200_000, dtype=torch.float64)
    noisy = simulate.add_noise(mean, make_generator(2))
    assert abs(float(noisy.mean()) - 1.0) < 0.01
    assert abs(float(noisy.var()) - 1.0) < 0.03
    assert float(noisy.min()) >= 0.0


def find_local_maxima(freq: torch.Tensor, power: torch.Tensor) -> torch.Tensor:
    """Frequencies where `power` is larger than both of its neighbours."""
    middle = power[1:-1]
    is_peak = (middle > power[:-2]) & (middle > power[2:])
    return freq[1:-1][is_peak]


def test_peaks_sit_at_asymptotic_frequencies():
    """Every strong mode from mode_frequencies shows up as a local maximum of the mean model."""
    star = typical_star(80.0)
    step = 0.002  # uHz, much finer than the linewidth, so peaks are well located
    freq = torch.arange(40.0, 120.0, step, dtype=torch.float64)
    power = simulate.mean_psd(freq, star)[0]
    peaks = find_local_maxima(freq, power)

    expected = simulate.mode_frequencies(star).reshape(-1)
    numax = float(star["numax"])
    sigma = float(star["env_width"])
    strong = expected[(expected - numax).abs() < 2.0 * sigma]
    assert strong.numel() >= 9  # at least three radial orders of l = 0, 1, 2

    for mode_freq in strong:
        distance = float((peaks - mode_freq).abs().min())
        # The sloping background and the wings of neighbouring modes can pull
        # a peak slightly; a tenth of the linewidth is a generous allowance.
        assert distance < 0.1 * float(star["linewidth"]), f"no peak near {float(mode_freq):.3f} uHz"


def test_mode_spacing_is_dnu():
    """Consecutive radial orders of the same degree are exactly dnu apart."""
    star = typical_star(80.0)
    modes = simulate.mode_frequencies(star)[0]  # [N_ORDERS, 3]
    spacing = modes[1:, :] - modes[:-1, :]
    assert torch.allclose(spacing, torch.full_like(spacing, float(star["dnu"])))


def test_mean_psd_is_at_least_white_noise():
    """All components are non-negative, so the model can never go below the white level."""
    theta = simulate.sample_prior(8, make_generator(3))
    freq = simulate.frequency_grid(27.0)
    mean = simulate.mean_psd(freq, theta)
    assert mean.shape == (8, freq.numel())
    assert bool((mean >= theta["white"][:, None]).all())


def test_sample_prior_values_are_sane():
    """Prior draws are finite, positive, in range, and in the documented order."""
    n = 2000
    theta = simulate.sample_prior(n, make_generator(4))
    assert tuple(theta.keys()) == simulate.PARAM_NAMES
    for name, values in theta.items():
        assert values.shape == (n,), name
        assert values.dtype == torch.float64, name
        assert bool(torch.isfinite(values).all()), name
        assert bool((values > 0).all()), name
    assert float(theta["numax"].min()) >= NUMAX_MIN
    assert float(theta["numax"].max()) <= NUMAX_MAX
    # dnu follows 0.26 * numax^0.77 with 6% scatter; 30% is a > 4-sigma fence.
    predicted = 0.26 * theta["numax"] ** 0.77
    assert float((theta["dnu"] / predicted - 1.0).abs().max()) < 0.30


def test_sample_prior_is_reproducible():
    """The same seed gives the same stars."""
    first = simulate.sample_prior(5, make_generator(5))
    second = simulate.sample_prior(5, make_generator(5))
    for name in simulate.PARAM_NAMES:
        assert torch.equal(first[name], second[name])


def test_simulate_shapes():
    """simulate() returns matching shapes and a non-negative noisy spectrum."""
    freq, observed, mean, theta = simulate.simulate(3, 27.0, make_generator(6))
    assert observed.shape == mean.shape == (3, freq.numel())
    assert bool((observed >= 0).all())
    assert theta["numax"].shape == (3,)


def test_dnu_scatter_sets_prior_width_around_stello_relation():
    for scatter in (0.06, 0.12):
        theta = simulate.sample_prior(20_000, make_generator(6), dnu_scatter=scatter)
        offset = torch.log(theta["dnu"] / (0.26 * theta["numax"] ** 0.77))
        assert abs(float(offset.std()) - scatter) < 0.005
