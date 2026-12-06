"""Tests for the Whittle likelihood and the Cramer-Rao bound (fisher.py)."""

from __future__ import annotations

import math

import pytest
import torch

from starpulse import fisher, simulate
from starpulse.constants import OBS_LENGTHS_DAYS
from starpulse.simulate import PARAM_NAMES


@pytest.fixture(scope="module")
def star() -> dict[str, torch.Tensor]:
    """One representative red giant (nu_max = 80 uHz) shared by the tests."""
    return fisher.typical_star(80.0)


def loglog_slope(x: list[float], y: list[float]) -> float:
    """Least-squares slope of ln(y) against ln(x)."""
    log_x = torch.log(torch.tensor(x, dtype=torch.float64))
    log_y = torch.log(torch.tensor(y, dtype=torch.float64))
    dx = log_x - log_x.mean()
    dy = log_y - log_y.mean()
    return float((dx * dy).sum() / (dx * dx).sum())


def test_whittle_loglike_formula():
    """Hand-computed value for two bins."""
    observed = torch.tensor([2.0, 3.0], dtype=torch.float64)
    mean = torch.tensor([1.0, 3.0], dtype=torch.float64)
    expected = -((math.log(1.0) + 2.0) + (math.log(3.0) + 1.0))
    assert math.isclose(float(fisher.whittle_loglike(observed, mean)), expected, rel_tol=1e-12)


def test_whittle_loglike_is_maximised_by_the_data():
    """Per bin, ln P + Pobs/P is smallest at P = Pobs, so the truth-like model wins."""
    observed = torch.tensor([[1.0, 4.0, 2.5]], dtype=torch.float64)
    best = fisher.whittle_loglike(observed, observed)
    assert float(best) > float(fisher.whittle_loglike(observed, observed * 1.3))
    assert float(best) > float(fisher.whittle_loglike(observed, observed * 0.7))


def test_whittle_loglike_prefers_true_parameters_on_average(star):
    """Averaged over noise, the true dnu has a higher likelihood than a shifted dnu."""
    freq = simulate.frequency_grid(80.0)
    true_mean = simulate.mean_psd(freq, star)
    shifted = dict(star)
    shifted["dnu"] = star["dnu"] * 1.01
    wrong_mean = simulate.mean_psd(freq, shifted)
    generator = torch.Generator().manual_seed(0)
    observed = simulate.add_noise(true_mean.expand(200, -1), generator)
    gain = fisher.whittle_loglike(observed, true_mean) - fisher.whittle_loglike(observed, wrong_mean)
    assert float(gain.mean()) > 0.0


def test_fisher_of_pure_white_noise_is_number_of_bins():
    """Exact check: if P = W, then d ln P / d ln W = 1 in every bin, so F = number of bins."""
    theta = {name: 1.0 for name in PARAM_NAMES}
    theta.update({"a1": 0.0, "a2": 0.0, "env_height": 0.0, "white": 7.0})
    matrix = fisher.fisher_matrix(theta, 27.0, params=("white",))
    n_bins = fisher.fisher_frequencies(27.0).numel()
    assert matrix.shape == (1, 1)
    assert math.isclose(float(matrix[0, 0]), n_bins, rel_tol=1e-12)
    # The bound is then 1/sqrt(N): the familiar error of an average of N numbers.
    bound = fisher.crb(theta, 27.0, params=("white",))
    assert math.isclose(bound["white"], 1.0 / math.sqrt(n_bins), rel_tol=1e-9)


def test_low_frequency_cut_is_applied():
    """No frequency below the cut enters the Fisher sum."""
    freq = fisher.fisher_frequencies(365.0)
    assert float(freq.min()) >= fisher.LOW_FREQ_CUT_UHZ
    assert freq.numel() < simulate.frequency_grid(365.0).numel()


def test_jacobian_matches_finite_differences(star):
    """Autograd derivatives agree with (P(x+h) - P(x-h)) / 2h for dnu and numax."""
    freq, _, jacobian = fisher.model_and_jacobian(star, 27.0)
    step = 1e-6
    for name in ("numax", "dnu", "eps"):
        up = dict(star)
        down = dict(star)
        if name == "eps":
            up[name] = star[name] + step
            down[name] = star[name] - step
        else:
            up[name] = star[name] * math.exp(step)
            down[name] = star[name] * math.exp(-step)
        numeric = (simulate.mean_psd(freq, up)[0] - simulate.mean_psd(freq, down)[0]) / (2 * step)
        column = jacobian[:, PARAM_NAMES.index(name)]
        error = float((numeric - column).abs().max() / column.abs().max())
        assert error < 1e-5, name


def test_fisher_matrix_is_symmetric_positive_definite(star):
    """A valid information matrix: symmetric with strictly positive eigenvalues."""
    for obs_days in (27.0, 365.0):
        matrix = fisher.fisher_matrix(star, obs_days)
        assert matrix.shape == (len(PARAM_NAMES), len(PARAM_NAMES))
        assert torch.equal(matrix, matrix.T)
        assert float(torch.linalg.eigvalsh(matrix).min()) > 0.0


def test_crb_contract(star):
    """crb returns {name: float} for exactly PARAM_NAMES, all positive and finite."""
    bounds = fisher.crb(star, 27.0)
    assert tuple(bounds.keys()) == PARAM_NAMES
    for name, value in bounds.items():
        assert isinstance(value, float), name
        assert math.isfinite(value) and value > 0.0, name


def test_crb_accepts_plain_floats(star):
    """The web app may pass Python floats instead of tensors; the answer must not change."""
    as_floats = {name: float(value) for name, value in star.items()}
    assert fisher.crb(as_floats, 27.0) == pytest.approx(fisher.crb(star, 27.0), rel=1e-12)


def test_marginal_bound_is_never_below_the_conditional_bound(star):
    """Not knowing the nuisance parameters can only make dnu harder to measure."""
    marginal = fisher.crb(star, 80.0)
    conditional = fisher.crb(star, 80.0, params=("numax", "dnu"))
    assert marginal["dnu"] >= conditional["dnu"]
    assert marginal["numax"] >= conditional["numax"]


def test_log_and_linear_parametrisations_agree(star):
    """Relative bound (log parameters) = absolute bound (linear parameters) / value."""
    relative = fisher.crb(star, 80.0, log_params=True)
    absolute = fisher.crb(star, 80.0, log_params=False)
    for name in ("numax", "dnu"):
        assert math.isclose(relative[name], absolute[name] / float(star[name]), rel_tol=1e-6)
    assert math.isclose(relative["eps"], absolute["eps"], rel_tol=1e-6)


def test_singular_matrix_falls_back_to_pseudo_inverse():
    """A rank-1 matrix cannot be inverted; we warn and return the pseudo-inverse."""
    singular = torch.ones(2, 2, dtype=torch.float64)
    with pytest.warns(UserWarning):
        result = fisher.invert_fisher(singular)
    assert bool(torch.isfinite(result).all())


def test_crb_decreases_with_observation_length(star):
    """Longer observations can only add information: the bound must go down."""
    for name in ("dnu", "numax"):
        bounds = [fisher.crb(star, float(days))[name] for days in OBS_LENGTHS_DAYS]
        for shorter, longer in zip(bounds[:-1], bounds[1:]):
            assert longer < shorter, name


def test_crb_scaling_with_observation_length(star, capsys):
    """Once the modes are resolved (bin width < linewidth) the bound falls like T^-1/2.

    Reason: the number of independent bins is proportional to T and each bin
    adds the same amount of information, so F ~ T and sigma ~ F^-1/2.
    The slope is measured and printed (run pytest -s to see it); the tolerance
    is loose on purpose, we do not force exactly -0.5.
    """
    resolved_days = [180.0, 365.0, 730.0, 1460.0]  # bin width 0.064 ... 0.008 uHz
    assert float(star["linewidth"]) > 1e6 / (resolved_days[0] * 86400.0)
    for name in ("dnu", "numax"):
        bounds = [fisher.crb(star, days)[name] for days in resolved_days]
        slope = loglog_slope(resolved_days, bounds)
        with capsys.disabled():
            print(f"\n[CRB slope] {name}: d ln(sigma) / d ln(T) = {slope:.3f} for T >= 180 d")
        assert -0.6 < slope < -0.4, name


def test_brighter_modes_give_tighter_bound(star):
    """Higher modes relative to the background carry more information about dnu."""
    faint = dict(star)
    faint["env_height"] = star["env_height"] * 0.2
    assert fisher.crb(faint, 80.0)["dnu"] > fisher.crb(star, 80.0)["dnu"]


def test_prior_information_only_tightens_the_bound():
    from starpulse.fisher import crb, prior_fisher, typical_star

    info = prior_fisher()
    assert torch.allclose(info, info.T)
    assert torch.linalg.eigvalsh(info).min() > -1e-9  # positive semi-definite
    assert torch.linalg.matrix_rank(info) == 7  # seven relations, nu_max etc. uninformed
    star = typical_star(40.0)
    plain, informed = crb(star, 27.0), crb(star, 27.0, prior_dnu_scatter=0.06)
    assert all(informed[name] <= plain[name] * (1 + 1e-9) for name in plain)
    assert informed["numax"] < 0.8 * plain["numax"]  # the background relations inform nu_max


def test_prior_dnu_bound_tends_to_the_prior_scatter_without_data():
    # With almost no data, dnu given a well-measured nu_max is known to the prior scatter.
    from starpulse.fisher import prior_fisher

    # eps free: its relation to dnu then informs eps, not dnu (a known eps WOULD inform dnu).
    info = prior_fisher(params=("numax", "dnu", "eps"), dnu_scatter=0.06)
    info[0, 0] += 1e12  # nu_max known exactly
    sigma_dnu = torch.linalg.inv(info)[1, 1].sqrt()
    assert abs(float(sigma_dnu) - 0.06) < 1e-6
