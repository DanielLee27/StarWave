"""Tests for the mass/radius scaling relations (scaling.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from starpulse import scaling
from starpulse.constants import DNU_SUN, NUMAX_SUN, TEFF_SUN


def test_sun_gives_one_solar_mass_and_radius():
    """Feeding the solar reference values must return exactly 1 and 1."""
    assert scaling.mass(NUMAX_SUN, DNU_SUN, TEFF_SUN) == 1.0
    assert scaling.radius(NUMAX_SUN, DNU_SUN, TEFF_SUN) == 1.0


def test_exponents_of_each_input():
    """Doubling one input changes M and R by 2^exponent (3, -4, 1.5 and 1, -2, 0.5)."""
    assert math.isclose(scaling.mass(2 * NUMAX_SUN, DNU_SUN, TEFF_SUN), 2.0**3)
    assert math.isclose(scaling.mass(NUMAX_SUN, 2 * DNU_SUN, TEFF_SUN), 2.0**-4)
    assert math.isclose(scaling.mass(NUMAX_SUN, DNU_SUN, 2 * TEFF_SUN), 2.0**1.5)
    assert math.isclose(scaling.radius(2 * NUMAX_SUN, DNU_SUN, TEFF_SUN), 2.0)
    assert math.isclose(scaling.radius(NUMAX_SUN, 2 * DNU_SUN, TEFF_SUN), 2.0**-2)
    assert math.isclose(scaling.radius(NUMAX_SUN, DNU_SUN, 2 * TEFF_SUN), 2.0**0.5)


def test_two_percent_in_dnu_is_about_eight_percent_in_mass():
    """The headline of error propagation: mass ~ dnu^-4, radius ~ dnu^-2."""
    mass_change = scaling.mass(NUMAX_SUN, 1.02 * DNU_SUN, TEFF_SUN) - 1.0
    radius_change = scaling.radius(NUMAX_SUN, 1.02 * DNU_SUN, TEFF_SUN) - 1.0
    assert mass_change == pytest.approx(-0.08, abs=0.005)
    assert radius_change == pytest.approx(-0.04, abs=0.002)


def test_surface_gravity_is_consistent():
    """nu_max ~ g / sqrt(Teff) with g ~ M / R^2, so M / R^2 must equal numax * sqrt(Teff) ratios."""
    numax, dnu, teff = 80.0, 7.5, 4800.0
    gravity = scaling.mass(numax, dnu, teff) / scaling.radius(numax, dnu, teff) ** 2
    expected = (numax / NUMAX_SUN) * (teff / TEFF_SUN) ** 0.5
    assert math.isclose(gravity, expected, rel_tol=1e-12)


def test_mean_density_is_consistent():
    """dnu ~ sqrt(mean density), so M / R^3 must equal (dnu / dnu_sun)^2."""
    numax, dnu, teff = 80.0, 7.5, 4800.0
    density = scaling.mass(numax, dnu, teff) / scaling.radius(numax, dnu, teff) ** 3
    assert math.isclose(density, (dnu / DNU_SUN) ** 2, rel_tol=1e-12)


def test_works_on_floats_numpy_and_torch():
    """The same numbers come out whatever container the inputs are in."""
    numax, dnu, teff = [30.0, 80.0, 200.0], [3.6, 7.5, 15.0], [4500.0, 4800.0, 5000.0]
    from_floats = [scaling.mass(a, b, c) for a, b, c in zip(numax, dnu, teff)]
    from_numpy = scaling.mass(np.array(numax), np.array(dnu), np.array(teff))
    from_torch = scaling.mass(torch.tensor(numax), torch.tensor(dnu), torch.tensor(teff))
    assert isinstance(from_numpy, np.ndarray)
    assert isinstance(from_torch, torch.Tensor)
    assert np.allclose(from_numpy, from_floats)
    assert np.allclose(from_torch.numpy(), from_floats, rtol=1e-5)


def test_red_giant_values_are_plausible():
    """A typical red clump-like star comes out near 1 Msun and 10 Rsun."""
    mass = scaling.mass(30.0, 3.6, 4700.0)
    radius = scaling.radius(30.0, 3.6, 4700.0)
    assert 0.5 < mass < 3.0
    assert 5.0 < radius < 20.0


def test_propagate_without_uncertainty_returns_point_values():
    """Identical samples and no Teff error: all percentiles collapse onto the direct value."""
    result = scaling.propagate(np.full(100, 80.0), np.full(100, 7.5), teff=4800.0)
    expected_mass = scaling.mass(80.0, 7.5, 4800.0)
    for key in ("median", "p16", "p84"):
        assert math.isclose(result["mass"][key], expected_mass, rel_tol=1e-12)


def test_propagate_matches_linear_error_propagation():
    """Small independent errors: sigma_M/M ~ sqrt((3 s_numax)^2 + (4 s_dnu)^2 + (1.5 s_teff)^2)."""
    rng = np.random.default_rng(0)
    n = 200_000
    rel_numax, rel_dnu, rel_teff = 0.02, 0.01, 0.015
    numax = 80.0 * (1.0 + rel_numax * rng.standard_normal(n))
    dnu = 7.5 * (1.0 + rel_dnu * rng.standard_normal(n))
    result = scaling.propagate(numax, dnu, teff=4800.0, teff_err=rel_teff * 4800.0, seed=1)

    mass = result["mass"]
    measured = 0.5 * (mass["p84"] - mass["p16"]) / mass["median"]
    predicted = math.sqrt((3 * rel_numax) ** 2 + (4 * rel_dnu) ** 2 + (1.5 * rel_teff) ** 2)
    assert measured == pytest.approx(predicted, rel=0.05)

    radius = result["radius"]
    measured = 0.5 * (radius["p84"] - radius["p16"]) / radius["median"]
    predicted = math.sqrt(rel_numax**2 + (2 * rel_dnu) ** 2 + (0.5 * rel_teff) ** 2)
    assert measured == pytest.approx(predicted, rel=0.05)
    assert mass["p16"] < mass["median"] < mass["p84"]


def test_propagate_accepts_torch_and_is_seeded():
    """Torch samples work, and the same seed reproduces the same answer."""
    generator = torch.Generator().manual_seed(0)
    numax = 80.0 + torch.randn(1000, generator=generator, dtype=torch.float64)
    dnu = 7.5 + 0.05 * torch.randn(1000, generator=generator, dtype=torch.float64)
    first = scaling.propagate(numax, dnu, teff=4800.0, teff_err=80.0, seed=3)
    second = scaling.propagate(numax, dnu, teff=4800.0, teff_err=80.0, seed=3)
    assert first == second


def test_propagate_rejects_mismatched_lengths():
    """nu_max and dnu samples are pairs, so their lengths must agree."""
    with pytest.raises(ValueError):
        scaling.propagate(np.ones(3), np.ones(4), teff=4800.0)
