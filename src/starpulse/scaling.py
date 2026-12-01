"""Asteroseismic scaling relations: mass and radius (CLAUDE.md section 2.3).

    R / Rsun = (numax / numax_sun)   * (dnu / dnu_sun)^-2 * (Teff / Teff_sun)^0.5
    M / Msun = (numax / numax_sun)^3 * (dnu / dnu_sun)^-4 * (Teff / Teff_sun)^1.5

Where they come from: dnu measures the mean density (dnu^2 ~ M / R^3) and
nu_max follows the surface gravity and temperature (numax ~ M / (R^2 sqrt(Teff))).
Solving those two equations for M and R gives the formulas above.

The functions use only * and **, so they work unchanged on Python floats,
numpy arrays and torch tensors.
"""

from __future__ import annotations

import numpy as np
import torch

from .constants import DNU_SUN, NUMAX_SUN, TEFF_SUN


def radius(numax, dnu, teff):
    """Stellar radius in solar radii from nu_max [uHz], dnu [uHz] and Teff [K]."""
    numax_ratio = numax / NUMAX_SUN
    dnu_ratio = dnu / DNU_SUN
    teff_ratio = teff / TEFF_SUN
    return numax_ratio * dnu_ratio**-2 * teff_ratio**0.5


def mass(numax, dnu, teff):
    """Stellar mass in solar masses from nu_max [uHz], dnu [uHz] and Teff [K].

    Note the steep powers: a 2% error in dnu becomes ~8% in mass.
    """
    numax_ratio = numax / NUMAX_SUN
    dnu_ratio = dnu / DNU_SUN
    teff_ratio = teff / TEFF_SUN
    return numax_ratio**3 * dnu_ratio**-4 * teff_ratio**1.5


def to_numpy(samples) -> np.ndarray:
    """Convert a list, numpy array or torch tensor of samples to a flat float64 numpy array."""
    if isinstance(samples, torch.Tensor):
        samples = samples.detach().cpu().numpy()
    return np.asarray(samples, dtype=np.float64).reshape(-1)


def summarise(samples: np.ndarray) -> dict[str, float]:
    """Median and the 16th/84th percentiles (the central 68% interval) of some samples."""
    p16, median, p84 = np.percentile(samples, [16.0, 50.0, 84.0])
    return {"median": float(median), "p16": float(p16), "p84": float(p84)}


def propagate(
    numax_samples,
    dnu_samples,
    teff: float,
    teff_err: float = 0.0,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Monte Carlo error propagation from (nu_max, dnu, Teff) to mass and radius.

    `numax_samples` and `dnu_samples` are paired draws (same length) that
    describe our uncertainty about the star, e.g. from the network ensemble.
    Teff is drawn from a Gaussian with mean `teff` and sigma `teff_err`.
    Every draw is pushed through the scaling relations, and we summarise the
    resulting clouds of masses and radii.

    Why Monte Carlo instead of a formula: the relations are steep power laws,
    so the output distribution is skewed and nu_max/dnu errors are correlated;
    pushing samples through handles both without any approximation.

    Returns {"mass": {"median", "p16", "p84"}, "radius": {...}} in solar units.
    """
    numax = to_numpy(numax_samples)
    dnu = to_numpy(dnu_samples)
    if numax.shape != dnu.shape:
        raise ValueError("numax_samples and dnu_samples must have the same length")

    rng = np.random.default_rng(seed)
    teff_samples = teff + teff_err * rng.standard_normal(numax.shape)

    mass_samples = mass(numax, dnu, teff_samples)
    radius_samples = radius(numax, dnu, teff_samples)
    return {"mass": summarise(mass_samples), "radius": summarise(radius_samples)}
