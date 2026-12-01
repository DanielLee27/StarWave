"""Whittle likelihood and Cramer-Rao bound (CLAUDE.md sections 2.1 and 2.4).

The idea in three steps:

1. Every periodogram bin is the model times an Exp(1) number. That fixes the
   likelihood of a spectrum (the "Whittle likelihood").
2. The Fisher information matrix measures how sharply that likelihood peaks
   around the true parameters. For exponential noise it has a closed form:

       F_ij = sum_k (dP_k/dtheta_i) * (dP_k/dtheta_j) / P_k^2

   We only need the derivatives of the *mean* model, and PyTorch autograd gives
   them to us exactly (no finite differences).
3. The Cramer-Rao bound (CRB) says that no unbiased estimator can have a
   standard deviation smaller than sqrt((F^-1)_ii) for parameter i.

Everything here is for ONE star at a time and uses float64.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence

import torch

from . import simulate
from .constants import KEPLER_LC_NYQUIST
from .simulate import PARAM_NAMES

# Frequencies below this are ignored when summing the Fisher information.
# Real light curves are high-pass filtered (detrended), which destroys the
# signal at the lowest frequencies, so counting them would be too optimistic.
LOW_FREQ_CUT_UHZ = 1.0

# Parameters that are NOT strictly positive, so we differentiate with respect
# to the parameter itself instead of its logarithm.
LINEAR_PARAMS = ("eps",)

# If the smallest eigenvalue of the (rescaled) Fisher matrix is below this
# fraction of the largest one, we treat the matrix as singular.
SINGULAR_RATIO = 1e-12


def whittle_loglike(observed: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    """Whittle log-likelihood: -sum_k [ ln P_k + Pobs_k / P_k ].

    Why this formula: each bin is Pobs_k = P_k * E_k with E_k ~ Exp(1), so the
    density of Pobs_k is (1/P_k) * exp(-Pobs_k / P_k). Take the log and add up
    the independent bins.

    `observed` and `mean` have the same shape [..., F]; the sum runs over the
    last axis (frequency), so a batch [B, F] returns [B] values.
    """
    per_bin = torch.log(mean) + observed / mean
    return -per_bin.sum(dim=-1)


def as_single_star(theta: Mapping[str, object]) -> dict[str, torch.Tensor]:
    """Turn a one-star theta (floats, 0-d or [1] tensors) into {name: float64 tensor[1]}.

    The simulator is batched and expects shape [B]; here B = 1.
    """
    star = {}
    for name in PARAM_NAMES:
        value = torch.as_tensor(theta[name], dtype=torch.float64)
        if value.numel() != 1:
            raise ValueError(f"fisher works on one star, but '{name}' has {value.numel()} values")
        star[name] = value.reshape(1)
    return star


def uses_log(name: str, log_params: bool) -> bool:
    """True if we differentiate with respect to ln(parameter) for this name."""
    return log_params and name not in LINEAR_PARAMS


def pack(star: dict[str, torch.Tensor], params: Sequence[str], log_params: bool) -> torch.Tensor:
    """Put the chosen parameters into one vector x (shape [n]) for autograd.

    Positive parameters go in as ln(value) when log_params is True.
    """
    entries = []
    for name in params:
        value = star[name][0]
        if uses_log(name, log_params):
            if value <= 0:
                raise ValueError(f"'{name}' must be > 0 to use its logarithm")
            value = torch.log(value)
        entries.append(value)
    return torch.stack(entries)


def unpack(
    x: torch.Tensor,
    star: dict[str, torch.Tensor],
    params: Sequence[str],
    log_params: bool,
) -> dict[str, torch.Tensor]:
    """Inverse of `pack`: rebuild a full theta dict from the vector x.

    Parameters that are not in `params` keep their value from `star`; they are
    treated as perfectly known.
    """
    theta = dict(star)
    for i, name in enumerate(params):
        value = x[i]
        if uses_log(name, log_params):
            value = torch.exp(value)
        theta[name] = value.reshape(1)
    return theta


def fisher_frequencies(obs_days: float, nyquist: float = KEPLER_LC_NYQUIST) -> torch.Tensor:
    """Periodogram frequencies used for the Fisher sum (grid minus the low-frequency cut)."""
    freq = simulate.frequency_grid(obs_days, nyquist)
    return freq[freq >= LOW_FREQ_CUT_UHZ]


def model_and_jacobian(
    theta: Mapping[str, object],
    obs_days: float,
    params: Sequence[str] = PARAM_NAMES,
    log_params: bool = True,
    nyquist: float = KEPLER_LC_NYQUIST,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean spectrum and its derivatives for one star.

    Returns (freq [F], model [F], jacobian [F, n]) where
    jacobian[k, i] = d P(freq_k) / d x_i and x_i is ln(theta_i) or theta_i.

    We use forward-mode autodiff (jacfwd): it costs one pass per *input*
    (n = 11 parameters) instead of one pass per *output* (thousands of bins).
    """
    star = as_single_star(theta)
    freq = fisher_frequencies(obs_days, nyquist)
    x0 = pack(star, params, log_params)

    def model_from_vector(x: torch.Tensor) -> torch.Tensor:
        """The mean spectrum as a function of the packed vector only."""
        full_theta = unpack(x, star, params, log_params)
        return simulate.mean_psd(freq, full_theta, nyquist)[0]

    model = model_from_vector(x0)
    jacobian = torch.func.jacfwd(model_from_vector)(x0)
    return freq, model.detach(), jacobian.detach()


def fisher_matrix(
    theta: Mapping[str, object],
    obs_days: float,
    params: Sequence[str] = PARAM_NAMES,
    log_params: bool = True,
    nyquist: float = KEPLER_LC_NYQUIST,
) -> torch.Tensor:
    """Fisher information matrix [n, n] of one star observed for `obs_days`.

    F_ij = sum_k (dP_k/dx_i) (dP_k/dx_j) / P_k^2

    With log_params=True, x_i = ln(theta_i) for the positive parameters, so the
    resulting bound is a *relative* error (sigma_theta / theta). `eps` can be
    any sign, so it always stays linear and its bound is absolute.
    """
    _, model, jacobian = model_and_jacobian(theta, obs_days, params, log_params, nyquist)
    # Dividing each row by P_k gives d ln P_k / d x_i, the "relative" derivative.
    relative = jacobian / model[:, None]
    fisher = relative.T @ relative
    # Symmetric in exact arithmetic; averaging with the transpose removes the
    # last-digit round-off so the result is exactly symmetric.
    return 0.5 * (fisher + fisher.T)


def invert_fisher(fisher: torch.Tensor) -> torch.Tensor:
    """Covariance bound F^-1, computed in a numerically careful way.

    The parameters have very different scales, so we first rescale F to have
    ones on its diagonal (S F S with S = diag(1/sqrt(F_ii))), invert that, and
    scale back. This changes nothing mathematically; it only limits round-off.

    If the rescaled matrix is singular (some combination of parameters leaves
    the spectrum unchanged), a true inverse does not exist. Only then we fall
    back to the pseudo-inverse and emit a warning. NOTE: the pseudo-inverse
    assigns zero variance to the unconstrained direction, so in that case the
    returned bound is too optimistic and must not be trusted.
    """
    diagonal = torch.diagonal(fisher)
    if bool((diagonal <= 0).any()):
        warnings.warn("Fisher matrix has a parameter with zero information; using pseudo-inverse.")
        return torch.linalg.pinv(fisher, hermitian=True)

    scale = 1.0 / torch.sqrt(diagonal)
    rescaled = fisher * scale[:, None] * scale[None, :]
    eigenvalues = torch.linalg.eigvalsh(rescaled)
    if float(eigenvalues[0]) < SINGULAR_RATIO * float(eigenvalues[-1]):
        warnings.warn("Fisher matrix is numerically singular; using pseudo-inverse.")
        inverse_rescaled = torch.linalg.pinv(rescaled, hermitian=True)
    else:
        inverse_rescaled = torch.linalg.inv(rescaled)
    return inverse_rescaled * scale[:, None] * scale[None, :]


def crb(
    theta: Mapping[str, object],
    obs_days: float,
    params: Sequence[str] = PARAM_NAMES,
    log_params: bool = True,
    nyquist: float = KEPLER_LC_NYQUIST,
) -> dict[str, float]:
    """Cramer-Rao bound per parameter: sqrt of the diagonal of F^-1.

    This is the *marginal* bound: every parameter in `params` is assumed
    unknown and fitted together, so nuisance parameters (background, noise,
    linewidth, ...) inflate the bound on nu_max and dnu, as they do in reality.
    Parameters left out of `params` are treated as perfectly known.

    With log_params=True (default) the values are relative 1-sigma bounds
    (0.01 means 1%) for every parameter except `eps`, which is absolute.

    The matrix is inverted exactly; a pseudo-inverse is used only if F is
    singular (see `invert_fisher`, which warns when that happens).
    """
    fisher = fisher_matrix(theta, obs_days, params, log_params, nyquist)
    covariance = invert_fisher(fisher)
    bounds = {}
    for i, name in enumerate(params):
        variance = float(covariance[i, i])
        bounds[name] = math.sqrt(max(variance, 0.0))
    return bounds


def typical_star(
    numax: float,
    n_draws: int = 2001,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """A representative star at a given nu_max: the prior median of every parameter.

    Instead of copying the prior formulas from simulate.py (two copies could
    drift apart), we draw many stars from the prior at (almost) exactly this
    nu_max and take the median of each parameter. Used for plots and tests.
    """
    generator = torch.Generator().manual_seed(seed)
    narrow_range = (numax, numax * (1.0 + 1e-9))
    draws = simulate.sample_prior(n_draws, generator, narrow_range)
    star = {}
    for name in PARAM_NAMES:
        star[name] = torch.median(draws[name]).reshape(1)
    star["numax"] = torch.tensor([numax], dtype=torch.float64)
    return star
