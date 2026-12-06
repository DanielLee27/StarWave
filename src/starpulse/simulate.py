"""Synthetic red-giant power spectra (CLAUDE.md section 2.1).

The model for the *mean* power spectral density is

    P(nu) = W + eta(nu)^2 * [ B(nu) + sum_modes L(nu) ]

    W        white (photon) noise, flat
    B(nu)    granulation: two Harvey-like profiles  a_i / (1 + (nu/b_i)^4)
    L(nu)    Lorentzian oscillation modes at the asymptotic frequencies
                 nu_{n,l} = dnu * (n + l/2 + eps) - d0l
             whose heights follow a Gaussian envelope centred on nu_max
    eta(nu)  sinc attenuation caused by averaging over one cadence

An *observed* spectrum is the mean model times independent Exp(1) noise in every
frequency bin (chi^2 with 2 degrees of freedom, divided by 2).

Everything is written in PyTorch and is batched: every parameter is a tensor of
shape [B], the output is [B, F]. Because the mean model is differentiable,
fisher.py can get the Cramer-Rao bound from it with autograd.

The prior relations below (granulation, envelope width, epsilon, small
separations) are approximate literature values typed from memory. They only
need to make *plausible* stars for training, but each one is flagged
"VERIFY" and should be checked against the cited paper before being quoted.
"""

from __future__ import annotations

import math

import torch

from .constants import KEPLER_LC_NYQUIST, NUMAX_MAX, NUMAX_MIN, bin_width_uhz

# Names of the parameters, in a fixed order. theta is a dict {name: tensor[B]}.
PARAM_NAMES = (
    "numax",  # frequency of maximum oscillation power            [uHz]
    "dnu",  # large frequency separation                          [uHz]
    "eps",  # phase offset of the asymptotic relation             [-]
    "env_height",  # height of the radial mode at nu_max          [ppm^2/uHz]
    "env_width",  # Gaussian sigma of the envelope                [uHz]
    "linewidth",  # Lorentzian FWHM of the modes                  [uHz]
    "a1",  # granulation component 1: power at nu -> 0            [ppm^2/uHz]
    "b1",  # granulation component 1: characteristic frequency    [uHz]
    "a2",  # granulation component 2: power at nu -> 0            [ppm^2/uHz]
    "b2",  # granulation component 2: characteristic frequency    [uHz]
    "white",  # white noise level                                 [ppm^2/uHz]
)

# Mode geometry: degree l, relative height (visibility), and small separation
# d0l in units of dnu. l=1 mixed modes are deliberately ignored (out of scope);
# that is one known source of the sim-to-real gap.
# VERIFY: visibilities ~ Mosser et al. 2012; d02 ~ Huber et al. 2010.
MODE_DEGREES = (0, 1, 2)
MODE_VISIBILITY = (1.0, 1.5, 0.5)
MODE_SMALL_SEP = (0.0, -0.025, 0.12)

N_ORDERS = 13  # radial orders simulated, centred on nu_max


def frequency_grid(obs_days: float, nyquist: float = KEPLER_LC_NYQUIST) -> torch.Tensor:
    """Frequencies of the periodogram of a time series of length `obs_days`.

    The bin width is 1/T, so shorter observations give fewer, wider bins.
    That is the whole reason short observations are hard.
    """
    df = bin_width_uhz(obs_days)
    n = int(nyquist / df)
    return df * torch.arange(1, n + 1, dtype=torch.float64)


def granulation(freq: torch.Tensor, theta: dict[str, torch.Tensor]) -> torch.Tensor:
    """Two Harvey-like profiles. freq [F], params [B] -> [B, F]."""
    f = freq[None, :]
    c1 = theta["a1"][:, None] / (1.0 + (f / theta["b1"][:, None]) ** 4)
    c2 = theta["a2"][:, None] / (1.0 + (f / theta["b2"][:, None]) ** 4)
    return c1 + c2


def mode_frequencies(theta: dict[str, torch.Tensor]) -> torch.Tensor:
    """Asymptotic mode frequencies, shape [B, N_ORDERS, 3] (order n, degree l)."""
    numax, dnu, eps = theta["numax"], theta["dnu"], theta["eps"]
    # Radial order closest to nu_max. Rounding is not differentiable, so detach:
    # autograd then treats the choice of orders as fixed, which is what we want.
    n_centre = torch.round(numax / dnu - eps).detach()
    offsets = torch.arange(N_ORDERS, dtype=numax.dtype, device=numax.device) - N_ORDERS // 2
    n = n_centre[:, None] + offsets[None, :]  # [B, N]
    ell = torch.tensor(MODE_DEGREES, dtype=numax.dtype, device=numax.device)
    d0l = torch.tensor(MODE_SMALL_SEP, dtype=numax.dtype, device=numax.device)
    return dnu[:, None, None] * (n[:, :, None] + ell / 2.0 + eps[:, None, None] - d0l)


def oscillations(freq: torch.Tensor, theta: dict[str, torch.Tensor]) -> torch.Tensor:
    """Sum of Lorentzian modes under a Gaussian envelope. -> [B, F]."""
    nu_nl = mode_frequencies(theta)  # [B, N, 3]
    numax = theta["numax"][:, None, None]
    sigma = theta["env_width"][:, None, None]
    vis = torch.tensor(MODE_VISIBILITY, dtype=nu_nl.dtype, device=nu_nl.device)
    heights = theta["env_height"][:, None, None] * vis * torch.exp(
        -0.5 * ((nu_nl - numax) / sigma) ** 2
    )
    # Modes below 0 uHz are unphysical; switch them off.
    heights = torch.where(nu_nl > 0, heights, torch.zeros_like(heights))

    nu_nl = nu_nl.reshape(nu_nl.shape[0], -1)  # [B, M]
    heights = heights.reshape(heights.shape[0], -1)  # [B, M]
    half_width = 0.5 * theta["linewidth"][:, None, None]  # [B, 1, 1]
    x = (freq[None, :, None] - nu_nl[:, None, :]) / half_width  # [B, F, M]
    return (heights[:, None, :] / (1.0 + x**2)).sum(dim=-1)


def attenuation(freq: torch.Tensor, nyquist: float = KEPLER_LC_NYQUIST) -> torch.Tensor:
    """eta(nu)^2 with eta = sin(x)/x, x = pi*nu / (2*nu_Nyq). -> [F]."""
    # torch.sinc(y) = sin(pi*y)/(pi*y), so pass y = nu / (2*nu_Nyq).
    return torch.sinc(freq / (2.0 * nyquist)) ** 2


def mean_psd(
    freq: torch.Tensor,
    theta: dict[str, torch.Tensor],
    nyquist: float = KEPLER_LC_NYQUIST,
    chunk: int = 16,
) -> torch.Tensor:
    """Noise-free model spectrum P(nu; theta). freq [F], params [B] -> [B, F].

    `chunk` limits how many stars are evaluated at once, because the mode sum
    builds a [B, F, 39] array.
    """
    freq = freq.to(theta["numax"].dtype)
    eta2 = attenuation(freq, nyquist)[None, :]
    out = []
    n_stars = theta["numax"].shape[0]
    for start in range(0, n_stars, chunk):
        part = {k: v[start : start + chunk] for k, v in theta.items()}
        signal = granulation(freq, part) + oscillations(freq, part)
        out.append(part["white"][:, None] + eta2 * signal)
    return torch.cat(out, dim=0)


def add_noise(mean: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """One noise realisation: every bin is multiplied by an Exp(1) draw."""
    u = torch.rand(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
    return mean * -torch.log1p(-u)


def _log_uniform(n: int, low: float, high: float, g: torch.Generator | None) -> torch.Tensor:
    u = torch.rand(n, dtype=torch.float64, generator=g)
    return torch.exp(math.log(low) + u * (math.log(high) - math.log(low)))


def _log_normal_scatter(n: int, sigma: float, g: torch.Generator | None) -> torch.Tensor:
    return torch.exp(sigma * torch.randn(n, dtype=torch.float64, generator=g))


def sample_prior(
    n: int,
    generator: torch.Generator | None = None,
    numax_range: tuple[float, float] = (NUMAX_MIN, NUMAX_MAX),
    dnu_scatter: float = 0.06,
) -> dict[str, torch.Tensor]:
    """Draw `n` plausible red giants. Returns {name: tensor[n]} (float64).

    `dnu_scatter` is the log-normal scatter of dnu around the Stello relation.
    0.06 matches the core of the Yu et al. 2018 catalog (robust sigma 0.056)
    but not its tails (2.2% of stars lie beyond 0.18); see DECISIONS.md P8.

    nu_max is log-uniform; everything else follows an empirical relation in
    nu_max with log-normal scatter, so the network cannot simply memorise the
    relation and has to look at the spectrum.
    """
    g = generator
    numax = _log_uniform(n, *numax_range, g)

    # dnu ~ 0.26 * numax^0.77 (Stello et al. 2009), scatter from the mass spread.
    dnu = 0.26 * numax**0.77 * _log_normal_scatter(n, dnu_scatter, g)

    # VERIFY: eps(dnu) for red giants, roughly Corsaro et al. 2012.
    eps = 0.60 + 0.63 * torch.log10(dnu) + 0.05 * torch.randn(n, dtype=torch.float64, generator=g)

    # VERIFY: envelope FWHM ~ 0.66 * numax^0.88 (Mosser et al. 2012).
    env_width = 0.66 * numax**0.88 / 2.355 * _log_normal_scatter(n, 0.10, g)

    linewidth = _log_uniform(n, 0.05, 0.40, g)

    # VERIFY: granulation, roughly Kallinger et al. 2014:
    #   amplitude a ~ 3382 * numax^-0.609 ppm, b1 ~ 0.317 * numax^0.970,
    #   b2 ~ 0.948 * numax^0.992, and PSD(0) = (2*sqrt(2)/pi) * a^2 / b.
    amp = 3382.0 * numax**-0.609
    b1 = 0.317 * numax**0.970 * _log_normal_scatter(n, 0.10, g)
    b2 = 0.948 * numax**0.992 * _log_normal_scatter(n, 0.10, g)
    norm = 2.0 * math.sqrt(2.0) / math.pi
    a1 = norm * amp**2 / b1 * _log_normal_scatter(n, 0.30, g)
    a2 = norm * amp**2 / b2 * _log_normal_scatter(n, 0.30, g)

    white = _log_uniform(n, 0.5, 500.0, g)

    theta = {
        "numax": numax, "dnu": dnu, "eps": eps, "env_width": env_width,
        "linewidth": linewidth, "a1": a1, "b1": b1, "a2": a2, "b2": b2, "white": white,
    }  # fmt: skip

    # Mode height is set relative to the local background, so the prior covers
    # everything from "obvious comb" (30x) to "barely there" (1x).
    gran_at_numax = a1 / (1.0 + (numax / b1) ** 4) + a2 / (1.0 + (numax / b2) ** 4)
    background = white + attenuation(numax) * gran_at_numax
    theta["env_height"] = background * _log_uniform(n, 1.0, 30.0, g)
    return {name: theta[name] for name in PARAM_NAMES}


def simulate(
    n: int,
    obs_days: float,
    generator: torch.Generator | None = None,
    numax_range: tuple[float, float] = (NUMAX_MIN, NUMAX_MAX),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Simulate `n` stars observed for `obs_days`.

    Returns (freq [F], observed [n, F], mean [n, F], theta).
    """
    freq = frequency_grid(obs_days)
    theta = sample_prior(n, generator, numax_range)
    mean = mean_psd(freq, theta)
    return freq, add_noise(mean, generator), mean, theta
