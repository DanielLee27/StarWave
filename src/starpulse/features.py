"""Turn a power spectrum into the fixed-size input the network sees (CLAUDE.md 4.2).

A periodogram of a T-day light curve lives on a *linear* frequency grid with
bin width 1/T, so a 27-day spectrum has ~660 bins and a 365-day one ~8900.
A CNN needs one fixed input size, so every spectrum is resampled onto the same
*log-frequency* grid (2048 points from 1 uHz to the Nyquist frequency).

Why a log grid: nu_max spans a factor of 25 and the width of the oscillation
hump grows roughly in proportion to nu_max, so on a log axis the hump has about
the same width in pixels for every star.

How the resampling is done (the honest part):

    Think of the periodogram as a staircase function: the power P_k holds over
    the whole linear bin [f_k - df/2, f_k + df/2]. The value of a log bin is
    the AVERAGE of that staircase over the log bin:

        mean power = (integral of the staircase over the log bin) / (bin width)

    * Where the log bin is wide (high frequency) it covers many linear bins and
      this is a plain average of their POWER. Averaging power (not log power)
      keeps the mean level unbiased: E[P_obs] = P_model.
    * Where the log bin is narrow (low frequency) it sits inside one linear bin
      and simply takes that bin's value (nearest-neighbour interpolation). No
      information is invented.

    One formula covers both cases, and it is computed with a cumulative sum.

After resampling we take log10 and subtract each spectrum's own median, so the
network sees the *shape* of the spectrum and not its absolute units.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .constants import KEPLER_LC_NYQUIST

ArrayLike = np.ndarray | torch.Tensor

# Number of points of the network input.
N_GRID_DEFAULT = 2048

# Features are (log10 power - median) / FEATURE_SCALE. The scale is a fixed
# constant (1 dex), NOT measured per spectrum, so the contrast between the
# oscillation peaks and the background is kept as information.
FEATURE_SCALE = 1.0

# Power is floored at this fraction of the spectrum's median before the log.
# Exp(1) noise can come arbitrarily close to zero; without a floor a single
# unlucky bin would become a huge negative spike (or log(0) = -inf).
RELATIVE_POWER_FLOOR = 1e-6


def log_frequency_grid(
    n_points: int = N_GRID_DEFAULT,
    f_min: float = 1.0,
    f_max: float = KEPLER_LC_NYQUIST,
) -> torch.Tensor:
    """Centres of the fixed log-frequency grid, shape [n_points], in uHz.

    Consecutive points have a constant RATIO (not a constant difference).
    """
    return torch.logspace(
        math.log10(f_min), math.log10(f_max), n_points, dtype=torch.float64
    )


def obs_length_feature(obs_days: float) -> float:
    """Observation length as a number between 0 (27 days) and 1 (365 days).

    The network gets this as an extra input, because the same star looks
    smoother or sharper depending on how long it was observed.
    """
    return math.log10(obs_days / 27.0) / math.log10(365.0 / 27.0)


def linear_bin_edges(freq: torch.Tensor) -> torch.Tensor:
    """Edges of the bins whose centres are `freq`. [F] -> [F + 1].

    Inner edges are half-way between neighbouring centres; the two outer edges
    are placed half a bin beyond the first and last centre.
    """
    inner = 0.5 * (freq[1:] + freq[:-1])
    first = freq[0] - 0.5 * (freq[1] - freq[0])
    last = freq[-1] + 0.5 * (freq[-1] - freq[-2])
    return torch.cat([first.reshape(1), inner, last.reshape(1)])


def log_bin_edges(grid: torch.Tensor) -> torch.Tensor:
    """Edges of the log-grid bins whose centres are `grid`. [G] -> [G + 1].

    Same idea as `linear_bin_edges`, but done in log-frequency, where the grid
    is evenly spaced.
    """
    return torch.exp(linear_bin_edges(torch.log(grid)))


def interpolate_linear(x: torch.Tensor, y: torch.Tensor, x_new: torch.Tensor) -> torch.Tensor:
    """Straight-line interpolation of y(x) at the points `x_new`.

    x [N] must be increasing, y is [B, N], x_new [M] must lie inside
    [x[0], x[-1]]. Returns [B, M].
    """
    # Index of the knot just to the left of each new point.
    left = torch.searchsorted(x, x_new, right=True) - 1
    left = left.clamp(0, x.shape[0] - 2)
    x_left = x[left]
    x_right = x[left + 1]
    weight = (x_new - x_left) / (x_right - x_left)
    return y[:, left] * (1.0 - weight) + y[:, left + 1] * weight


def rebin_power(freq: torch.Tensor, power: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Average power in each log bin. freq [F], power [B, F], grid [G] -> [B, G].

    Steps:
      1. cumulative integral C of the staircase spectrum at the linear edges;
      2. C at the log-bin edges by linear interpolation (exact for a staircase);
      3. mean power in a log bin = (C(upper) - C(lower)) / (upper - lower).
    Parts of a log bin that stick out beyond the data are ignored; a log bin
    with no data at all copies the nearest data bin.
    """
    lin_edges = linear_bin_edges(freq)  # [F + 1]
    widths = lin_edges[1:] - lin_edges[:-1]  # [F]

    # Step 1: C[k] = integral of the spectrum from the first edge to edge k.
    zeros = torch.zeros_like(power[:, :1])
    cumulative = torch.cat([zeros, torch.cumsum(power * widths[None, :], dim=1)], dim=1)

    # Step 2: evaluate C at the log-bin edges (clamped to where data exist).
    new_edges = log_bin_edges(grid).clamp(lin_edges[0], lin_edges[-1])  # [G + 1]
    cumulative_new = interpolate_linear(lin_edges, cumulative, new_edges)

    # Step 3: integral over each log bin divided by the width that had data.
    covered = new_edges[1:] - new_edges[:-1]  # [G]
    has_data = covered > 0
    safe_width = torch.where(has_data, covered, torch.ones_like(covered))
    mean_power = (cumulative_new[:, 1:] - cumulative_new[:, :-1]) / safe_width[None, :]

    # Log bins completely outside the data: copy the nearest data bin.
    nearest = torch.searchsorted(lin_edges, grid.clamp(lin_edges[0], lin_edges[-1])) - 1
    nearest = nearest.clamp(0, freq.shape[0] - 1)
    return torch.where(has_data[None, :], mean_power, power[:, nearest])


def standardise(mean_power: torch.Tensor) -> torch.Tensor:
    """log10 of the power minus each spectrum's median log power. [B, G] -> [B, G].

    Subtracting the median removes the absolute flux units (a spectrum
    multiplied by any constant gives the same features). Dividing by a FIXED
    scale keeps peak-to-background contrast meaningful.
    """
    median_power = mean_power.median(dim=1, keepdim=True).values
    floored = torch.maximum(mean_power, RELATIVE_POWER_FLOOR * median_power)
    log_power = torch.log10(floored)
    median_log = log_power.median(dim=1, keepdim=True).values
    return (log_power - median_log) / FEATURE_SCALE


def to_features(freq: ArrayLike, power: ArrayLike, grid: ArrayLike) -> ArrayLike:
    """PSD on a linear grid -> standardised log power on the fixed log grid.

    freq  : [F] frequencies in uHz, increasing (any resolution).
    power : [F] for one spectrum or [B, F] for a batch, in ppm^2/uHz
            (any constant factor is removed by the standardisation).
    grid  : [G] output of `log_frequency_grid`.

    Accepts numpy arrays or torch tensors. Returns float32 of shape [G] or
    [B, G], as a numpy array if `power` was numpy and a tensor otherwise.
    """
    was_numpy = isinstance(power, np.ndarray)
    power_t = torch.as_tensor(power).to(torch.float64)
    device = power_t.device
    # float64 here because step 3 of rebin_power subtracts two large sums.
    freq_t = torch.as_tensor(freq).to(device=device, dtype=torch.float64)
    grid_t = torch.as_tensor(grid).to(device=device, dtype=torch.float64)

    was_single = power_t.ndim == 1
    if was_single:
        power_t = power_t[None, :]

    features = standardise(rebin_power(freq_t, power_t, grid_t)).to(torch.float32)

    if was_single:
        features = features[0]
    if was_numpy:
        return features.cpu().numpy()
    return features
