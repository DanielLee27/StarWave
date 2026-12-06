"""Calibration (Phase 4): is the network's uncertainty honest, and if not, fix it.

Everything works on the standardised residual of a chunk,

    z = (ln truth - ln prediction) / sigma,

computed separately for nu_max and dnu. If the network's sigma is honest, z is
N(0, 1): |z| <= 1 for 68% of chunks and |z| <= 1.96 for 95% of them.

Three tools:

* coverage / PIT: measure how far from honest the intervals are.
* split conformal: replace the Gaussian multipliers 1 and 1.96 by the empirical
  quantiles of |z| on calibration stars. The interval mean +- q * sigma then
  covers a NEW chunk with probability >= level, provided the new chunk and the
  calibration chunks are exchangeable (drawn the same way). One q per level,
  per target and per observation length, because the tails of z are heavier
  than a Gaussian's (q68 ~ 1.0 but q95 ~ 2.4 for dnu on real stars).
* cross-fitting by star: the calibration stars are also the validation stars,
  so to report honest validation numbers each fold of stars is calibrated
  with the OTHER folds only.

The abstention threshold is chosen here too (`choose_threshold`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm

TARGETS = ("numax", "dnu")
LEVELS = (0.68, 0.95)


def coverage(z: np.ndarray, level: float) -> float:
    """Share of |z| inside the Gaussian interval of `level` (0.68 -> |z| <= 0.994)."""
    return float(np.mean(np.abs(z) <= norm.ppf(0.5 + level / 2)))


def pit(z: np.ndarray) -> np.ndarray:
    """Probability integral transform: Phi(z). Uniform on [0, 1] if sigma is honest."""
    return norm.cdf(z)


def conformal_quantile(scores: np.ndarray, level: float) -> float:
    """Split-conformal multiplier: the ceil((n+1) * level)-th smallest score.

    The +1 is the new point itself: among n+1 exchangeable scores, the new one
    is at any rank with equal chance, so it falls at or below this order
    statistic with probability >= level. Returns inf when n is too small to
    promise `level` (then the honest interval is unbounded).
    """
    scores = np.sort(np.asarray(scores, dtype=np.float64))
    rank = math.ceil((len(scores) + 1) * level)
    return float(scores[rank - 1]) if rank <= len(scores) else math.inf


def fit_calibration(z: np.ndarray, obs_days: np.ndarray, levels=LEVELS) -> dict:
    """Conformal multipliers per observation length, target and level.

    z is [N, 2] (columns nu_max, dnu), obs_days is [N].
    Returns {"27": {"numax": {"0.68": q, "0.95": q}, "dnu": {...}}, "54": ...}.
    """
    table = {}
    for days in np.unique(obs_days):
        rows = obs_days == days
        table[str(int(days))] = {
            target: {str(level): conformal_quantile(np.abs(z[rows, col]), level) for level in levels}
            for col, target in enumerate(TARGETS)
        }
    return table


def multiplier(table: dict, obs_days: float, target: str, level: float) -> float:
    """q for any observation length: linear in ln T between the fitted lengths, flat outside."""
    lengths = sorted(int(days) for days in table)
    values = [table[str(days)][target][str(level)] for days in lengths]
    return float(np.interp(math.log(obs_days), np.log(lengths), values))


def star_folds(kic: np.ndarray, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Fold number (0 .. n_folds-1) of every row; all chunks of a star share a fold."""
    stars = np.unique(kic)
    fold_of_star = dict(zip(stars, np.random.default_rng(seed).permutation(len(stars)) % n_folds))
    return np.array([fold_of_star[k] for k in kic])


def cross_fitted_multipliers(
    z: np.ndarray, obs_days: np.ndarray, folds: np.ndarray, level: float
) -> np.ndarray:
    """q of every row [N, 2], each fitted WITHOUT the row's own fold of stars."""
    q = np.zeros_like(z, dtype=np.float64)
    for fold in np.unique(folds):
        held_out = folds == fold
        table = fit_calibration(z[~held_out], obs_days[~held_out], levels=(level,))
        for row in np.flatnonzero(held_out):
            for col, target in enumerate(TARGETS):
                q[row, col] = multiplier(table, obs_days[row], target, level)
    return q


def choose_threshold(sigma: np.ndarray, is_bad: np.ndarray, max_bad_rate: float) -> float:
    """Largest sigma threshold whose answered chunks have a bad rate <= max_bad_rate.

    Answer when sigma <= threshold, abstain otherwise. "Largest" = answer as
    often as possible while keeping the promise. Returns 0.0 (always abstain)
    if no threshold meets the target.
    """
    order = np.argsort(sigma)
    bad_rate_if_cut_here = np.cumsum(is_bad[order]) / np.arange(1, len(order) + 1)
    ok = np.flatnonzero(bad_rate_if_cut_here <= max_bad_rate)
    return float(sigma[order][ok[-1]]) if len(ok) else 0.0


def abstention_curve(score: np.ndarray, error: np.ndarray, bad: float = 0.10) -> dict:
    """Accuracy of the answered chunks as more and more of the least sure are dropped.

    Chunks are answered in order of increasing `score` (e.g. sigma). Returns
    arrays over the answered fraction: median error and share > `bad`.
    """
    order = np.argsort(score)
    fractions = np.linspace(0.05, 1.0, 20)
    median_err, bad_rate = [], []
    for fraction in fractions:
        kept = error[order[: max(1, int(round(fraction * len(order))))]]
        median_err.append(float(np.median(kept)))
        bad_rate.append(float(np.mean(kept > bad)))
    return {"answered_fraction": fractions.tolist(), "median_err": median_err, "bad_rate": bad_rate}


def save(calibration: dict, path: Path) -> None:
    Path(path).write_text(json.dumps(calibration, indent=2), encoding="utf-8")


def load(path: Path) -> dict | None:
    """The calibration file, or None if there is none (the predictor then stays Gaussian)."""
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
