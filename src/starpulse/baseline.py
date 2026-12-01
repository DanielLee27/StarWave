"""Classical baseline: nu_max and Delta_nu from lightkurve's seismology module.

This is the method the neural network has to beat. It works in three steps
(lightkurve 2.6.0, method "acf2d"):

1. Flatten. Divide the spectrum by a running median (taken in log frequency)
   to remove the granulation slope. What is left is a "signal-to-noise"
   spectrum that is ~1 everywhere except where there are oscillation peaks.

2. nu_max. Slide a 25 uHz wide window along the spectrum in 1 uHz steps. In
   each window compute the autocorrelation of the spectrum with itself,
       C(lag) = sum_k s_k * s_{k+lag},
   which is large when the window holds regularly repeating peaks (the comb of
   oscillation modes). Sum |C| over the lags: one number per window position.
   nu_max is the window position where that number is largest.

3. Delta_nu. Autocorrelate the region around nu_max. The comb repeats every
   Delta_nu, so C(lag) has a peak at lag = Delta_nu. lightkurve looks for the
   peak within +-25% of the empirical guess 0.294 * nu_max^0.772.

Known limits of this baseline (they are part of the result, not bugs of ours):
  * It has NO detection test. It returns the best window even for pure noise.
    So "detected" below only means "the algorithm produced a finite number".
  * nu_max can only come out between about 13.5 and 270 uHz, in 1 uHz steps
    (half the 25 uHz window must fit on both sides).
  * Delta_nu is searched only within 25% of the value implied by its own
    nu_max, so a wrong nu_max forces a wrong Delta_nu.

Failures are results. `classical_estimate` never raises and never returns NaN:
when the method cannot give an answer the output says `"detected": False` and
gives the reason, so the failure can be counted.
"""

from __future__ import annotations

import warnings

import numpy as np

MIN_BINS = 20  # fewer bins than this cannot hold a 25 uHz window sensibly
FLATTEN_FILTER_WIDTH = 0.01  # lightkurve's default, in log10(frequency)


def _failure(reason: str, numax: float | None = None) -> dict:
    """The dictionary returned when the baseline gives no (complete) answer."""
    return {"detected": False, "numax": numax, "dnu": None, "reason": reason}


def _check_input(freq: np.ndarray, psd: np.ndarray) -> str | None:
    """Return a description of what is wrong with the input, or None if fine."""
    if freq.ndim != 1 or freq.shape != psd.shape:
        return "freq and psd must be 1-D arrays of the same length"
    if len(freq) < MIN_BINS:
        return f"spectrum has only {len(freq)} bins (need at least {MIN_BINS})"
    if not np.all(np.isfinite(freq)) or not np.all(np.isfinite(psd)):
        return "spectrum contains NaN or infinite values"
    if np.any(psd < 0):
        return "spectrum contains negative power"
    return None


def _estimate_numax(seismology) -> float:
    """Step 2 of the module docstring. Returns nu_max in uHz."""
    return float(seismology.estimate_numax(method="acf2d").value)


def _estimate_dnu(seismology, numax: float) -> float:
    """Step 3 of the module docstring. Returns Delta_nu in uHz."""
    return float(seismology.estimate_deltanu(method="acf2d", numax=numax).value)


def classical_estimate(
    freq: np.ndarray, psd: np.ndarray, filter_width: float = FLATTEN_FILTER_WIDTH
) -> dict:
    """Classical nu_max and Delta_nu of one power spectrum.

    Parameters
    ----------
    freq : frequencies in uHz, evenly spaced (the natural grid of a chunk).
    psd  : power spectral density in ppm^2/uHz at those frequencies.

    Returns a dict that always has the same four keys:
        "detected"  True only if BOTH nu_max and Delta_nu came out finite
        "numax"     float in uHz, or None
        "dnu"       float in uHz, or None
        "reason"    None on success, otherwise a sentence saying what failed

    It never raises an exception and never returns NaN.
    """
    freq = np.asarray(freq, dtype=np.float64)
    psd = np.asarray(psd, dtype=np.float64)

    problem = _check_input(freq, psd)
    if problem is not None:
        return _failure(problem)

    # Imported here so that importing this module stays fast.
    import astropy.units as u
    from lightkurve.periodogram import Periodogram

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        try:
            periodogram = Periodogram(
                frequency=freq * u.microhertz, power=psd * u.Unit("ppm^2 / uHz")
            )
            snr_spectrum = periodogram.flatten(method="logmedian", filter_width=filter_width)
            seismology = snr_spectrum.to_seismology()
        except Exception as error:
            return _failure(f"flatten failed: {type(error).__name__}: {error}")

        try:
            numax = _estimate_numax(seismology)
        except Exception as error:
            return _failure(f"numax failed: {type(error).__name__}: {error}")
        if not np.isfinite(numax) or numax <= 0:
            return _failure("numax failed: result is not a positive finite number")

        try:
            dnu = _estimate_dnu(seismology, numax)
        except Exception as error:
            return _failure(f"dnu failed: {type(error).__name__}: {error}", numax=numax)
        if not np.isfinite(dnu) or dnu <= 0:
            return _failure("dnu failed: result is not a positive finite number", numax=numax)

    return {"detected": True, "numax": numax, "dnu": dnu, "reason": None}
