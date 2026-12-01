"""Offline tests of the real-data pipeline: power spectrum units, chunks, detrend.

No internet is used here: every light curve is made up with numpy.
"""

import numpy as np

from starpulse.baseline import classical_estimate
from starpulse.constants import KEPLER_LC_CADENCE_DAYS, KEPLER_LC_NYQUIST, SECONDS_PER_DAY
from starpulse.data_kepler import (
    cut_chunks,
    detrend,
    natural_frequency_grid,
    pick_consecutive_quarters,
    power_spectrum,
)
from starpulse.simulate import frequency_grid


def _regular_times(obs_days: float) -> np.ndarray:
    """Time stamps of a gap-free Kepler long-cadence observation."""
    n_points = int(round(obs_days / KEPLER_LC_CADENCE_DAYS))
    return KEPLER_LC_CADENCE_DAYS * np.arange(n_points)


# ---------------------------------------------------------------- power spectrum
def test_white_noise_level_is_variance_over_nyquist():
    """Parseval: white noise of variance s^2 gives a flat PSD of s^2 / nyquist."""
    rng = np.random.default_rng(0)
    sigma_ppm = 120.0
    time = _regular_times(80.0)
    flux = rng.normal(0.0, sigma_ppm, len(time))

    freq, psd = power_spectrum(time, flux, obs_days=80.0)

    expected_level = sigma_ppm**2 / KEPLER_LC_NYQUIST
    # Each bin is exponentially distributed, so the mean of ~1950 bins is
    # accurate to about 1/sqrt(1950) = 2.3%. Allow 8%.
    assert abs(psd.mean() / expected_level - 1.0) < 0.08


def test_integral_of_psd_equals_variance():
    """Sum of PSD * bin width = variance of the light curve (to < 1%)."""
    rng = np.random.default_rng(1)
    time = _regular_times(54.0)
    flux = rng.normal(0.0, 50.0, len(time))

    freq, psd = power_spectrum(time, flux, obs_days=54.0)
    bin_width = freq[1] - freq[0]

    assert abs(np.sum(psd) * bin_width / np.var(flux) - 1.0) < 0.01


def test_white_noise_level_survives_gaps():
    """With 15% of the points missing, the white level is still s^2 / nyquist."""
    rng = np.random.default_rng(2)
    sigma_ppm = 80.0
    time = _regular_times(180.0)
    flux = rng.normal(0.0, sigma_ppm, len(time))
    keep = rng.random(len(time)) > 0.15

    freq, psd = power_spectrum(time[keep], flux[keep], obs_days=180.0)

    expected_level = sigma_ppm**2 / KEPLER_LC_NYQUIST
    assert abs(psd.mean() / expected_level - 1.0) < 0.06


def test_sinusoid_peak_in_right_bin_with_right_height():
    """A sinusoid at the centre of bin k peaks in bin k with height (A^2/2)/df."""
    obs_days = 80.0
    time = _regular_times(obs_days)
    freq_grid = natural_frequency_grid(obs_days)
    bin_width = freq_grid[1] - freq_grid[0]

    k = 400  # about 58 uHz
    amplitude_ppm = 100.0
    cycles_per_day = freq_grid[k] * 1e-6 * SECONDS_PER_DAY
    flux = amplitude_ppm * np.sin(2.0 * np.pi * cycles_per_day * time + 0.7)

    freq, psd = power_spectrum(time, flux, obs_days=obs_days)

    assert np.argmax(psd) == k
    # A sinusoid of amplitude A has variance A^2/2, all of it in one bin.
    expected_height = (amplitude_ppm**2 / 2.0) / bin_width
    assert abs(psd[k] / expected_height - 1.0) < 0.02


def test_grid_matches_the_simulator():
    """Real and synthetic spectra must share the same frequency bins."""
    for obs_days in (27, 54, 80, 180, 365):
        real = natural_frequency_grid(obs_days)
        synthetic = frequency_grid(obs_days).numpy()
        assert len(real) == len(synthetic)
        assert np.allclose(real, synthetic)

    time = _regular_times(27.0)
    freq, psd = power_spectrum(time, np.sin(time), obs_days=27.0)
    assert np.allclose(freq, natural_frequency_grid(27.0))
    assert freq[-1] <= KEPLER_LC_NYQUIST
    assert len(freq) == len(psd)


# ------------------------------------------------------------------------ chunks
def test_chunks_have_right_duration_and_do_not_overlap():
    time = 100.0 + _regular_times(200.0)
    flux = np.arange(len(time), dtype=float)

    chunks = cut_chunks(time, flux, obs_days=27.0)

    assert len(chunks) == 7  # 7 * 27 = 189 <= 200 < 216
    previous_end = -np.inf
    for chunk_time, chunk_flux in chunks:
        assert len(chunk_time) == len(chunk_flux)
        # Time from the first to the last point: just under 27 days.
        first_to_last = chunk_time[-1] - chunk_time[0]
        assert first_to_last < 27.0
        assert first_to_last > 27.0 - 2 * KEPLER_LC_CADENCE_DAYS
        assert chunk_time[0] > previous_end  # starts after the previous one ended
        previous_end = chunk_time[-1]


def test_no_point_is_used_twice():
    time = _regular_times(120.0)
    flux = np.arange(len(time), dtype=float)  # flux value = unique label of a point

    chunks = cut_chunks(time, flux, obs_days=54.0)

    labels = np.concatenate([chunk_flux for _, chunk_flux in chunks])
    assert len(labels) == len(np.unique(labels))


def test_gappy_chunk_is_rejected():
    time = _regular_times(82.0)  # room for three 27-day pieces
    flux = np.zeros(len(time))
    # Remove 10 days (37%) from the second 27-day piece.
    in_hole = (time > 30.0) & (time < 40.0)

    chunks = cut_chunks(time[~in_hole], flux[~in_hole], obs_days=27.0, min_duty_cycle=0.8)

    assert len(chunks) == 2


def test_too_short_light_curve_gives_no_chunk():
    time = _regular_times(20.0)
    assert cut_chunks(time, np.zeros(len(time)), obs_days=27.0) == []


# ----------------------------------------------------------------------- detrend
def _retained_amplitude(freq_uhz: float) -> float:
    """Detrend a pure sinusoid and return (amplitude after) / (amplitude before)."""
    time = _regular_times(90.0)
    amplitude = 1e-3  # 1000 ppm
    cycles_per_day = freq_uhz * 1e-6 * SECONDS_PER_DAY
    flux = 1.0 + amplitude * np.sin(2.0 * np.pi * cycles_per_day * time)

    out_time, flux_ppm = detrend(time, flux, outlier_sigma=np.inf)

    # Ignore the first and last 8 days, where the running mean is one-sided.
    middle = (out_time > 8.0) & (out_time < 82.0)
    return float(np.std(flux_ppm[middle]) / (amplitude * 1e6 / np.sqrt(2.0)))


def test_detrend_keeps_the_oscillation_band():
    """From 5 uHz up (our lowest nu_max is 10 uHz) nothing is lost or boosted."""
    for freq_uhz in (5.0, 10.0, 30.0, 100.0, 250.0):
        assert abs(_retained_amplitude(freq_uhz) - 1.0) < 0.01


def test_detrend_removes_slow_drifts():
    assert _retained_amplitude(0.2) < 0.05


def test_detrend_never_amplifies():
    for freq_uhz in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        assert _retained_amplitude(freq_uhz) < 1.01


def test_detrend_drops_outliers():
    rng = np.random.default_rng(3)
    time = _regular_times(60.0)
    flux = 1.0 + 1e-4 * rng.normal(size=len(time))
    flux[500] = 1.01  # a 100-sigma spike

    out_time, flux_ppm = detrend(time, flux)

    assert time[500] not in out_time
    assert len(out_time) > 0.99 * len(time)


# ---------------------------------------------------------------------- download
def test_pick_consecutive_quarters():
    assert pick_consecutive_quarters(list(range(18)), 4, first_quarter=2) == [2, 3, 4, 5]
    assert pick_consecutive_quarters([0, 1, 2, 3, 5, 6, 7, 8], 4, 2) == [5, 6, 7, 8]
    assert pick_consecutive_quarters([2, 3, 5, 6, 8], 4, 2) == []


# ---------------------------------------------------------------------- baseline
def test_baseline_reports_failure_instead_of_raising():
    """Bad input must come back as a counted failure: no exception, no NaN."""
    freq = natural_frequency_grid(27.0)

    with_nan = np.ones_like(freq)
    with_nan[10] = np.nan
    too_short = classical_estimate(freq[:5], np.ones(5))
    bad_values = classical_estimate(freq, with_nan)

    for result in (too_short, bad_values):
        assert result["detected"] is False
        assert isinstance(result["reason"], str)
        assert result["numax"] is None and result["dnu"] is None


def test_baseline_output_has_fixed_keys_on_noise():
    """On pure noise the baseline still answers with the four documented keys."""
    rng = np.random.default_rng(4)
    freq = natural_frequency_grid(27.0)
    psd = rng.exponential(10.0, len(freq))

    result = classical_estimate(freq, psd)

    assert set(result) == {"detected", "numax", "dnu", "reason"}
    for key in ("numax", "dnu"):
        assert result[key] is None or np.isfinite(result[key])
