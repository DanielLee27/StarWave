"""Real Kepler data: catalog, download, detrend, cut into chunks, power spectrum.

The pipeline for one star is

    download_light_curve  ->  detrend  ->  cut_chunks  ->  power_spectrum

and the "true" nu_max / Delta_nu labels come from `load_yu2018_catalog`.

Units (same as constants.py and simulate.py):
    time       days
    flux       parts per million (ppm) after detrending
    frequency  microhertz (uHz)
    power      ppm^2 / uHz, one-sided power spectral density

Catalog: Yu et al. 2018, ApJS 236, 42. On VizieR it is "J/ApJS/236/42" and has
one table, "J/ApJS/236/42/giants" (16094 red giants). The column names used
below were printed from the real table (astroquery 0.4.12), not guessed.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import (
    KEPLER_LC_CADENCE_DAYS,
    KEPLER_LC_NYQUIST,
    NUMAX_MAX,
    NUMAX_MIN,
    SECONDS_PER_DAY,
    bin_width_uhz,
)

# ----------------------------------------------------------------------------
# Where things are stored on disk (data/ is gitignored).
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CATALOG_DIR = DATA_DIR / "catalog"
# FITS files exactly as downloaded by lightkurve. Set STARPULSE_MAST_DIR to keep
# these large files elsewhere (e.g. outside a synced OneDrive folder).
MAST_DIR = Path(os.environ.get("STARPULSE_MAST_DIR", DATA_DIR / "mast"))
RAW_DIR = DATA_DIR / "raw"  # one small .npz per star: stitched light curve
PROCESSED_DIR = DATA_DIR / "processed"  # power spectra of the chunks

# ----------------------------------------------------------------------------
# Catalog
# ----------------------------------------------------------------------------
YU2018_VIZIER_ID = "J/ApJS/236/42"
YU2018_TABLE = "J/ApJS/236/42/giants"

# The main CDS server and a mirror. The mirror is tried if the first one fails
# (on the day this was written the CDS server answered "404" and the CfA
# mirror worked).
VIZIER_SERVERS = ("vizier.cds.unistra.fr", "vizier.cfa.harvard.edu")

# Real VizieR column name -> the clear name we use in the project.
# Masses and radii come in three versions in this catalog, depending on which
# correction to the Delta_nu scaling relation was applied:
#   NoCor  = no correction
#   RGBcor = correction assuming the star is on the red giant branch
#   Clcor  = correction assuming the star is in the red clump
YU2018_COLUMN_MAP = {
    "KIC": "kic",
    "Kpmag": "kepmag",
    "QLen": "catalog_n_quarters",
    "DLen": "catalog_obs_days",
    "numax": "numax",
    "e_numax": "numax_err",
    "Delnu": "dnu",
    "e_Delnu": "dnu_err",
    "A": "osc_amplitude_ppm",
    "e_A": "osc_amplitude_ppm_err",
    "Width": "env_width",
    "e_Width": "env_width_err",
    "Gran": "gran_power_at_numax",
    "e_Gran": "gran_power_at_numax_err",
    "Teff": "teff",
    "e_Teff": "teff_err",
    "log(g)": "logg",
    "e_log(g)": "logg_err",
    "[Fe/H]": "feh",
    "e_[Fe/H]": "feh_err",
    "NoCorM": "mass_nocor",
    "e_NoCorM": "mass_nocor_err",
    "NoCorR": "radius_nocor",
    "e_NoCorR": "radius_nocor_err",
    "RGBcorM": "mass_rgbcor",
    "e_RGBcorM": "mass_rgbcor_err",
    "RGBcorR": "radius_rgbcor",
    "e_RGBcorR": "radius_rgbcor_err",
    "ClcorM": "mass_clumpcor",
    "e_ClcorM": "mass_clumpcor_err",
    "ClcorR": "radius_clumpcor",
    "e_ClcorR": "radius_clumpcor_err",
    "Phase": "evol_phase_code",
}


def _query_vizier_table(server: str) -> pd.DataFrame:
    """Download the whole Yu et al. 2018 table from one VizieR server."""
    from astroquery.vizier import Vizier

    # columns=["**"] asks for every column; row_limit=-1 asks for every row.
    vizier = Vizier(columns=["**"], row_limit=-1, vizier_server=server, timeout=120)
    tables = vizier.get_catalogs(YU2018_TABLE)
    if len(tables) == 0:
        raise RuntimeError(f"VizieR server {server} returned no table for {YU2018_TABLE}")
    return tables[0].to_pandas()


def _download_yu2018_raw(verbose: bool) -> pd.DataFrame:
    """Try each VizieR server in turn until one of them answers."""
    errors = []
    for server in VIZIER_SERVERS:
        try:
            raw = _query_vizier_table(server)
            if verbose:
                print(f"Downloaded {YU2018_TABLE} from {server}: {len(raw)} rows")
            return raw
        except Exception as error:  # network errors come in many types
            errors.append(f"{server}: {type(error).__name__}: {error}")
    raise RuntimeError("Could not download the catalog. " + " | ".join(errors))


def load_yu2018_catalog(
    cache_dir: Path = CATALOG_DIR, refresh: bool = False, verbose: bool = False
) -> pd.DataFrame:
    """Load the Yu et al. 2018 red-giant catalog as a tidy table.

    The first call downloads the table from VizieR and saves it, untouched, as
    a CSV file. Later calls read the CSV, so no internet is needed.

    Returns one row per star with the columns named in YU2018_COLUMN_MAP, in
    particular: kic, numax, numax_err, dnu, dnu_err (all uHz), teff, teff_err
    (K) and three versions of mass and radius (solar units).
    """
    cache_dir = Path(cache_dir)
    raw_path = cache_dir / "yu2018_giants_raw.csv"

    if raw_path.exists() and not refresh:
        raw = pd.read_csv(raw_path)
    else:
        raw = _download_yu2018_raw(verbose)
        cache_dir.mkdir(parents=True, exist_ok=True)
        raw.to_csv(raw_path, index=False)

    if verbose:
        print("Columns in the raw catalog:", list(raw.columns))

    # Fail loudly if VizieR ever renames a column, instead of guessing.
    missing = [name for name in YU2018_COLUMN_MAP if name not in raw.columns]
    if missing:
        raise KeyError(f"Catalog columns not found: {missing}. Found: {list(raw.columns)}")

    tidy = raw[list(YU2018_COLUMN_MAP)].rename(columns=YU2018_COLUMN_MAP)
    tidy["kic"] = tidy["kic"].astype(np.int64)
    return tidy.sort_values("kic").reset_index(drop=True)


def select_stars(
    catalog: pd.DataFrame,
    n: int,
    seed: int = 0,
    numax_range: tuple[float, float] = (NUMAX_MIN, NUMAX_MAX),
    min_catalog_quarters: int = 12,
) -> pd.DataFrame:
    """Pick `n` stars spread evenly in log(nu_max) between 10 and 250 uHz.

    Why not pick at random? Most catalog stars are red-clump stars near
    nu_max ~ 30 uHz. A random sample would be almost all clump stars, and we
    could say nothing about the rest of the range.

    How: cut the nu_max range into `n` bins of equal width in log(nu_max) and
    draw one star at random from every bin. If some bins are empty, go round
    the bins again and take a second star from those that still have one,
    until `n` stars are found (or the catalog runs out).

    `min_catalog_quarters`: only stars that the catalog says were observed for
    at least this many quarters are considered. Kepler did not observe every
    star in every quarter; in a first pilot 2 of 12 randomly chosen stars had
    no 4 consecutive quarters and were wasted. 12 of the 18 quarters keeps
    about 70% of the stars in the nu_max range (10748 of 15614).
    """
    rng = np.random.default_rng(seed)
    low, high = numax_range
    in_numax_range = (catalog["numax"] >= low) & (catalog["numax"] < high)
    observed_long_enough = catalog["catalog_n_quarters"] >= min_catalog_quarters
    in_range = catalog[in_numax_range & observed_long_enough]

    edges = np.logspace(np.log10(low), np.log10(high), n + 1)
    # which_bin[i] = index of the bin that star i falls into (0 .. n-1)
    which_bin = np.digitize(in_range["numax"].to_numpy(), edges) - 1

    # For each bin, the row labels of its stars in a random order.
    candidates_per_bin: list[list[int]] = []
    for bin_index in range(n):
        labels = in_range.index[which_bin == bin_index].to_numpy()
        candidates_per_bin.append(list(rng.permutation(labels)))

    chosen: list[int] = []
    while len(chosen) < n:
        n_before = len(chosen)
        for candidates in candidates_per_bin:
            if candidates and len(chosen) < n:
                chosen.append(candidates.pop())
        if len(chosen) == n_before:
            break  # every bin is empty: fewer than n stars exist in the range

    return catalog.loc[chosen].sort_values("numax").reset_index(drop=True)


# ----------------------------------------------------------------------------
# Download
# ----------------------------------------------------------------------------
def pick_consecutive_quarters(
    available: list[int], n_quarters: int, first_quarter: int
) -> list[int]:
    """Choose `n_quarters` consecutive Kepler quarters from those available.

    We want consecutive quarters so the light curve has no season-long hole.
    Returns the earliest run that starts at or after `first_quarter`, or an
    empty list if the star has no such run.
    """
    available_set = set(available)
    for start in sorted(available_set):
        if start < first_quarter:
            continue
        wanted = list(range(start, start + n_quarters))
        if all(quarter in available_set for quarter in wanted):
            return wanted
    return []


def _quarter_number(mission_label: str) -> int:
    """'Kepler Quarter 05' -> 5 (the label lightkurve shows in a search result)."""
    return int(mission_label.split()[-1])


def _raw_cache_path(kic: int, n_quarters: int, cache_dir: Path) -> Path:
    return Path(cache_dir) / f"kic{int(kic):09d}_{n_quarters}q.npz"


def download_light_curve(
    kic: int,
    n_quarters: int = 4,
    first_quarter: int = 2,
    cache_dir: Path = RAW_DIR,
    mast_dir: Path = MAST_DIR,
) -> dict[str, np.ndarray]:
    """Get `n_quarters` consecutive quarters of Kepler long-cadence data.

    Returns a dict of three arrays of equal length:
        "time"     days (Kepler's BKJD time scale = BJD - 2454833)
        "flux"     PDCSAP flux divided by the median of its quarter, so ~1.0
        "quarter"  which quarter every point belongs to

    Why PDCSAP? It is the Kepler pipeline's flux with the known instrument
    systematics already removed. Why divide by the median of each quarter?
    The spacecraft rolls every quarter and the star lands on a different CCD,
    so the raw brightness level jumps; dividing puts the quarters on one scale.
    Why start at quarter 2? Quarters 0 and 1 are short (10 and 33 days).
    Quarters 2-5 together span ~368 days, enough for one 365-day chunk.

    The result is cached in data/raw/, so a second call needs no internet.
    Raises RuntimeError if the star has no suitable data.
    """
    cache_path = _raw_cache_path(kic, n_quarters, cache_dir)
    if cache_path.exists():
        with np.load(cache_path) as saved:
            return {key: saved[key] for key in ("time", "flux", "quarter")}

    import lightkurve as lk

    target = f"KIC {int(kic)}"
    search = lk.search_lightcurve(target, mission="Kepler", author="Kepler", cadence="long")
    if len(search) == 0:
        raise RuntimeError(f"{target}: no Kepler long-cadence light curve found at MAST")

    available = [_quarter_number(label) for label in search.table["mission"]]
    quarters = pick_consecutive_quarters(available, n_quarters, first_quarter)
    if not quarters:
        raise RuntimeError(
            f"{target}: no {n_quarters} consecutive quarters from Q{first_quarter} on "
            f"(available: {sorted(available)})"
        )

    keep_rows = [i for i, quarter in enumerate(available) if quarter in quarters]
    Path(mast_dir).mkdir(parents=True, exist_ok=True)
    collection = search[keep_rows].download_all(download_dir=str(mast_dir))

    times, fluxes, quarter_labels = [], [], []
    for light_curve in collection:
        time = np.asarray(light_curve.time.value, dtype=np.float64)
        flux = np.asarray(light_curve.flux.value, dtype=np.float64)
        good = np.isfinite(time) & np.isfinite(flux)
        time, flux = time[good], flux[good]
        times.append(time)
        fluxes.append(flux / np.median(flux))
        quarter_labels.append(np.full(len(time), int(light_curve.quarter), dtype=np.int16))

    time = np.concatenate(times)
    flux = np.concatenate(fluxes)
    quarter = np.concatenate(quarter_labels)
    order = np.argsort(time)
    result = {"time": time[order], "flux": flux[order], "quarter": quarter[order]}

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **result)
    return result


# ----------------------------------------------------------------------------
# Detrending
# ----------------------------------------------------------------------------
DETREND_SIGMA_DAYS = 2.0
OUTLIER_SIGMA = 5.0


def _gaussian_smooth_with_gaps(
    time: np.ndarray, flux: np.ndarray, sigma_days: float, cadence_days: float
) -> np.ndarray:
    """Gaussian-weighted running mean of `flux`, correct in the presence of gaps.

    1. Put the points on a regular grid (one slot per cadence); slots without
       data hold 0 and get weight 0.
    2. Smooth the data and the weights with the same Gaussian.
    3. Divide. Each output is then the weighted mean of the *existing* points
       near it, so gaps and the two ends are handled without inventing data.
    """
    slot = np.round((time - time[0]) / cadence_days).astype(int)
    n_slots = int(slot[-1]) + 1
    values = np.zeros(n_slots)
    weights = np.zeros(n_slots)
    values[slot] = flux
    weights[slot] = 1.0

    sigma_slots = sigma_days / cadence_days
    half_width = int(4 * sigma_slots)
    offsets = np.arange(-half_width, half_width + 1)
    kernel = np.exp(-0.5 * (offsets / sigma_slots) ** 2)

    smooth_values = np.convolve(values, kernel, mode="same")
    smooth_weights = np.convolve(weights, kernel, mode="same")
    return smooth_values[slot] / smooth_weights[slot]


def detrend(
    time: np.ndarray,
    flux: np.ndarray,
    quarter: np.ndarray | None = None,
    sigma_days: float = DETREND_SIGMA_DAYS,
    outlier_sigma: float = OUTLIER_SIGMA,
    cadence_days: float = KEPLER_LC_CADENCE_DAYS,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove slow drifts and outliers. Returns (time, flux_ppm).

    Slow drifts (instrument, star spots) put huge power at the lowest
    frequencies, which leaks into the rest of the spectrum. We estimate the
    slow trend with a Gaussian running mean (sigma = 2 days), divide by it,
    and express what is left in parts per million around zero.

    Why this does not kill the signal we want: averaging with a Gaussian of
    width sigma multiplies a sinusoid of frequency f by exp(-2 pi^2 sigma^2 f^2),
    so after subtracting the trend its amplitude is multiplied by

        H(f) = 1 - exp(-2 pi^2 sigma^2 f^2)

    With sigma = 2 days: H = 0.02 at 0.2 uHz (drifts removed), 0.45 at 1 uHz,
    0.91 at 2 uHz, 0.995 at 3 uHz and 1.000 above 5 uHz. Our lowest nu_max is
    10 uHz, so the oscillations are untouched. Unlike the Savitzky-Golay
    filter in lightkurve's `flatten`, H(f) never goes above 1, so the filter
    cannot create a fake bump (a 10-day Savitzky-Golay filter boosts power by
    ~25% around 3-5 uHz; we measured that). Below ~2 uHz the spectrum IS
    suppressed, so those bins should not be trusted or compared with the
    simulator.

    Each quarter is detrended separately (if `quarter` is given), because the
    flux can jump between quarters and smoothing across a jump smears it.

    Outliers: points further than `outlier_sigma` robust standard deviations
    from zero are dropped (cosmic rays, flares).
    """
    time = np.asarray(time, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    if quarter is None:
        quarter = np.zeros(len(time), dtype=int)

    trend = np.empty_like(flux)
    for quarter_id in np.unique(quarter):
        rows = quarter == quarter_id
        trend[rows] = _gaussian_smooth_with_gaps(time[rows], flux[rows], sigma_days, cadence_days)

    flux_ppm = (flux / trend - 1.0) * 1e6

    # Robust standard deviation: 1.4826 * median absolute deviation equals the
    # ordinary standard deviation for Gaussian data but ignores the outliers.
    robust_std = 1.4826 * np.median(np.abs(flux_ppm - np.median(flux_ppm)))
    keep = np.abs(flux_ppm) < outlier_sigma * robust_std
    return time[keep], flux_ppm[keep]


# ----------------------------------------------------------------------------
# Chunks
# ----------------------------------------------------------------------------
MIN_DUTY_CYCLE = 0.80


def cut_chunks(
    time: np.ndarray,
    flux: np.ndarray,
    obs_days: float,
    min_duty_cycle: float = MIN_DUTY_CYCLE,
    cadence_days: float = KEPLER_LC_CADENCE_DAYS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Cut a light curve into non-overlapping pieces of length `obs_days`.

    Piece number i covers  start + i*obs_days <= t < start + (i+1)*obs_days,
    where start is the first time stamp. Only complete pieces are made; the
    leftover at the end is thrown away.

    A piece is rejected if its duty cycle is below `min_duty_cycle` (default
    0.80). Duty cycle = number of points / number of points a gap-free piece
    would have. A piece with big holes does not really contain `obs_days` of
    information, and holes smear power between frequencies, so it would not
    be a fair test of "an observation of that length".

    Returns a list of (time, flux) pairs. `time` is in increasing order.
    """
    time = np.asarray(time, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    if len(time) == 0:
        return []

    start = time[0]
    total_span = time[-1] - start + cadence_days
    n_pieces = int(total_span // obs_days)
    expected_points = obs_days / cadence_days

    chunks: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(n_pieces):
        t_low = start + i * obs_days
        t_high = t_low + obs_days
        rows = (time >= t_low) & (time < t_high)
        duty_cycle = rows.sum() / expected_points
        if duty_cycle >= min_duty_cycle:
            chunks.append((time[rows], flux[rows]))
    return chunks


# ----------------------------------------------------------------------------
# Power spectrum
# ----------------------------------------------------------------------------
def natural_frequency_grid(obs_days: float, nyquist_uhz: float = KEPLER_LC_NYQUIST) -> np.ndarray:
    """Frequencies df, 2*df, ... up to Nyquist, with df = 1/T (in uHz).

    This is exactly the grid of simulate.frequency_grid, so a real spectrum and
    a synthetic spectrum of the same length line up bin for bin.
    """
    df = bin_width_uhz(obs_days)
    n_bins = int(nyquist_uhz / df)
    return df * np.arange(1, n_bins + 1, dtype=np.float64)


def power_spectrum(
    time: np.ndarray,
    flux_ppm: np.ndarray,
    obs_days: float | None = None,
    cadence_days: float = KEPLER_LC_CADENCE_DAYS,
) -> tuple[np.ndarray, np.ndarray]:
    """One-sided power spectral density of a light curve.

    Returns (freq_uhz, psd_ppm2_per_uhz).

    Frequency grid: bin width 1/T up to the Nyquist frequency 1/(2*cadence).
    Bins closer than 1/T are not independent, so this "natural" grid has no
    redundant points. Pass `obs_days` (27, 54, ...) to get the nominal grid;
    if it is None, T is the actual time span of the data.

    Method: Lomb-Scargle periodogram, which is the ordinary Fourier power
    spectrum generalised to data with gaps. For gap-free data it equals
    |FFT|^2 / N at these frequencies.

    Normalisation (Parseval): astropy's "psd" normalisation gives a
    periodogram p_k whose average over frequency is the variance s^2 of the
    data when the data are white noise. We multiply by 2*cadence so that

        sum_k PSD_k * df  =  integral of the PSD from 0 to Nyquist  =  s^2

    In words: the area under the spectrum is the variance of the light curve,
    and white noise of variance s^2 gives a flat level s^2 / nyquist. The
    factor 2 makes it "one-sided" (the power of negative frequencies is
    folded onto the positive ones). These are the units of simulate.py.
    """
    from astropy.timeseries import LombScargle

    time = np.asarray(time, dtype=np.float64)
    flux_ppm = np.asarray(flux_ppm, dtype=np.float64)

    if obs_days is None:
        obs_days = time[-1] - time[0] + cadence_days

    nyquist_uhz = 1e6 / (2.0 * cadence_days * SECONDS_PER_DAY)
    freq_uhz = natural_frequency_grid(obs_days, nyquist_uhz)

    # astropy wants frequency in cycles per unit of `time`, here cycles/day.
    freq_per_day = freq_uhz * 1e-6 * SECONDS_PER_DAY

    # center_data=True subtracts the mean first (a constant offset is not signal).
    # fit_mean=False keeps the plain periodogram, which is what "psd" assumes.
    periodogram = LombScargle(time, flux_ppm, fit_mean=False, center_data=True)
    power = periodogram.power(
        freq_per_day, normalization="psd", method="fast", assume_regular_frequency=True
    )

    cadence_seconds = cadence_days * SECONDS_PER_DAY
    # ppm^2 per Hz = power * 2 * cadence_seconds ; per uHz = that / 1e6.
    psd = np.asarray(power, dtype=np.float64) * 2.0 * cadence_seconds / 1e6
    return freq_uhz, psd

