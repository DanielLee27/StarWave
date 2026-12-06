"""TESS light curves for the blind test (Phase 6), on the same footing as Kepler.

Labels: Hon et al. 2022, AJ 164, 135 ("HD-TESS"), VizieR J/AJ/164/135:
1,709 bright red giants with nu_max and dnu measured from >= 6 months of TESS
photometry. Column names below were read from the VizieR tables, not assumed.

The network was trained on Kepler long cadence (29.4 min). TESS 2-minute
light curves are averaged onto that same cadence, so the spectrum has the
same Nyquist frequency, the same bin grid and the same sinc attenuation, and
everything downstream (detrend, power_spectrum, features) is unchanged.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .constants import KEPLER_LC_CADENCE_DAYS
from .data_kepler import CATALOG_DIR, DATA_DIR, VIZIER_SERVERS, detrend, power_spectrum

HON2022 = "J/AJ/164/135"
TESS_RAW_DIR = DATA_DIR / "tess"

# VizieR column -> our name. table1: seismic values; table2: Teff, mass, radius.
HON2022_TABLE1 = {"TIC": "tic", "HD": "hd", "Tmag": "tmag", "numax": "numax", "e_numax": "numax_err",
                  "Deltanu": "dnu", "e_Deltanu": "dnu_err", "Phase": "evol_phase"}  # fmt: skip
HON2022_TABLE2 = {"TIC": "tic", "Teff": "teff", "e_Teff": "teff_err", "Mass": "mass",
                  "e_Mass": "mass_err", "Rad": "radius", "e_Rad": "radius_err"}  # fmt: skip


def _rename(table: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    missing = [column for column in mapping if column not in table.columns]
    if missing:
        raise KeyError(f"Hon 2022 table lacks columns {missing}; has {list(table.columns)}")
    return table[list(mapping)].rename(columns=mapping)


def load_hon2022_catalog(cache_dir: Path = CATALOG_DIR) -> pd.DataFrame:
    """One row per star: tic, numax, dnu, teff, mass, radius (+ errors). Cached as CSV."""
    path = Path(cache_dir) / "hon2022_hdtess.csv"
    if path.exists():
        return pd.read_csv(path)
    from astroquery.vizier import Vizier

    errors = []
    for server in VIZIER_SERVERS:
        try:
            vizier = Vizier(columns=["**"], row_limit=-1, vizier_server=server, timeout=120)
            tables = vizier.get_catalogs(HON2022)
            break
        except Exception as error:  # network errors come in many types
            errors.append(f"{server}: {type(error).__name__}: {error}")
    else:
        raise RuntimeError("Could not download Hon 2022. " + " | ".join(errors))
    by_name = {table.meta["name"].split("/")[-1]: table.to_pandas() for table in tables}
    seismic = _rename(by_name["table1"], HON2022_TABLE1)
    stellar = _rename(by_name["table2"], HON2022_TABLE2)
    for table in (seismic, stellar):
        table["tic"] = pd.to_numeric(table["tic"]).astype("int64")
    catalog = seismic.merge(stellar, on="tic", how="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(path, index=False)
    return catalog


def bin_to_cadence(time: np.ndarray, flux: np.ndarray, cadence_days: float) -> tuple[np.ndarray, np.ndarray]:
    """Average points into consecutive bins of `cadence_days`; drop bins less than half full.

    The mean time of the points in a bin becomes its time stamp (right even for
    a bin cut by a gap). Half full: 2-minute data give ~14.7 points per
    29.4-minute bin, so a bin with fewer than ~7 is mostly gap.
    """
    index = np.floor((time - time[0]) / cadence_days).astype(np.int64)
    counts = np.bincount(index)
    expected = cadence_days / np.median(np.diff(time))
    keep = counts >= 0.5 * expected
    mean_time = np.bincount(index, weights=time)[keep] / counts[keep]
    return mean_time, np.bincount(index, weights=flux)[keep] / counts[keep]


def download_tess_sector(tic: int, cache_dir: Path = TESS_RAW_DIR) -> dict:
    """The first SPOC 2-minute sector of a star, binned to Kepler long cadence.

    Returns {"time", "flux", "sector"}; cached in data/tess/. Raises RuntimeError
    if TESS has no 2-minute SPOC light curve of the star.
    """
    path = Path(cache_dir) / f"tic{int(tic):010d}.npz"
    if path.exists():
        with np.load(path) as saved:
            return {key: saved[key] for key in saved.files}
    import lightkurve as lk

    search = lk.search_lightcurve(f"TIC {int(tic)}", mission="TESS", author="SPOC", exptime=120)
    if len(search) == 0:
        raise RuntimeError(f"TIC {tic}: no SPOC 2-minute light curve at MAST")
    light_curve = search[0].download(flux_column="pdcsap_flux", download_dir=str(Path(cache_dir) / "mast"))
    time = np.asarray(light_curve.time.value, dtype=np.float64)
    flux = np.asarray(light_curve.flux.value, dtype=np.float64)
    good = np.isfinite(time) & np.isfinite(flux)
    if light_curve.quality is not None:
        good &= np.asarray(light_curve.quality.value) == 0
    time, flux = time[good], flux[good] / np.median(flux[good])
    time, flux = bin_to_cadence(time, flux, KEPLER_LC_CADENCE_DAYS)
    result = {"time": time, "flux": flux, "sector": np.array(int(light_curve.sector))}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **result)
    return result


def tess_spectrum(tic: int, obs_days: float = 27.0) -> tuple[np.ndarray, np.ndarray, dict]:
    """(freq, psd, info) of one TESS sector, processed exactly like a Kepler chunk.

    The PSD uses the nominal obs_days grid (27 d) so it matches the network's
    27-day training spectra bin for bin. info has the sector, span and duty cycle.
    """
    star = download_tess_sector(tic)
    time, flux_ppm = detrend(star["time"], star["flux"])
    span = time[-1] - time[0] + KEPLER_LC_CADENCE_DAYS
    freq, psd = power_spectrum(time, flux_ppm, obs_days=obs_days)
    info = {"sector": int(star["sector"]), "span_days": float(span),
            "duty_cycle": float(len(time) * KEPLER_LC_CADENCE_DAYS / obs_days)}  # fmt: skip
    return freq, psd, info
