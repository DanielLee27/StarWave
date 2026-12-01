"""Phase 0: see a star ring.

Downloads four quarters (~368 days) of Kepler data for the red giant
KIC 4448777, computes its power spectrum, runs the classical (lightkurve)
estimate of nu_max and Delta_nu, and compares with the catalog.

Run:  python scripts/phase0_see_the_star_ring.py

Writes outputs/phase0_kic4448777.png and outputs/phase0_kic4448777.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file; no window needed
import matplotlib.pyplot as plt
import numpy as np

from starpulse.baseline import classical_estimate
from starpulse.constants import KEPLER_LC_NYQUIST
from starpulse.data_kepler import (
    DETREND_SIGMA_DAYS,
    PROJECT_ROOT,
    YU2018_TABLE,
    detrend,
    download_light_curve,
    load_yu2018_catalog,
    power_spectrum,
)

KIC = 4448777
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Colours: grey for raw data, then one fixed colour per thing that is marked.
COLOUR_RAW = "#b9b9b9"
COLOUR_SMOOTH = "#257de0"
COLOUR_LIGHTKURVE = "#f47230"
COLOUR_CATALOG = "#191919"
COLOUR_TEXT = "#666666"


def running_mean(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Average every point with its neighbours (window of `n_bins` bins).

    A raw power spectrum is very noisy (every bin scatters by 100%), so the
    hump is easier to see after smoothing.
    """
    kernel = np.ones(n_bins) / n_bins
    return np.convolve(values, kernel, mode="same")


def catalog_values(kic: int) -> dict:
    """The catalog row of one star, as a plain dictionary of floats."""
    catalog = load_yu2018_catalog()
    rows = catalog[catalog["kic"] == kic]
    if len(rows) == 0:
        raise RuntimeError(f"KIC {kic} is not in the Yu et al. 2018 catalog")
    row = rows.iloc[0]
    wanted = ["numax", "numax_err", "dnu", "dnu_err", "teff", "teff_err",
              "mass_nocor", "radius_nocor"]  # fmt: skip
    return {name: float(row[name]) for name in wanted}


def make_plot(
    freq: np.ndarray, psd: np.ndarray, estimate: dict, catalog: dict, path: Path
) -> None:
    """Left: whole spectrum on log-log axes. Right: zoom on the oscillations."""
    bin_width = freq[1] - freq[0]
    smooth_bins = max(3, int(round(1.0 / bin_width)))  # ~1 uHz running mean
    smooth = running_mean(psd, smooth_bins)

    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 5))

    # ---- left: log-log overview
    left.loglog(freq, psd, color=COLOUR_RAW, linewidth=0.5, label="power spectrum (368 days)")
    left.loglog(freq, smooth, color=COLOUR_SMOOTH, linewidth=2, label="1 uHz running mean")
    left.axvline(catalog["numax"], color=COLOUR_CATALOG, linestyle="--", linewidth=1,
                 label=f"catalog nu_max = {catalog['numax']:.1f} uHz")  # fmt: skip
    if estimate["numax"] is not None:
        left.axvline(estimate["numax"], color=COLOUR_LIGHTKURVE, linewidth=1, alpha=0.9,
                     label=f"lightkurve nu_max = {estimate['numax']:.1f} uHz")  # fmt: skip
    # Below ~2 uHz the detrending filter has removed power (see detrend()).
    left.axvspan(0.5, 2.0, color="#efefef", zorder=0)
    left.text(0.55, 0.98, "suppressed by\nthe detrending", color=COLOUR_TEXT, fontsize=8,
              transform=left.get_xaxis_transform(), va="top")  # fmt: skip
    left.set_xlim(0.5, KEPLER_LC_NYQUIST)
    left.set_ylim(0.02 * np.median(psd), 30 * smooth.max())
    left.set_xlabel("frequency [uHz]")
    left.set_ylabel("power spectral density [ppm$^2$/uHz]")
    left.set_title(f"KIC {KIC}: granulation slope + oscillation hump")
    left.legend(loc="lower left", fontsize=8, frameon=False)

    # ---- right: linear zoom, where the comb of modes is visible
    zoom_low = catalog["numax"] - 3.5 * catalog["dnu"]
    zoom_high = min(catalog["numax"] + 3.5 * catalog["dnu"], KEPLER_LC_NYQUIST)
    in_zoom = (freq > zoom_low) & (freq < zoom_high)
    right.plot(freq[in_zoom], psd[in_zoom], color=COLOUR_RAW, linewidth=0.6)
    light_smooth = running_mean(psd, max(3, smooth_bins // 5))
    right.plot(freq[in_zoom], light_smooth[in_zoom], color=COLOUR_SMOOTH, linewidth=1.5)
    right.axvline(catalog["numax"], color=COLOUR_CATALOG, linestyle="--", linewidth=1.5)
    if estimate["numax"] is not None:
        right.axvline(estimate["numax"], color=COLOUR_LIGHTKURVE, linewidth=2, alpha=0.8)

    # A ruler of length Delta_nu: the comb repeats with this spacing.
    top = float(light_smooth[in_zoom].max())
    if estimate["dnu"] is not None:
        ruler_start = zoom_low + 0.3 * catalog["dnu"]
        right.annotate("", xy=(ruler_start + estimate["dnu"], 1.15 * top),
                       xytext=(ruler_start, 1.15 * top),
                       arrowprops={"arrowstyle": "<->", "color": COLOUR_LIGHTKURVE})  # fmt: skip
        right.text(ruler_start, 1.22 * top,
                   f"lightkurve Delta_nu = {estimate['dnu']:.2f} uHz\n"
                   f"(catalog {catalog['dnu']:.2f} uHz)", color=COLOUR_TEXT, fontsize=9)  # fmt: skip
    right.set_ylim(0, 1.5 * top)
    right.set_xlim(zoom_low, zoom_high)
    right.set_xlabel("frequency [uHz]")
    right.set_ylabel("power spectral density [ppm$^2$/uHz]")
    right.set_title("Zoom (linear axes): the comb of oscillation modes")

    for axis in (left, right):
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    print(f"Downloading KIC {KIC} (Kepler long cadence, quarters 2-5) ...")
    star = download_light_curve(KIC, n_quarters=4)
    quarters = sorted(int(q) for q in np.unique(star["quarter"]))
    span_days = float(star["time"][-1] - star["time"][0])
    print(f"  quarters {quarters}, {len(star['time'])} points, {span_days:.1f} days")

    time, flux_ppm = detrend(star["time"], star["flux"], star["quarter"])
    print(f"  after detrending: {len(time)} points, scatter {np.std(flux_ppm):.0f} ppm")

    freq, psd = power_spectrum(time, flux_ppm)
    bin_width = freq[1] - freq[0]
    print(f"  spectrum: {len(freq)} bins of {bin_width:.4f} uHz up to {freq[-1]:.1f} uHz")
    print(f"  Parseval check: integral of PSD = {np.sum(psd) * bin_width:.0f} ppm^2, "
          f"variance = {np.var(flux_ppm):.0f} ppm^2")  # fmt: skip

    estimate = classical_estimate(freq, psd)
    catalog = catalog_values(KIC)

    print("\nClassical estimate (lightkurve seismology, method acf2d):")
    if estimate["numax"] is not None:
        print(f"  nu_max   = {estimate['numax']:.2f} uHz   "
              f"(catalog {catalog['numax']:.2f} +- {catalog['numax_err']:.2f})")  # fmt: skip
    if estimate["dnu"] is not None:
        print(f"  Delta_nu = {estimate['dnu']:.3f} uHz  "
              f"(catalog {catalog['dnu']:.3f} +- {catalog['dnu_err']:.3f})")  # fmt: skip
    if not estimate["detected"]:
        print(f"  FAILED: {estimate['reason']}")

    plot_path = OUTPUT_DIR / f"phase0_kic{KIC}.png"
    json_path = OUTPUT_DIR / f"phase0_kic{KIC}.json"
    make_plot(freq, psd, estimate, catalog, plot_path)

    summary = {
        "kic": KIC,
        "quarters": quarters,
        "n_points": int(len(time)),
        "span_days": span_days,
        "detrend": f"Gaussian running mean, sigma = {DETREND_SIGMA_DAYS} days, per quarter",
        "bin_width_uhz": float(bin_width),
        "nyquist_uhz": float(KEPLER_LC_NYQUIST),
        "variance_ppm2": float(np.var(flux_ppm)),
        "psd_integral_ppm2": float(np.sum(psd) * bin_width),
        "lightkurve": estimate,
        "catalog": catalog,
        "catalog_source": f"Yu et al. 2018, ApJS 236, 42 (VizieR {YU2018_TABLE})",
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {plot_path}\nSaved {json_path}")


if __name__ == "__main__":
    main()
