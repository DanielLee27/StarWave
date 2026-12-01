"""Plot the Cramer-Rao bound on dnu and nu_max against observation length.

Run from the project root:
    python scripts/plot_crb.py

Writes outputs/crb_vs_obs_length.png and outputs/crb_vs_obs_length.json.

Three representative red giants (nu_max = 30, 80, 200 uHz, every other
parameter at its prior median) are "observed" for 27 ... 365 days. For each we
compute the best relative precision any unbiased estimator could reach.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file; no window needed
import matplotlib.pyplot as plt

from starpulse import fisher
from starpulse.constants import OBS_LENGTHS_DAYS, bin_width_uhz

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
NUMAX_VALUES = (30.0, 80.0, 200.0)  # uHz
PLOTTED_PARAMS = ("dnu", "numax")
PARAM_LABELS = {"dnu": "Δν", "numax": "ν_max"}
# The slope is fitted only where the bin width is below the mode linewidth.
SLOPE_MIN_DAYS = 80

# Colours: first three slots of a colour-blind-checked categorical palette.
SERIES_COLOURS = ("#257de0", "#f47230", "#00b894")
TEXT_COLOUR = "#191919"
MUTED_COLOUR = "#666666"
GRID_COLOUR = "#e4e4e4"


def loglog_slope(x: list[float], y: list[float]) -> float:
    """Least-squares slope of ln(y) against ln(x): the exponent p in y ~ x^p."""
    log_x = [math.log(value) for value in x]
    log_y = [math.log(value) for value in y]
    mean_x = sum(log_x) / len(log_x)
    mean_y = sum(log_y) / len(log_y)
    numerator = sum((a - mean_x) * (b - mean_y) for a, b in zip(log_x, log_y))
    denominator = sum((a - mean_x) ** 2 for a in log_x)
    return numerator / denominator


def compute_star(numax: float) -> dict:
    """CRB of one star at every observation length, plus the fitted slopes."""
    star = fisher.typical_star(numax)
    days = [float(d) for d in OBS_LENGTHS_DAYS]
    bounds = [fisher.crb(star, d) for d in days]

    result = {
        "theta": {name: float(value) for name, value in star.items()},
        "obs_days": days,
        "bin_width_uhz": [bin_width_uhz(d) for d in days],
        "relative_crb": {},
        "loglog_slope_all_lengths": {},
        f"loglog_slope_from_{SLOPE_MIN_DAYS}_days": {},
    }
    long_days = [d for d in days if d >= SLOPE_MIN_DAYS]
    for name in PLOTTED_PARAMS:
        values = [b[name] for b in bounds]
        long_values = [v for d, v in zip(days, values) if d >= SLOPE_MIN_DAYS]
        result["relative_crb"][name] = values
        result["loglog_slope_all_lengths"][name] = loglog_slope(days, values)
        result[f"loglog_slope_from_{SLOPE_MIN_DAYS}_days"][name] = loglog_slope(long_days, long_values)
    return result


def draw_panel(axis: plt.Axes, results: dict[str, dict], name: str) -> None:
    """One log-log panel: relative CRB (in %) of parameter `name` for every star."""
    for colour, star in zip(SERIES_COLOURS, results.values()):
        label = f"ν_max = {star['theta']['numax']:g} μHz"
        days = star["obs_days"]
        percent = [100.0 * value for value in star["relative_crb"][name]]
        axis.plot(days, percent, color=colour, linewidth=2, marker="o", markersize=6, label=label)

    # Reference line with slope -1/2, anchored on the last point of the first star.
    first = next(iter(results.values()))
    anchor_days = first["obs_days"][-1]
    anchor_value = 100.0 * first["relative_crb"][name][-1] * 1.6
    reference = [anchor_value * math.sqrt(anchor_days / d) for d in first["obs_days"]]
    axis.plot(first["obs_days"], reference, color=MUTED_COLOUR, linewidth=1, linestyle="--",
              label="slope −1/2 (σ ∝ T^−1/2)")  # fmt: skip

    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xticks(list(OBS_LENGTHS_DAYS))
    axis.set_xticklabels([str(d) for d in OBS_LENGTHS_DAYS])
    axis.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    # Label 1, 2 and 5 in every decade so each panel has several readable ticks.
    axis.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10.0, subs=(1.0, 2.0, 5.0)))
    axis.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    axis.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axis.set_xlabel("Observation length T (days)", color=TEXT_COLOUR)
    axis.set_ylabel(f"Relative CRB on {PARAM_LABELS[name]} (%)", color=TEXT_COLOUR)
    axis.set_title(f"Best possible precision on {PARAM_LABELS[name]}", color=TEXT_COLOUR, loc="left")
    axis.grid(True, which="major", color=GRID_COLOUR, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED_COLOUR)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID_COLOUR)


def make_figure(results: dict[str, dict], path: Path) -> None:
    """Two panels side by side (dnu and nu_max); each has its own y-axis."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for axis, name in zip(axes, PLOTTED_PARAMS):
        draw_panel(axis, results, name)
    axes[0].legend(frameon=False, labelcolor=TEXT_COLOUR, loc="lower left")
    figure.suptitle(
        "Cramér–Rao bound vs observation length (all 11 model parameters free)",
        color=TEXT_COLOUR, x=0.01, ha="left", fontsize=12,
    )  # fmt: skip
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def print_table(results: dict[str, dict]) -> None:
    """Print the numbers so they can be copied into the README."""
    for label, star in results.items():
        print(label)
        for name in PLOTTED_PARAMS:
            cells = [f"{int(d)} d: {100 * v:.3f}%" for d, v in zip(star["obs_days"], star["relative_crb"][name])]
            slope_all = star["loglog_slope_all_lengths"][name]
            slope_long = star[f"loglog_slope_from_{SLOPE_MIN_DAYS}_days"][name]
            print(f"  {name:6s} " + " | ".join(cells))
            print(f"         slope (all) = {slope_all:.3f}, slope (T >= {SLOPE_MIN_DAYS} d) = {slope_long:.3f}")


def main() -> None:
    """Compute, print, save JSON and save the figure."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    results = {}
    for numax in NUMAX_VALUES:
        results[f"numax = {numax:g} uHz"] = compute_star(numax)  # ASCII key: safe on any console
    print_table(results)

    payload = {
        "description": "Relative 1-sigma Cramer-Rao bounds (0.01 = 1%), marginal over all 11 parameters.",
        "low_freq_cut_uhz": fisher.LOW_FREQ_CUT_UHZ,
        "stars": results,
    }
    json_path = OUTPUT_DIR / "crb_vs_obs_length.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    png_path = OUTPUT_DIR / "crb_vs_obs_length.png"
    make_figure(results, png_path)
    print(f"wrote {png_path}")
    print(f"wrote {json_path}")


if __name__ == "__main__":
    main()
