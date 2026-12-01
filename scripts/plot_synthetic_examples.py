"""Plot a few simulated power spectra at 27 and 365 days.

Run from the project root:
    python scripts/plot_synthetic_examples.py

Writes outputs/synthetic_examples.png: one row per star (nu_max = 30, 80,
200 uHz), one column per observation length. Each panel shows one noisy
spectrum (what a telescope would give us) and the mean model underneath it.
The point of the figure: at 27 days the bins are 13.5 times wider than at
365 days, so the comb of modes is barely sampled.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file; no window needed
import matplotlib.pyplot as plt
import torch

from starpulse import fisher, simulate
from starpulse.constants import bin_width_uhz

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
NUMAX_VALUES = (30.0, 80.0, 200.0)  # uHz
OBS_DAYS = (27.0, 365.0)
SEED = 0

NOISY_COLOUR = "#9c9c9c"
MODEL_COLOUR = "#257de0"
TEXT_COLOUR = "#191919"
MUTED_COLOUR = "#666666"
GRID_COLOUR = "#e4e4e4"


def simulate_one(star: dict[str, torch.Tensor], obs_days: float, generator: torch.Generator):
    """Frequencies, one noisy spectrum and the mean model for one star."""
    freq = simulate.frequency_grid(obs_days)
    mean = simulate.mean_psd(freq, star)
    noisy = simulate.add_noise(mean, generator)
    return freq.numpy(), noisy[0].numpy(), mean[0].numpy()


def draw_panel(axis: plt.Axes, star: dict[str, torch.Tensor], obs_days: float, generator: torch.Generator) -> None:
    """One log-log panel: noisy spectrum in grey, mean model in blue."""
    freq, noisy, mean = simulate_one(star, obs_days, generator)
    axis.plot(freq, noisy, color=NOISY_COLOUR, linewidth=0.6, label="one noisy realisation")
    axis.plot(freq, mean, color=MODEL_COLOUR, linewidth=1.4, label="mean model")
    axis.axvline(float(star["numax"]), color=MUTED_COLOUR, linewidth=0.8, linestyle=":")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlim(1.0, freq[-1])
    axis.set_ylim(mean.min() / 30.0, mean[freq >= 1.0].max() * 30.0)
    title = (
        f"ν_max = {float(star['numax']):g} μHz, Δν = {float(star['dnu']):.2f} μHz, "
        f"T = {obs_days:g} d (bin {bin_width_uhz(obs_days):.3f} μHz)"
    )
    axis.set_title(title, fontsize=9, color=TEXT_COLOUR, loc="left")
    axis.grid(True, which="major", color=GRID_COLOUR, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED_COLOUR, labelsize=8)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def main() -> None:
    """Build the grid of panels and save it."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    generator = torch.Generator().manual_seed(SEED)
    figure, axes = plt.subplots(len(NUMAX_VALUES), len(OBS_DAYS), figsize=(12, 9.5), sharex=True)
    for row, numax in enumerate(NUMAX_VALUES):
        star = fisher.typical_star(numax)
        for column, obs_days in enumerate(OBS_DAYS):
            draw_panel(axes[row, column], star, obs_days, generator)
    for axis in axes[-1, :]:
        axis.set_xlabel("Frequency (μHz)", color=TEXT_COLOUR)
    for axis in axes[:, 0]:
        axis.set_ylabel("PSD (ppm² / μHz)", color=TEXT_COLOUR)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left", labelcolor=TEXT_COLOUR)
    figure.suptitle(
        "Synthetic red-giant spectra: the same three stars observed for 27 and 365 days "
        "(dotted line marks ν_max)",
        color=TEXT_COLOUR, x=0.01, ha="left", fontsize=12,
    )  # fmt: skip
    figure.tight_layout()
    path = OUTPUT_DIR / "synthetic_examples.png"
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
