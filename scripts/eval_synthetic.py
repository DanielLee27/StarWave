"""Synthetic-only sanity check of the trained ensemble.

For each observation length, simulate fresh stars (a seed never used in
training or validation) and report

  * the median absolute relative error of nu_max and dnu,
  * the empirical coverage of the 68% and 95% intervals
    (how often the true value really lies inside the predicted interval).

This says the network can learn the simulator. It says NOTHING about real
stars: that is the sim-to-real test on Kepler chunks, done later.

Run from the project root:   python scripts/eval_synthetic.py
Writes outputs/synthetic_eval.json and outputs/synthetic_eval.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np

from starpulse.constants import OBS_LENGTHS_DAYS
from starpulse.predict import ABSTAIN_DNU_REL_SIGMA, Z_68, Z_95, Predictor, load_predictor
from starpulse.train import make_generators, simulate_batch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_SEED = 424_242  # different from every training seed and the validation seed
STARS_PER_LENGTH = 500

# Colours: one per parameter (identity), fixed order.
COLOUR_NUMAX = "#257de0"
COLOUR_DNU = "#f47230"
COLOUR_REFERENCE = "#666666"


def coverage(ln_true: np.ndarray, ln_mean: np.ndarray, sigma: np.ndarray, z: float) -> float:
    """Fraction of stars whose true value lies within mean -+ z * sigma."""
    inside = np.abs(ln_true - ln_mean) <= z * sigma
    return float(inside.mean())


def evaluate_length(predictor: Predictor, obs_days: int, generators: tuple) -> dict:
    """All metrics for one observation length."""
    batch = simulate_batch(STARS_PER_LENGTH, obs_days, generators, predictor.device, predictor.grid)
    prediction = predictor.predict_batch(batch.features, batch.obs_feature)

    true = {"numax": batch.numax.cpu().numpy(), "dnu": batch.dnu.cpu().numpy()}
    result: dict = {"obs_days": obs_days, "n_stars": STARS_PER_LENGTH}
    for column, name in enumerate(("numax", "dnu")):
        ln_true = np.log(true[name])
        ln_mean = prediction["ln_mean"][:, column]
        sigma = prediction["sigma_total"][:, column]
        relative_error = np.exp(ln_mean) / true[name] - 1.0
        result[name] = {
            "median_abs_rel_err": float(np.median(np.abs(relative_error))),
            "median_rel_sigma": float(np.median(sigma)),
            "coverage68": coverage(ln_true, ln_mean, sigma, Z_68),
            "coverage95": coverage(ln_true, ln_mean, sigma, Z_95),
            "median_aleatoric": float(np.median(prediction["sigma_aleatoric"][:, column])),
            "median_epistemic": float(np.median(prediction["sigma_epistemic"][:, column])),
        }

    # Reference: how well would the Stello relation alone predict dnu if nu_max
    # were known exactly? A network no better than this has not read the comb,
    # it has only learned the training prior.
    dnu_from_relation = 0.26 * true["numax"] ** 0.77
    result["dnu_prior_only_median_abs_rel_err"] = float(
        np.median(np.abs(dnu_from_relation / true["dnu"] - 1.0))
    )
    dnu_sigma = prediction["sigma_total"][:, 1]
    result["fraction_dnu_sigma_above_provisional_threshold"] = float(
        (dnu_sigma > ABSTAIN_DNU_REL_SIGMA).mean()
    )
    return result


def plot_results(results: list[dict], n_members: int, path: Path) -> None:
    """Two panels: error vs observation length, coverage vs observation length."""
    days = [r["obs_days"] for r in results]
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))

    # --- left: median absolute relative error (percent)
    for name, label, colour in (("numax", "nu_max", COLOUR_NUMAX), ("dnu", "Delta_nu", COLOUR_DNU)):
        errors = [100 * r[name]["median_abs_rel_err"] for r in results]
        left.plot(days, errors, "-o", color=colour, linewidth=2, markersize=7, label=label)
    reference = [100 * r["dnu_prior_only_median_abs_rel_err"] for r in results]
    left.plot(days, reference, "--", color=COLOUR_REFERENCE, linewidth=1.5,
              label="Delta_nu from the prior relation alone")  # fmt: skip
    left.set_ylabel("median |relative error|  [%]")
    left.set_ylim(bottom=0)
    left.set_title("Error vs observation length")
    left.legend(frameon=False)

    # --- right: empirical coverage of the 68% and 95% intervals
    for level, style in (("coverage68", "-o"), ("coverage95", "-s")):
        for name, label, colour in (("numax", "nu_max", COLOUR_NUMAX), ("dnu", "Delta_nu", COLOUR_DNU)):
            values = [100 * r[name][level] for r in results]
            right.plot(days, values, style, color=colour, linewidth=2, markersize=7,
                       label=f"{label}, {level[-2:]}% interval")  # fmt: skip
    for nominal in (68.3, 95.0):
        right.axhline(nominal, color=COLOUR_REFERENCE, linestyle="--", linewidth=1.5)
        right.text(days[-1], nominal + 0.8, f"nominal {nominal:.0f}%", ha="right",
                   color=COLOUR_REFERENCE, fontsize=9)  # fmt: skip
    right.set_ylabel("true value inside interval  [% of stars]")
    right.set_ylim(50, 100)
    right.set_title("Coverage vs observation length")
    right.legend(frameon=False, fontsize=9, loc="lower right")

    for axis in (left, right):
        axis.set_xscale("log")
        axis.set_xticks(days)
        axis.set_xticklabels([str(d) for d in days])
        axis.minorticks_off()
        axis.set_xlabel("observation length  [days]")
        axis.grid(True, color="#e6e6e6", linewidth=0.8)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    figure.suptitle(
        f"SYNTHETIC-ONLY sanity check ({n_members}-member ensemble, "
        f"{STARS_PER_LENGTH} simulated stars per length; not real data)"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def print_table(results: list[dict]) -> None:
    """The same numbers as the figure, as text."""
    print("T[d]  numax_err%  dnu_err%  (prior-only dnu%)  cov68 numax/dnu   cov95 numax/dnu   frac sigma_dnu>thr")
    for r in results:
        print(
            f"{r['obs_days']:4d}  {100 * r['numax']['median_abs_rel_err']:9.2f}  "
            f"{100 * r['dnu']['median_abs_rel_err']:8.2f}  "
            f"{100 * r['dnu_prior_only_median_abs_rel_err']:16.2f}   "
            f"{100 * r['numax']['coverage68']:5.1f} / {100 * r['dnu']['coverage68']:5.1f}    "
            f"{100 * r['numax']['coverage95']:5.1f} / {100 * r['dnu']['coverage95']:5.1f}    "
            f"{r['fraction_dnu_sigma_above_provisional_threshold']:.2f}"
        )


def main() -> None:
    """Evaluate, print, save JSON and figure."""
    predictor = load_predictor(PROJECT_ROOT / "checkpoints")
    generators = make_generators(EVAL_SEED, predictor.device)
    results = [evaluate_length(predictor, obs_days, generators) for obs_days in OBS_LENGTHS_DAYS]
    print_table(results)

    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    summary = {
        "note": "synthetic-only sanity check; not a result on real stars",
        "n_members": predictor.n_members,
        "eval_seed": EVAL_SEED,
        "provisional_abstain_dnu_rel_sigma": ABSTAIN_DNU_REL_SIGMA,
        "per_length": results,
    }
    (output_dir / "synthetic_eval.json").write_text(json.dumps(summary, indent=2))
    plot_results(results, predictor.n_members, output_dir / "synthetic_eval.png")
    print(f"saved {output_dir / 'synthetic_eval.json'} and synthetic_eval.png")


if __name__ == "__main__":
    main()
