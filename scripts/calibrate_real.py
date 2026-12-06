"""Phase 4: calibration, abstention and mass/radius on real VALIDATION stars.

For one ensemble (a checkpoint folder) this script
  1. measures how honest its raw Gaussian intervals are (coverage, PIT),
  2. fits conformal multipliers per observation length and target, and
     measures their coverage HONESTLY by cross-fitting over 5 folds of stars
     (each fold calibrated only with the other four),
  3. chooses the abstention threshold on the calibrated sigma(dnu): the
     largest one for which at most MAX_BAD_RATE of the answered chunks are
     more than 10% off in dnu (also cross-fitted to report honest numbers),
  4. propagates nu_max and dnu through the scaling relations by Monte Carlo
     and compares with the catalog mass and radius,
  5. writes <checkpoints>/calibration.json (the predictor and the app load it)
     and outputs/phase4_<checkpoints>.json / .png.

Test stars are never loaded. Run from the project root:
    python scripts/calibrate_real.py --name real_300 --checkpoints checkpoints_finetuned
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from starpulse import calibrate
from starpulse.constants import NUMAX_MAX, NUMAX_MIN
from starpulse.predict import ABSTAIN_MEMBER_DISAGREEMENT_SIGMA, load_predictor
from starpulse.real_dataset import load_all_features, select_split
from starpulse.scaling import mass, radius

ROOT = Path(__file__).resolve().parents[1]
BAD = 0.10  # "catastrophic": dnu more than 10% off (mass then > ~40% off)
MAX_BAD_RATE = 0.05  # promise for answered chunks; see DECISIONS.md P5
OUTLIER_OFFSET = 0.12  # |ln(dnu / Stello relation)| above this = "relation outlier" star
N_FOLDS = 5
N_SAMPLES = 4000  # Monte Carlo draws per chunk for mass and radius


def validation_predictions(checkpoints: Path, name: str) -> dict:
    """Raw ensemble output on every validation chunk, plus truth and residuals."""
    predictor = load_predictor(checkpoints)
    table, features = load_all_features(name, predictor.grid)
    chunks = select_split(table, features, "val", predictor.device)
    out = predictor.predict_batch(chunks.features, chunks.obs_feature)  # raw: no calibration
    ln_true = np.log(np.stack([chunks.numax.cpu().numpy(), chunks.dnu.cpu().numpy()], axis=1))
    disagreement = np.abs(out["member_ln_mean"] - out["ln_mean"][None]) / out["sigma_aleatoric"][None]
    return {
        "kic": chunks.table["kic"].to_numpy(),
        "obs_days": chunks.obs_days,
        "teff": chunks.table["teff"].to_numpy(dtype=float),
        "ln_true": ln_true,
        "ln_mean": out["ln_mean"],
        "sigma": out["sigma_total"],
        "z": (ln_true - out["ln_mean"]) / out["sigma_total"],
        "err": np.abs(np.exp(out["ln_mean"] - ln_true) - 1.0),
        # The two rules that are not tuned here: members disagree, nu_max off the trained range.
        "other_flags": (disagreement.max(axis=(0, 2)) > ABSTAIN_MEMBER_DISAGREEMENT_SIGMA)
        | (np.exp(out["ln_mean"][:, 0]) < NUMAX_MIN)
        | (np.exp(out["ln_mean"][:, 0]) > NUMAX_MAX),
    }


def coverage_table(z: np.ndarray, q: dict[float, np.ndarray] | None, obs_days: np.ndarray) -> dict:
    """{length: {target: {level: coverage}}}. q=None means Gaussian multipliers."""
    table = {}
    for days in np.unique(obs_days):
        rows = obs_days == days
        table[str(int(days))] = {
            target: {
                str(level): float(
                    np.mean(np.abs(z[rows, col]) <= q[level][rows, col])
                    if q is not None
                    else calibrate.coverage(z[rows, col], level)
                )
                for level in calibrate.LEVELS
            }
            for col, target in enumerate(calibrate.TARGETS)
        }
    return table


def abstention_cross_fitted(sigma_cal: np.ndarray, is_bad: np.ndarray, other: np.ndarray, folds) -> np.ndarray:
    """Abstain flag of every chunk, its threshold chosen without its own fold of stars."""
    abstain = np.zeros(len(sigma_cal), dtype=bool)
    for fold in np.unique(folds):
        fit = (folds != fold) & ~other
        threshold = calibrate.choose_threshold(sigma_cal[fit], is_bad[fit], MAX_BAD_RATE)
        abstain[folds == fold] = sigma_cal[folds == fold] > threshold
    return abstain | other


def residual_correlation(z: np.ndarray) -> float:
    """Correlation of the nu_max and dnu residuals (used in the mass/radius draws)."""
    return float(np.corrcoef(z[:, 0], z[:, 1])[0, 1])


def mass_radius(p: dict, sigma_cal: np.ndarray, rho: float, seed: int = 0) -> dict:
    """Monte Carlo mass and radius per chunk vs the catalog's scaling-relation values.

    ln nu_max and ln dnu are drawn as a correlated Gaussian pair (sigma = the
    calibrated 68% half-width, correlation rho from the validation residuals).
    Teff is held at the catalog value: the "truth" uses that same Teff, so
    adding its error would only widen our interval, not test it.
    """
    rng = np.random.default_rng(seed)
    n = len(sigma_cal)
    a = rng.standard_normal((n, N_SAMPLES))
    b = rho * a + np.sqrt(1 - rho**2) * rng.standard_normal((n, N_SAMPLES))
    numax = np.exp(p["ln_mean"][:, :1] + sigma_cal[:, :1] * a)
    dnu = np.exp(p["ln_mean"][:, 1:] + sigma_cal[:, 1:] * b)
    teff = p["teff"][:, None]
    true_numax, true_dnu = np.exp(p["ln_true"][:, 0]), np.exp(p["ln_true"][:, 1])
    result = {}
    for label, relation in (("mass", mass), ("radius", radius)):
        samples = relation(numax, dnu, teff)
        p16, median, p84 = np.percentile(samples, [16, 50, 84], axis=1)
        truth = relation(true_numax, true_dnu, p["teff"])
        result[label] = {"median": median, "p16": p16, "p84": p84, "truth": truth,
                         "err": np.abs(median / truth - 1), "in68": (truth >= p16) & (truth <= p84)}  # fmt: skip
    return result


def prior_leakage(p: dict, m: np.ndarray) -> dict:
    """Does the network read the comb, or lean on the training relation dnu ~ numax^0.77?

    mass_slope: slope of ln(mass from our nu_max, dnu) against ln(catalog mass)
    over the chunks `m`, Teff cancels. 1 = no shrinkage; 0 = every star gets the
    typical mass. Relation outliers are stars whose catalog dnu is more than
    OUTLIER_OFFSET from 0.26 numax^0.77: a network that leans on the relation
    gets those wrong even with a year of data.
    """
    ln_mass_true = 3 * p["ln_true"][m, 0] - 4 * p["ln_true"][m, 1]
    ln_mass_pred = 3 * p["ln_mean"][m, 0] - 4 * p["ln_mean"][m, 1]
    offset = p["ln_true"][:, 1] - np.log(0.26) - 0.77 * p["ln_true"][:, 0]
    outlier = np.abs(offset) > OUTLIER_OFFSET
    return {
        "mass_slope": float(np.polyfit(ln_mass_true, ln_mass_pred, 1)[0]),
        "relation_outlier_chunks": int((m & outlier).sum()),
        "dnu_median_err_relation_outliers": float(np.median(p["err"][m & outlier, 1])) if (m & outlier).any() else None,
        "dnu_median_err_typical": float(np.median(p["err"][m & ~outlier, 1])),
    }


def summarise_by_length(p: dict, cov_raw, cov_cal, abstain_x, mr, threshold_all) -> list[dict]:
    rows = []
    for days in np.unique(p["obs_days"]):
        m = p["obs_days"] == days
        answered = m & ~abstain_x
        rows.append({
            "obs_days": int(days),
            "chunks": int(m.sum()),
            "stars": int(len(np.unique(p["kic"][m]))),
            "coverage_raw": cov_raw[str(int(days))],
            "coverage_conformal_crossfit": cov_cal[str(int(days))],
            "abstain_rate_crossfit": float(abstain_x[m].mean()),
            "numax_median_err_all": float(np.median(p["err"][m, 0])),
            "dnu_median_err_all": float(np.median(p["err"][m, 1])),
            "dnu_bad_rate_all": float(np.mean(p["err"][m, 1] > BAD)),
            "dnu_median_err_answered": float(np.median(p["err"][answered, 1])) if answered.any() else None,
            "dnu_bad_rate_answered": float(np.mean(p["err"][answered, 1] > BAD)) if answered.any() else None,
            "numax_median_err_answered": float(np.median(p["err"][answered, 0])) if answered.any() else None,
            "mass_median_err_answered": float(np.median(mr["mass"]["err"][answered])) if answered.any() else None,
            "radius_median_err_answered": float(np.median(mr["radius"]["err"][answered])) if answered.any() else None,
            "mass_coverage68_answered": float(np.mean(mr["mass"]["in68"][answered])) if answered.any() else None,
            "radius_coverage68_answered": float(np.mean(mr["radius"]["in68"][answered])) if answered.any() else None,
            **prior_leakage(p, m),
        })  # fmt: skip
    return rows


def make_plot(p, by_length, curves, mr, abstain_x, threshold, title, path: Path) -> None:
    lengths = [r["obs_days"] for r in by_length]
    colours = dict(zip(lengths, ["#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08519c"]))
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    # 1-2: coverage of dnu and nu_max, raw vs conformal (cross-fitted)
    for ax, target in zip(axes[0, :2], calibrate.TARGETS):
        for level, style in ((0.68, "o"), (0.95, "s")):
            raw = [100 * r["coverage_raw"][target][str(level)] for r in by_length]
            cal = [100 * r["coverage_conformal_crossfit"][target][str(level)] for r in by_length]
            ax.plot(lengths, raw, style + "--", color="#999999", label=f"raw Gaussian {int(level*100)}%")
            ax.plot(lengths, cal, style + "-", color="#257de0", label=f"conformal {int(level*100)}% (cross-fitted)")
            ax.axhline(100 * level, color="#222222", linewidth=0.8, linestyle=":")
        ax.set_title(f"{'Δν' if target == 'dnu' else 'ν_max'}: truth inside the interval")
        ax.set_ylabel("% of validation chunks")
        ax.set_ylim(40, 100)

    # 3: PIT histogram of raw dnu residuals, per length
    ax = axes[0, 2]
    bins = np.linspace(0, 1, 11)
    for days in lengths:
        m = p["obs_days"] == days
        hist, _ = np.histogram(calibrate.pit(p["z"][m, 1]), bins=bins, density=True)
        ax.stairs(hist, bins, color=colours[days], linewidth=2, label=f"{days} d")
    ax.axhline(1.0, color="#222222", linewidth=0.8, linestyle=":")
    ax.set_title("PIT of raw Δν (flat = honest; U = too narrow)")
    ax.set_xlabel("Φ(z)")
    ax.set_ylabel("density")

    # 4: accuracy vs abstention, dnu, per length
    ax = axes[1, 0]
    for days in lengths:
        c = curves[str(days)]
        ax.plot(100 * np.array(c["answered_fraction"]), 100 * np.array(c["bad_rate"]),
                color=colours[days], linewidth=2, label=f"{days} d")  # fmt: skip
    ax.axhline(100 * MAX_BAD_RATE, color="#222222", linewidth=0.8, linestyle=":")
    ax.set_title("Answer only the most confident: Δν >10% off")
    ax.set_xlabel("chunks answered [%] (least sure dropped first)")
    ax.set_ylabel("answered chunks >10% off [%]")

    # 5-6: mass and radius vs catalog, answered chunks
    for ax, label in zip(axes[1, 1:], ("mass", "radius")):
        answered = ~abstain_x
        for days in lengths:
            m = answered & (p["obs_days"] == days)
            ax.scatter(mr[label]["truth"][m], mr[label]["median"][m], s=6, color=colours[days], label=f"{days} d")
        lo, hi = np.percentile(mr[label]["truth"], [1, 99])
        ax.plot([lo, hi], [lo, hi], color="#222222", linewidth=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        unit = "M☉" if label == "mass" else "R☉"
        ax.set_title(f"{label.capitalize()}, answered chunks (cross-fitted rule)")
        ax.set_xlabel(f"catalog scaling-relation {label} [{unit}]")
        ax.set_ylabel(f"network {label} [{unit}]")

    for ax in axes[0, :2]:
        ax.set_xscale("log")
        ax.set_xticks(lengths)
        ax.set_xticklabels([str(d) for d in lengths])
        ax.minorticks_off()
        ax.set_xlabel("observation length [days]")
    for ax in axes.flat:
        ax.grid(True, color="#e6e6e6", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 calibration on validation stars.")
    parser.add_argument("--name", default="real_300")
    parser.add_argument("--checkpoints", default="checkpoints_finetuned")
    args = parser.parse_args()
    checkpoints = ROOT / args.checkpoints

    p = validation_predictions(checkpoints, args.name)
    folds = calibrate.star_folds(p["kic"], N_FOLDS)

    # 1-2. Coverage: raw, and conformal with cross-fitting.
    cov_raw = coverage_table(p["z"], None, p["obs_days"])
    q_x = {lvl: calibrate.cross_fitted_multipliers(p["z"], p["obs_days"], folds, lvl) for lvl in calibrate.LEVELS}
    cov_cal = coverage_table(p["z"], q_x, p["obs_days"])
    multipliers = calibrate.fit_calibration(p["z"], p["obs_days"])  # final: all validation stars

    # 3. Abstention on the calibrated 68% half-width of ln dnu.
    is_bad = p["err"][:, 1] > BAD
    sigma_cal_x = q_x[0.68] * p["sigma"]  # cross-fitted calibrated sigma (honest numbers)
    abstain_x = abstention_cross_fitted(sigma_cal_x[:, 1], is_bad, p["other_flags"], folds)
    sigma_cal = np.stack([[calibrate.multiplier(multipliers, d, t, 0.68) for t in calibrate.TARGETS]
                          for d in p["obs_days"]]) * p["sigma"]  # fmt: skip
    threshold = calibrate.choose_threshold(sigma_cal[~p["other_flags"], 1], is_bad[~p["other_flags"]], MAX_BAD_RATE)
    curves = {str(int(d)): calibrate.abstention_curve(sigma_cal_x[p["obs_days"] == d, 1], p["err"][p["obs_days"] == d, 1])
              for d in np.unique(p["obs_days"])}  # fmt: skip
    curves["all"] = calibrate.abstention_curve(sigma_cal_x[:, 1], p["err"][:, 1])

    # 4. Mass and radius.
    rho = residual_correlation(p["z"])
    mr = mass_radius(p, sigma_cal_x, rho)

    by_length = summarise_by_length(p, cov_raw, cov_cal, abstain_x, mr, threshold)
    answered = ~abstain_x
    calibration = {
        "multipliers": multipliers,
        "abstain_dnu_rel_sigma": threshold,
        "fitted_on": f"{args.name} validation stars ({len(np.unique(p['kic']))} stars, {len(p['kic'])} chunks)",
        "rule": f"abstain if calibrated sigma(ln dnu) > threshold; threshold = largest with "
                f"<= {MAX_BAD_RATE:.0%} of answered chunks > {BAD:.0%} off in dnu",
    }  # fmt: skip
    calibrate.save(calibration, checkpoints / "calibration.json")
    report = {
        **calibration,
        "checkpoints": args.checkpoints,
        "residual_correlation_numax_dnu": rho,
        "overall_crossfit": {
            "abstain_rate": float(abstain_x.mean()),
            "dnu_bad_rate_answered": float(np.mean(is_bad[answered])),
            "dnu_median_err_answered": float(np.median(p["err"][answered, 1])),
            "abstained_by_other_rules": int(p["other_flags"].sum()),
        },
        "by_obs_length": by_length,
        "abstention_curves_crossfit": curves,
    }
    out = ROOT / "outputs" / f"phase4_{args.checkpoints}"
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_plot(p, by_length, curves, mr, abstain_x, threshold,
              f"Phase 4, {args.checkpoints}: {calibration['fitted_on']}; test stars untouched",
              out.with_suffix(".png"))  # fmt: skip

    print(f"threshold on calibrated sigma(ln dnu): {threshold:.4f}   residual corr: {rho:.2f}")
    print(json.dumps(report["overall_crossfit"], indent=1))
    for r in by_length:
        cr, cc = r["coverage_raw"]["dnu"], r["coverage_conformal_crossfit"]["dnu"]
        print(f"{r['obs_days']:>4} d  dnu cov68 {cr['0.68']:.2f}->{cc['0.68']:.2f}  cov95 {cr['0.95']:.2f}->{cc['0.95']:.2f}"
              f"  abstain {r['abstain_rate_crossfit']:.2f}  bad(all) {r['dnu_bad_rate_all']:.3f}"
              f"  bad(ans) {r['dnu_bad_rate_answered']}  M err {r['mass_median_err_answered']}"
              f"  M cov68 {r['mass_coverage68_answered']}  M slope {r['mass_slope']:.2f}"
              f"  dnu err outliers/typical {r['dnu_median_err_relation_outliers']}/{r['dnu_median_err_typical']:.4f}")  # fmt: skip
    print(f"Saved {checkpoints / 'calibration.json'} and {out}.json/.png")


if __name__ == "__main__":
    main()
