"""Phase 5: the signature figure. Error and coverage against observation length.

For one ensemble (with the calibration.json fitted on validation stars) and
one split, per observation length:
  * 1-sigma-equivalent error = 68th percentile of |relative error| (a
    Gaussian's 1 sigma), so it can be compared with the Cramer-Rao bound,
    with a 16-84% band from resampling STARS (chunks of a star are not independent);
  * classical baseline (a missing answer counts as an infinite error);
  * the network on all chunks and on the chunks it answers;
  * "relation only": dnu = 0.26 numax^0.77 applied to the catalog nu_max;
  * the Cramer-Rao bound, median over the evaluated stars (a typical star at
    each star's catalog nu_max and dnu);
  * calibrated 68% / 95% coverage, and how often the network answers.
If the network is ever below the bound, that is a red flag (prior leakage)
and is written into the report.

THE TEST SPLIT RUNS ONCE. `--split test` needs `--final`, and writes
outputs/phase5_TEST_RUN.json; a second test run is refused unless
`--second-test-run` is given, and that run is then recorded as such.

    python scripts/evaluate.py --name real_1500 --checkpoints checkpoints_finetuned --split val
    python scripts/evaluate.py --name real_1500 --checkpoints checkpoints_finetuned --split test --final
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from starpulse import calibrate, fisher
from starpulse.constants import NUMAX_MAX, NUMAX_MIN, OBS_LENGTHS_DAYS
from starpulse.predict import ABSTAIN_MEMBER_DISAGREEMENT_SIGMA, load_predictor
from starpulse.real_dataset import load_all_features, select_split
from starpulse.scaling import mass

ROOT = Path(__file__).resolve().parents[1]
TEST_LOG = ROOT / "outputs" / "phase5_TEST_RUN.json"
N_BOOTSTRAP = 300
SIGMA_PERCENTILE = 68.27  # |error| below this percentile <-> within 1 sigma for a Gaussian


def one_sigma(err: np.ndarray) -> float:
    return float(np.percentile(err, SIGMA_PERCENTILE)) if len(err) else math.nan


def star_bootstrap(err: np.ndarray, kic: np.ndarray, rng) -> list[float]:
    """16-84% range of one_sigma(err) when the STARS are resampled with replacement."""
    stars = np.unique(kic)
    rows_of = {s: np.flatnonzero(kic == s) for s in stars}
    values = [one_sigma(err[np.concatenate([rows_of[s] for s in rng.choice(stars, len(stars))])])
              for _ in range(N_BOOTSTRAP)]  # fmt: skip
    return [float(np.percentile(values, 16)), float(np.percentile(values, 84))]


def crb_by_star(numax: np.ndarray, dnu: np.ndarray, prior_dnu_scatter: float | None = None) -> dict[int, dict[str, float]]:
    """{obs_days: median relative bound over the given stars} for nu_max and dnu.

    prior_dnu_scatter=None: the ordinary (unbiased) CRB. A number: the Bayesian
    (van Trees) bound with the simulator prior of that dnu scatter.
    """
    out = {}
    for days in OBS_LENGTHS_DAYS:
        bounds = []
        for nu, dn in zip(numax, dnu):
            star = fisher.typical_star(float(nu))
            star["dnu"] = torch.tensor([float(dn)], dtype=torch.float64)
            bounds.append(fisher.crb(star, float(days), prior_dnu_scatter=prior_dnu_scatter))
        out[days] = {k: float(np.median([b[k] for b in bounds])) for k in ("numax", "dnu")}
    return out


def training_dnu_scatter(checkpoints: Path) -> float:
    """The dnu prior scatter the ensemble was pre-trained with (older checkpoints: 0.06)."""
    member = torch.load(sorted(checkpoints.glob("member_*.pt"))[0], map_location="cpu", weights_only=True)
    return float(member["train_config"].get("dnu_scatter", 0.06))


def guard_test_run(args) -> None:
    if args.split != "test":
        return
    if not args.final:
        raise SystemExit("--split test is the one-shot final evaluation; add --final to confirm.")
    if TEST_LOG.exists() and not args.second_test_run:
        raise SystemExit(f"The test split was already evaluated ({TEST_LOG}). Refusing to run it again.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 signature figure.")
    parser.add_argument("--name", default="real_300")
    parser.add_argument("--checkpoints", default="checkpoints_finetuned")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--final", action="store_true", help="confirm the one-shot test run")
    parser.add_argument("--second-test-run", action="store_true", help="re-run test (recorded)")
    args = parser.parse_args()
    guard_test_run(args)

    predictor = load_predictor(ROOT / args.checkpoints)
    if predictor.calibration is None:
        raise SystemExit(f"No calibration.json in {args.checkpoints}; run scripts/calibrate_real.py first.")
    table, features = load_all_features(args.name, predictor.grid)
    chunks = select_split(table, features, args.split, predictor.device)
    out = predictor.predict_batch(chunks.features, chunks.obs_feature)
    part, obs = chunks.table, chunks.obs_days
    kic = part["kic"].to_numpy()
    ln_true = np.log(part[["numax", "dnu"]].to_numpy(dtype=float))
    err = np.abs(np.exp(out["ln_mean"] - ln_true) - 1.0)
    z = (ln_true - out["ln_mean"]) / out["sigma_total"]

    # Calibrated multipliers and the abstention rule, exactly as the predictor applies them.
    cal = predictor.calibration
    q = {lvl: np.array([[calibrate.multiplier(cal["multipliers"], d, t, lvl) for t in calibrate.TARGETS]
                        for d in obs]) for lvl in calibrate.LEVELS}  # fmt: skip
    sigma_cal = q[0.68] * out["sigma_total"]
    disagreement = np.abs(out["member_ln_mean"] - out["ln_mean"][None]) / out["sigma_aleatoric"][None]
    numax_net = np.exp(out["ln_mean"][:, 0])
    abstain = ((sigma_cal[:, 1] > cal["abstain_dnu_rel_sigma"])
               | (disagreement.max(axis=(0, 2)) > ABSTAIN_MEMBER_DISAGREEMENT_SIGMA)
               | (numax_net < NUMAX_MIN) | (numax_net > NUMAX_MAX))  # fmt: skip

    base_err = np.abs(part[["numax_rel_err", "dnu_rel_err"]].to_numpy(dtype=float))
    base_err[~np.isfinite(base_err)] = np.inf  # no answer = infinitely wrong
    relation_err = np.abs(0.26 * np.exp(ln_true[:, 0]) ** 0.77 / np.exp(ln_true[:, 1]) - 1.0)
    mass_err = np.abs(np.exp(3 * (out["ln_mean"][:, 0] - ln_true[:, 0]) - 4 * (out["ln_mean"][:, 1] - ln_true[:, 1])) - 1)

    stars = part.drop_duplicates("kic")
    bound = crb_by_star(stars["numax"].to_numpy(), stars["dnu"].to_numpy())
    prior_scatter = training_dnu_scatter(ROOT / args.checkpoints)
    bayes = crb_by_star(stars["numax"].to_numpy(), stars["dnu"].to_numpy(), prior_scatter)
    rng = np.random.default_rng(0)
    rows, below_crb, red_flags = [], [], []
    for days in OBS_LENGTHS_DAYS:
        m = obs == days
        if not m.any():
            continue
        a = m & ~abstain
        row = {"obs_days": int(days), "chunks": int(m.sum()), "stars": int(len(np.unique(kic[m]))),
               "answer_rate": float(a.sum() / m.sum()), "crb": bound[days], "bayes_bound": bayes[days]}  # fmt: skip
        for col, target in enumerate(calibrate.TARGETS):
            row[target] = {
                "network_1sigma": one_sigma(err[m, col]),
                "network_1sigma_band": star_bootstrap(err[m, col], kic[m], rng),
                "network_1sigma_answered": one_sigma(err[a, col]),
                "network_median": float(np.median(err[m, col])),
                "network_median_answered": float(np.median(err[a, col])) if a.any() else None,
                "baseline_1sigma": one_sigma(base_err[m, col]),
                "baseline_median": float(np.median(base_err[m, col])),
                "bad_rate_network": float(np.mean(err[m, col] > 0.10)),
                "bad_rate_network_answered": float(np.mean(err[a, col] > 0.10)) if a.any() else None,
                "bad_rate_baseline": float(np.mean(base_err[m, col] > 0.10)),
                "coverage68": float(np.mean(np.abs(z[m, col]) <= q[0.68][m, col])),
                "coverage95": float(np.mean(np.abs(z[m, col]) <= q[0.95][m, col])),
                "coverage68_answered": float(np.mean(np.abs(z[a, col]) <= q[0.68][a, col])) if a.any() else None,
            }
            # Below the CRB = more precise than any unbiased estimator using the data alone: the
            # prior is helping. Below the Bayesian bound too = not even the prior explains it.
            for key in ("network_1sigma", "network_1sigma_answered"):
                value = row[target][key]
                if value < bound[days][target]:
                    below_crb.append(f"{target} {days} d: {key} {value:.4f} < CRB {bound[days][target]:.4f}")
                if value < bayes[days][target]:
                    red_flags.append(f"{target} {days} d: {key} {value:.4f} < Bayesian bound {bayes[days][target]:.4f}")
        row["dnu"]["relation_only_1sigma"] = one_sigma(relation_err[m])
        row["mass_median_err_answered"] = float(np.median(mass_err[a])) if a.any() else None
        rows.append(row)

    report = {
        "dataset": args.name, "split": args.split, "checkpoints": args.checkpoints,
        "n_stars": int(len(stars)), "n_chunks": int(len(part)),
        "calibration_fitted_on": cal["fitted_on"], "abstain_dnu_rel_sigma": cal["abstain_dnu_rel_sigma"],
        "error_measure": "68.27th percentile of |relative error| (1-sigma equivalent); medians also given",
        "crb_note": "median over stars of the marginal CRB of a typical simulated star at the star's catalog numax and dnu",
        "bayes_note": f"van Trees bound: data Fisher matrix + simulator prior information (dnu scatter {prior_scatter})",
        "below_crb_explained_by_prior_if_not_red": below_crb,
        "red_flags_below_bayes_bound": red_flags,
        "by_obs_length": rows,
    }  # fmt: skip
    tag = f"phase5_{args.split}_{args.name}_{args.checkpoints}"
    (ROOT / "outputs" / f"{tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_figure(report, ROOT / "outputs" / f"{tag}.png")
    if args.split == "test":
        log = json.loads(TEST_LOG.read_text(encoding="utf-8")) if TEST_LOG.exists() else {"runs": []}
        log["runs"].append({"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                            "dataset": args.name, "checkpoints": args.checkpoints,
                            "second_run": bool(args.second_test_run), "report": f"outputs/{tag}.json"})  # fmt: skip
        TEST_LOG.write_text(json.dumps(log, indent=2), encoding="utf-8")

    for r in rows:
        d = r["dnu"]
        print(f"{r['obs_days']:>4} d  dnu 1sigma: base {d['baseline_1sigma']:.4f} net {d['network_1sigma']:.4f} "
              f"(answered {d['network_1sigma_answered']:.4f}) relation {d['relation_only_1sigma']:.4f} "
              f"CRB {r['crb']['dnu']:.4f} | cov68 {d['coverage68']:.2f} cov95 {d['coverage95']:.2f} "
              f"| answer {r['answer_rate']:.2f}")  # fmt: skip
    print(f"Below the plain CRB (prior helping): {len(below_crb)} cases")
    print("RED FLAGS (below the Bayesian bound):" if red_flags else "Never below the Bayesian bound.", *red_flags, sep="\n  ")
    print(f"Saved outputs/{tag}.json/.png")


def make_figure(report: dict, path: Path) -> None:
    rows = report["by_obs_length"]
    days = [r["obs_days"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    for ax, target, label in ((axes[0], "dnu", "Δν"), (axes[1], "numax", "ν_max")):
        get = lambda key: np.array([100 * r[target][key] for r in rows])  # noqa: E731
        band = np.array([[100 * v for v in r[target]["network_1sigma_band"]] for r in rows])
        ax.plot(days, get("baseline_1sigma"), "^--", color="#8a94a6", lw=2, label="classical baseline (lightkurve acf2d)")
        ax.fill_between(days, band[:, 0], band[:, 1], color="#257de0", alpha=0.18, lw=0)
        ax.plot(days, get("network_1sigma"), "o-", color="#257de0", lw=2, label="network, all chunks (band: star bootstrap)")
        ax.plot(days, get("network_1sigma_answered"), "o:", color="#0b3d91", lw=2, label="network, answered chunks only")
        ax.plot(days, [100 * r["crb"][target] for r in rows], "k--", lw=1.5, label="Cramér–Rao bound, data only (median star)")
        ax.plot(days, [100 * r["bayes_bound"][target] for r in rows], "k:", lw=1.5, label="Bayesian bound, data + training prior")
        if target == "dnu":
            ax.plot(days, [100 * r["dnu"]["relation_only_1sigma"] for r in rows], color="#c77d2e", lw=1.2,
                    linestyle=(0, (1, 2)), label="relation only: 0.26·ν_max^0.77 (true ν_max)")  # fmt: skip
        ax.set_yscale("log")
        ax.set_ylabel(f"1σ-equivalent relative error in {label} [%]")
        ax.set_title(f"{label}: error vs observation length")
    ax = axes[2]
    for target, colour, label in (("dnu", "#257de0", "Δν"), ("numax", "#c77d2e", "ν_max")):
        ax.plot(days, [100 * r[target]["coverage68"] for r in rows], "o-", color=colour, lw=2, label=f"{label} 68%")
        ax.plot(days, [100 * r[target]["coverage95"] for r in rows], "s--", color=colour, lw=2, label=f"{label} 95%")
    ax.plot(days, [100 * r["answer_rate"] for r in rows], "d-", color="#555555", lw=1.2, label="network answers")
    for level in (68, 95):
        ax.axhline(level, color="#222222", lw=0.8, linestyle=":")
    ax.set_ylim(0, 102)
    ax.set_ylabel("% of chunks")
    ax.set_title("Calibrated coverage (conformal, fitted on validation)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(days)
        ax.set_xticklabels([str(d) for d in days])
        ax.minorticks_off()
        ax.set_xlabel("observation length [days]")
        ax.grid(True, color="#e6e6e6", lw=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    flag = "  RED FLAG: below the Bayesian bound somewhere" if report["red_flags_below_bayes_bound"] else ""
    fig.suptitle(f"StarPulse, {report['split'].upper()} stars ({report['n_stars']} stars, {report['n_chunks']} chunks), "
                 f"{report['checkpoints']}{flag}", fontsize=11)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
