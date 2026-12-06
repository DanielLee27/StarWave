"""Phase 6: blind predictions on TESS red giants (one 27-day sector each).

Labels: Hon et al. 2022 (HD-TESS), measured from >= 6 months of TESS data.
Stars: one random star per log(nu_max) bin in 10-250 uHz (seed 0), the next
candidate in the bin if TESS has no 2-minute light curve. Nothing in the
network, the calibration or the threshold is changed with these stars: they
are only predicted and scored.

Run from the project root:
    python scripts/tess_blind.py --checkpoints checkpoints_finetuned --n-stars 20
Writes outputs/tess_blind_<checkpoints>.json and .png.
"""

from __future__ import annotations

import argparse
import json
import socket
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from starpulse.baseline import classical_estimate
from starpulse.constants import NUMAX_MAX, NUMAX_MIN
from starpulse.data_tess import load_hon2022_catalog, tess_spectrum
from starpulse.predict import load_predictor
from starpulse.scaling import mass, radius

ROOT = Path(__file__).resolve().parents[1]
MAX_TRIES_PER_BIN = 4


def candidates_by_bin(catalog: pd.DataFrame, n_bins: int, seed: int) -> list[list[int]]:
    """Row labels of usable stars in each log(nu_max) bin, in random order."""
    usable = catalog[(catalog["numax"] >= NUMAX_MIN) & (catalog["numax"] < NUMAX_MAX)
                     & catalog["dnu"].notna() & catalog["teff"].notna()]  # fmt: skip
    edges = np.logspace(np.log10(NUMAX_MIN), np.log10(NUMAX_MAX), n_bins + 1)
    which = np.digitize(usable["numax"], edges) - 1
    rng = np.random.default_rng(seed)
    return [list(rng.permutation(usable.index[which == b].to_numpy())) for b in range(n_bins)]


def score_star(row: pd.Series, predictor) -> dict:
    freq, psd, info = tess_spectrum(int(row["tic"]))
    p = predictor.predict(freq, psd, 27.0)
    base = classical_estimate(freq, psd)
    truth_mass = mass(row["numax"], row["dnu"], row["teff"])
    return {
        "tic": int(row["tic"]), "hd": int(row["hd"]), "tmag": float(row["tmag"]), **info,
        "numax_cat": float(row["numax"]), "dnu_cat": float(row["dnu"]), "teff": float(row["teff"]),
        "numax_net": p["numax"], "dnu_net": p["dnu"], "dnu_rel_sigma": p["dnu_rel_sigma"],
        "numax_rel_sigma": p["numax_rel_sigma"],
        "dnu_in68": bool(p["dnu_interval68"][0] <= row["dnu"] <= p["dnu_interval68"][1]),
        "dnu_in95": bool(p["dnu_interval95"][0] <= row["dnu"] <= p["dnu_interval95"][1]),
        "abstain": p["abstain"], "abstain_reasons": p["abstain_reasons"], "calibrated": p["calibrated"],
        "numax_base": base["numax"], "dnu_base": base["dnu"],
        "mass_cat_scaling": float(truth_mass),
        "mass_net": float(mass(p["numax"], p["dnu"], row["teff"])),
        "radius_cat_scaling": float(radius(row["numax"], row["dnu"], row["teff"])),
        "radius_net": float(radius(p["numax"], p["dnu"], row["teff"])),
    }  # fmt: skip


def make_plot(results: pd.DataFrame, title: str, path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    answered = ~results["abstain"]
    for ax, key, label in ((left, "dnu", "Δν"), (right, "numax", "ν_max")):
        cat = results[f"{key}_cat"]
        ax.scatter(cat, results[f"{key}_base"], marker="^", color="#8a94a6", s=30, label="classical baseline")
        ax.scatter(cat[~answered], results[f"{key}_net"][~answered], facecolors="none",
                   edgecolors="#257de0", s=45, label="network, declined")  # fmt: skip
        sigma = results[f"{key}_rel_sigma"][answered] * results[f"{key}_net"][answered]
        ax.errorbar(cat[answered], results[f"{key}_net"][answered], yerr=sigma, fmt="o",
                    color="#257de0", ms=6, label="network, answered (calibrated 68%)")  # fmt: skip
        lo, hi = cat.min() * 0.8, cat.max() * 1.25
        ax.plot([lo, hi], [lo, hi], color="#222222", linewidth=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"Hon et al. 2022 {label} [μHz] (≥ 6 months of TESS)")
        ax.set_ylabel(f"estimate from one 27-day sector [μHz]")
        ax.grid(True, color="#e6e6e6", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind TESS predictions.")
    parser.add_argument("--checkpoints", default="checkpoints_finetuned")
    parser.add_argument("--n-stars", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    socket.setdefaulttimeout(90)  # a hung MAST request fails after 90 s and the next candidate is tried

    catalog = load_hon2022_catalog()
    predictor = load_predictor(ROOT / args.checkpoints)
    results, failures = [], []
    for b, candidates in enumerate(candidates_by_bin(catalog, args.n_stars, args.seed)):
        for label in candidates[:MAX_TRIES_PER_BIN]:
            row = catalog.loc[label]
            try:
                results.append(score_star(row, predictor))
                r = results[-1]
                print(f"bin {b:2d} TIC {r['tic']}: dnu cat {r['dnu_cat']:.3f} net {r['dnu_net']:.3f} "
                      f"± {100 * r['dnu_rel_sigma']:.1f}%  base {r['dnu_base']}  abstain {r['abstain']}")  # fmt: skip
                break
            except Exception as error:  # no light curve, MAST hiccup: record and try the next star
                failures.append({"tic": int(row["tic"]), "reason": f"{type(error).__name__}: {error}"})
    if not results:
        raise SystemExit(f"No TESS star could be fetched ({len(failures)} attempts); is MAST reachable? "
                         f"First failure: {failures[0] if failures else None}")  # fmt: skip
    table = pd.DataFrame(results)
    rel = lambda a, b: (table[a] / table[b] - 1).abs()  # noqa: E731
    answered = ~table["abstain"]
    summary = {
        "n_stars": int(len(table)),
        "n_answered": int(answered.sum()),
        "network_dnu_median_err_answered": float(rel("dnu_net", "dnu_cat")[answered].median()) if answered.any() else None,
        "network_dnu_median_err_all": float(rel("dnu_net", "dnu_cat").median()),
        "network_numax_median_err_all": float(rel("numax_net", "numax_cat").median()),
        "baseline_dnu_median_err_all": float(rel("dnu_base", "dnu_cat").median()),
        "baseline_numax_median_err_all": float(rel("numax_base", "numax_cat").median()),
        "network_dnu_bad_rate_answered": float((rel("dnu_net", "dnu_cat")[answered] > 0.10).mean()) if answered.any() else None,
        "baseline_dnu_bad_rate_all": float((rel("dnu_base", "dnu_cat").fillna(1.0) > 0.10).mean()),
        "dnu_coverage68_answered": float(table["dnu_in68"][answered].mean()) if answered.any() else None,
        "dnu_coverage95_answered": float(table["dnu_in95"][answered].mean()) if answered.any() else None,
        "mass_median_err_answered": float(rel("mass_net", "mass_cat_scaling")[answered].median()) if answered.any() else None,
    }  # fmt: skip
    report = {"checkpoints": args.checkpoints, "labels": "Hon et al. 2022, AJ 164, 135 (J/AJ/164/135)",
              "summary": summary, "failures": failures, "stars": results}  # fmt: skip
    out = ROOT / "outputs" / f"tess_blind_{args.checkpoints}"
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_plot(table, f"Blind TESS test, {args.checkpoints}: {len(table)} red giants, one sector each, "
              f"{int(answered.sum())} answered", out.with_suffix(".png"))  # fmt: skip
    print(json.dumps(summary, indent=1))
    print(f"{len(failures)} candidates skipped; saved {out}.json/.png")


if __name__ == "__main__":
    main()
