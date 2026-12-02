"""Compare three estimators on real Kepler VALIDATION stars, per chunk length:

    1. the classical baseline (lightkurve autocorrelation),
    2. the network trained on synthetic stars only  -> shows the sim-to-real gap,
    3. the network after fine-tuning on real TRAIN stars.

All three see exactly the same chunks. TEST stars are not touched: they are
reserved for the single final evaluation (CLAUDE.md Phase 5).

Run from the project root:
    python scripts/eval_real.py --name real_300

Writes outputs/real_val_comparison.json and outputs/real_val_comparison.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from starpulse.constants import OBS_LENGTHS_DAYS
from starpulse.predict import ABSTAIN_DNU_REL_SIGMA, Z_95, load_predictor
from starpulse.real_dataset import load_all_features, select_split

ROOT = Path(__file__).resolve().parents[1]
BAD_THRESHOLD = 0.10  # "more than 10% off": descriptive only, nothing is tuned with it


def network_columns(checkpoint_dir: Path, name: str, split: str) -> pd.DataFrame:
    """Run one ensemble on every chunk of `split`; one row of results per chunk."""
    predictor = load_predictor(checkpoint_dir)
    table, features = load_all_features(name, predictor.grid)
    chunks = select_split(table, features, split, predictor.device)
    result = predictor.predict_batch(chunks.features, chunks.obs_feature)

    ln_true = np.log(np.stack([chunks.numax.cpu().numpy(), chunks.dnu.cpu().numpy()], axis=1))
    # z = (truth - prediction) / sigma. If the error bars are honest, z is N(0, 1).
    z = (ln_true - result["ln_mean"]) / result["sigma_total"]
    rel_err = np.abs(np.exp(result["ln_mean"] - ln_true) - 1.0)
    return pd.DataFrame(
        {
            "kic": chunks.table["kic"],
            "obs_days": chunks.obs_days,
            "numax_err": rel_err[:, 0],
            "dnu_err": rel_err[:, 1],
            "numax_in68": np.abs(z[:, 0]) <= 1.0,
            "dnu_in68": np.abs(z[:, 1]) <= 1.0,
            "numax_in95": np.abs(z[:, 0]) <= Z_95,
            "dnu_in95": np.abs(z[:, 1]) <= Z_95,
            "dnu_sigma": result["sigma_total"][:, 1],
            "dnu_sigma_epistemic": result["sigma_epistemic"][:, 1],
            "abstain": result["sigma_total"][:, 1] > ABSTAIN_DNU_REL_SIGMA,
        }
    )


def summarise_network(rows: pd.DataFrame) -> dict:
    """Error, coverage and abstention of one network at one chunk length."""
    answered = rows[~rows["abstain"]]
    return {
        "numax_median_err": float(rows["numax_err"].median()),
        "dnu_median_err": float(rows["dnu_err"].median()),
        "dnu_bad_rate": float((rows["dnu_err"] > BAD_THRESHOLD).mean()),
        "coverage68_numax": float(rows["numax_in68"].mean()),
        "coverage68_dnu": float(rows["dnu_in68"].mean()),
        "coverage95_numax": float(rows["numax_in95"].mean()),
        "coverage95_dnu": float(rows["dnu_in95"].mean()),
        "median_dnu_sigma": float(rows["dnu_sigma"].median()),
        "abstain_rate": float(rows["abstain"].mean()),
        "dnu_median_err_when_answering": (
            float(answered["dnu_err"].median()) if len(answered) else None
        ),
    }


def summarise_baseline(rows: pd.DataFrame) -> dict:
    """Error of the classical baseline at one chunk length (no answer counts as bad)."""
    numax_err = rows["numax_rel_err"].abs()
    dnu_err = rows["dnu_rel_err"].abs()
    return {
        "numax_median_err": float(numax_err.median()),
        "dnu_median_err": float(dnu_err.median()),
        "dnu_bad_rate": float((dnu_err.isna() | (dnu_err > BAD_THRESHOLD)).mean()),
    }


def make_plot(report: dict, path: Path) -> None:
    """Left: dnu error. Middle: nu_max error. Right: 68% coverage of the networks."""
    lengths = [entry["obs_days"] for entry in report["by_obs_length"]]
    styles = {
        "baseline": ("#777777", "^--", "classical baseline"),
        "synthetic_only": ("#f47230", "s-", "network, synthetic only"),
        "finetuned": ("#257de0", "o-", "network, fine-tuned"),
    }
    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(15, 4.5))
    for key, (colour, marker, label) in styles.items():
        if key not in report["by_obs_length"][0]:
            continue
        dnu = [100 * entry[key]["dnu_median_err"] for entry in report["by_obs_length"]]
        numax = [100 * entry[key]["numax_median_err"] for entry in report["by_obs_length"]]
        left.plot(lengths, dnu, marker, color=colour, linewidth=2, markersize=7, label=label)
        middle.plot(lengths, numax, marker, color=colour, linewidth=2, markersize=7, label=label)
        if key != "baseline":
            coverage = [100 * entry[key]["coverage68_dnu"] for entry in report["by_obs_length"]]
            right.plot(lengths, coverage, marker, color=colour, linewidth=2, markersize=7,
                       label=label + " (dnu)")  # fmt: skip
    right.axhline(68, color="#222222", linewidth=1, linestyle=":")
    right.text(lengths[0], 69.5, "ideal: 68%", fontsize=9)
    right.set_ylim(0, 100)

    left.set_ylabel("median |relative error| in Delta_nu [%]")
    middle.set_ylabel("median |relative error| in nu_max [%]")
    right.set_ylabel("truth inside the 68% interval [% of chunks]")
    for axis in (left, middle):
        axis.set_yscale("log")
    for axis in (left, middle, right):
        axis.set_xscale("log")
        axis.set_xticks(lengths)
        axis.set_xticklabels([str(days) for days in lengths])
        axis.minorticks_off()
        axis.set_xlabel("observation length [days]")
        axis.grid(True, color="#e6e6e6", linewidth=0.8)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(frameon=False, fontsize=9)
    figure.suptitle(
        f"Real Kepler VALIDATION stars ({report['n_stars']} stars, {report['n_chunks']} chunks);"
        " test stars untouched",
        fontsize=11,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline vs networks on real validation stars.")
    parser.add_argument("--name", default="real_300")
    parser.add_argument("--split", default="val", choices=["train", "val"],
                        help="'test' is deliberately not offered here")  # fmt: skip
    args = parser.parse_args()

    networks = {"synthetic_only": network_columns(ROOT / "checkpoints", args.name, args.split)}
    if any((ROOT / "checkpoints_finetuned").glob("member_*.pt")):
        networks["finetuned"] = network_columns(
            ROOT / "checkpoints_finetuned", args.name, args.split
        )

    table, _ = load_all_features(args.name, load_predictor(ROOT / "checkpoints").grid)
    baseline = table[table["split"] == args.split].reset_index(drop=True)
    has_baseline = "dnu_rel_err" in baseline.columns

    by_length = []
    for obs_days in OBS_LENGTHS_DAYS:
        rows = baseline["obs_days"] == obs_days
        if not rows.any():
            continue
        entry = {
            "obs_days": int(obs_days),
            "stars": int(baseline.loc[rows, "kic"].nunique()),
            "chunks": int(rows.sum()),
        }
        if has_baseline:
            entry["baseline"] = summarise_baseline(baseline[rows])
        for key, frame in networks.items():
            entry[key] = summarise_network(frame[frame["obs_days"] == obs_days])
        by_length.append(entry)

    report = {
        "dataset": args.name,
        "split": args.split,
        "n_stars": int(baseline["kic"].nunique()),
        "n_chunks": int(len(baseline)),
        "abstain_rule": f"PROVISIONAL: sigma(ln dnu) > {ABSTAIN_DNU_REL_SIGMA}",
        "by_obs_length": by_length,
    }
    (ROOT / "outputs" / "real_val_comparison.json").write_text(json.dumps(report, indent=2))
    make_plot(report, ROOT / "outputs" / "real_val_comparison.png")

    for key in ["baseline", *networks.keys()]:
        if key == "baseline" and not has_baseline:
            continue
        print(f"\n{key}")
        rows = [{"obs_days": e["obs_days"], "chunks": e["chunks"], **e[key]} for e in by_length]
        print(pd.DataFrame(rows).round(3).to_string(index=False))
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
