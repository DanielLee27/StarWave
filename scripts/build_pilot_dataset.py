"""Phase 2 pilot: real Kepler chunks + classical baseline.

For a small set of stars spread over nu_max this script
  1. picks the stars from the catalog and splits them train/val/test BY STAR,
  2. downloads 4 quarters each, detrends, cuts 27/54/80/180/365-day chunks,
  3. computes and caches the power spectrum of every chunk,
  4. runs the classical baseline on every chunk,
  5. reports baseline error and failure rate against chunk length.

Run:  python scripts/build_pilot_dataset.py                 (12 stars)
      python scripts/build_pilot_dataset.py --n-stars 300 --name baseline_300

Everything downloaded is cached, so a second run is fast and adding stars
only downloads the new ones.

Files written:
  data/processed/kic<id>.npz        power spectra of one star's chunks
  data/processed/<name>_index.csv   one row per chunk (labels, split, where it is)
  data/processed/<name>_chunks.csv  the same rows plus the baseline's answer
  outputs/<name>.json, outputs/<name>.png   the summary table and plot
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from starpulse.baseline import classical_estimate
from starpulse.constants import OBS_LENGTHS_DAYS
from starpulse.data_kepler import (
    MIN_DUTY_CYCLE,
    PROCESSED_DIR,
    PROJECT_ROOT,
    cut_chunks,
    detrend,
    download_light_curve,
    load_yu2018_catalog,
    power_spectrum,
    select_stars,
)
from starpulse.splits import split_lookup, stable_split

OUTPUT_DIR = PROJECT_ROOT / "outputs"

# An estimate further than this from the catalog value is called an "outlier".
# This number only describes the baseline; nothing is tuned with it.
OUTLIER_THRESHOLD = 0.10


def spectrum_key(obs_days: int, chunk_index: int) -> str:
    """Name of one chunk's spectrum inside a star's .npz file, e.g. 'psd_027d_03'."""
    return f"psd_{obs_days:03d}d_{chunk_index:02d}"


def process_star(kic: int, n_quarters: int) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Download one star and turn it into chunk spectra.

    Returns (arrays, rows):
      arrays  what goes into the star's .npz file: one frequency grid per
              chunk length ("freq_027d", ...) and one spectrum per chunk
      rows    one small dict per chunk, for the index table
    """
    star = download_light_curve(kic, n_quarters=n_quarters)
    time_days, flux_ppm = detrend(star["time"], star["flux"], star["quarter"])

    arrays: dict[str, np.ndarray] = {}
    rows: list[dict] = []
    for obs_days in OBS_LENGTHS_DAYS:
        chunks = cut_chunks(time_days, flux_ppm, obs_days)
        for chunk_index, (chunk_time, chunk_flux) in enumerate(chunks):
            freq, psd = power_spectrum(chunk_time, chunk_flux, obs_days=obs_days)
            arrays[f"freq_{obs_days:03d}d"] = freq
            arrays[spectrum_key(obs_days, chunk_index)] = psd
            rows.append({
                "kic": kic,
                "obs_days": obs_days,
                "chunk_index": chunk_index,
                "t_start": float(chunk_time[0]),
                "n_points": int(len(chunk_time)),
                "npz_file": f"kic{kic:09d}.npz",
                "npz_key": spectrum_key(obs_days, chunk_index),
            })  # fmt: skip
    return arrays, rows


def build_dataset(stars: pd.DataFrame, n_quarters: int) -> tuple[pd.DataFrame, list[dict]]:
    """Process every star. Returns (index table, list of stars that failed).

    A star that cannot be downloaded is not silently dropped: it is recorded
    in the second return value with the reason.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    failed_stars: list[dict] = []

    for position, kic in enumerate(stars["kic"], start=1):
        kic = int(kic)
        started = time.time()
        try:
            arrays, rows = process_star(kic, n_quarters)
        except Exception as error:
            reason = f"{type(error).__name__}: {error}"
            failed_stars.append({"kic": kic, "reason": reason})
            print(f"[{position}/{len(stars)}] KIC {kic}: FAILED ({reason})")
            continue
        np.savez_compressed(PROCESSED_DIR / f"kic{kic:09d}.npz", **arrays)
        all_rows.extend(rows)
        print(f"[{position}/{len(stars)}] KIC {kic}: {len(rows)} chunks "
              f"in {time.time() - started:.1f} s")  # fmt: skip

    return pd.DataFrame(all_rows), failed_stars


def add_labels_and_split(index: pd.DataFrame, stars: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Attach the catalog labels and the train/val/test split to every chunk."""
    # stable_split: a star keeps its split when the sample grows (12 -> 300 -> 1500).
    splits = stable_split(stars["kic"].tolist(), seed=seed)
    star_to_split = split_lookup(splits)

    label_columns = ["kic", "numax", "numax_err", "dnu", "dnu_err", "teff", "teff_err"]
    labelled = index.merge(stars[label_columns], on="kic", how="left")
    labelled["split"] = [star_to_split[int(kic)] for kic in labelled["kic"]]

    ordered = ["kic", "split", "obs_days", "chunk_index", "numax", "numax_err", "dnu",
               "dnu_err", "teff", "teff_err", "t_start", "n_points", "npz_file", "npz_key"]  # fmt: skip
    return labelled[ordered]


def run_baseline(index: pd.DataFrame) -> pd.DataFrame:
    """Run the classical estimate on every chunk listed in the index table."""
    results: list[dict] = []
    for row in index.itertuples():
        with np.load(PROCESSED_DIR / row.npz_file) as saved:
            freq = saved[f"freq_{row.obs_days:03d}d"]
            psd = saved[row.npz_key]
        estimate = classical_estimate(freq, psd)
        results.append({
            "base_detected": estimate["detected"],
            "base_numax": estimate["numax"],
            "base_dnu": estimate["dnu"],
            "base_reason": estimate["reason"],
        })  # fmt: skip

    chunks = pd.concat([index.reset_index(drop=True), pd.DataFrame(results)], axis=1)
    # Relative errors. They are empty (NaN) where the baseline gave no number;
    # those chunks are counted as failures below, never dropped silently.
    chunks["numax_rel_err"] = (chunks["base_numax"].astype(float) - chunks["numax"]) / chunks["numax"]
    chunks["dnu_rel_err"] = (chunks["base_dnu"].astype(float) - chunks["dnu"]) / chunks["dnu"]
    return chunks


def summarise_one_length(group: pd.DataFrame) -> dict:
    """Baseline statistics for all chunks of one length."""
    n_chunks = len(group)
    has_numax = group["numax_rel_err"].notna()
    has_dnu = group["dnu_rel_err"].notna()
    numax_abs_err = group.loc[has_numax, "numax_rel_err"].abs()
    dnu_abs_err = group.loc[has_dnu, "dnu_rel_err"].abs()

    # "bad" = no answer at all, OR an answer more than 10% from the catalog.
    numax_bad = (~has_numax) | (group["numax_rel_err"].abs() > OUTLIER_THRESHOLD)
    dnu_bad = (~has_dnu) | (group["dnu_rel_err"].abs() > OUTLIER_THRESHOLD)

    return {
        "n_stars": int(group["kic"].nunique()),
        "n_chunks": int(n_chunks),
        "n_no_numax": int((~has_numax).sum()),
        "n_no_dnu": int((~has_dnu).sum()),
        "failure_rate": float((~group["base_detected"]).mean()),
        "numax_median_abs_rel_err": float(numax_abs_err.median()) if len(numax_abs_err) else None,
        "dnu_median_abs_rel_err": float(dnu_abs_err.median()) if len(dnu_abs_err) else None,
        "numax_bad_rate": float(numax_bad.mean()),
        "dnu_bad_rate": float(dnu_bad.mean()),
    }


def summarise(chunks: pd.DataFrame) -> pd.DataFrame:
    """One row of statistics per chunk length."""
    rows = []
    for obs_days in OBS_LENGTHS_DAYS:
        group = chunks[chunks["obs_days"] == obs_days]
        if len(group) == 0:
            continue
        row = {"obs_days": obs_days}
        row.update(summarise_one_length(group))
        rows.append(row)
    return pd.DataFrame(rows)


def make_plot(summary: pd.DataFrame, n_stars: int, path: Path) -> None:
    """Left: median relative error. Right: how often the baseline is unusable."""
    colour_numax, colour_dnu = "#257de0", "#f47230"
    x = summary["obs_days"].to_numpy()

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))

    left.plot(x, 100 * summary["numax_median_abs_rel_err"].astype(float), "o-",
              color=colour_numax, linewidth=2, markersize=8, label="nu_max")  # fmt: skip
    left.plot(x, 100 * summary["dnu_median_abs_rel_err"].astype(float), "s-",
              color=colour_dnu, linewidth=2, markersize=8, label="Delta_nu")  # fmt: skip
    left.set_yscale("log")
    left.set_ylabel("median |relative error| vs catalog [%]")
    left.set_title("Baseline error (chunks where it gave a number)")

    right.plot(x, 100 * summary["numax_bad_rate"], "o-", color=colour_numax, linewidth=2,
               markersize=8, label="nu_max: no answer or >10% off")  # fmt: skip
    right.plot(x, 100 * summary["dnu_bad_rate"], "s-", color=colour_dnu, linewidth=2,
               markersize=8, label="Delta_nu: no answer or >10% off")  # fmt: skip
    right.plot(x, 100 * summary["failure_rate"], "^--", color="#666666", linewidth=1.5,
               markersize=7, label="no answer at all (failure rate)")  # fmt: skip
    right.set_ylim(-3, 103)
    right.set_ylabel("share of chunks [%]")
    right.set_title("How often the baseline is unusable")

    for axis in (left, right):
        axis.set_xscale("log")
        axis.set_xticks(x)
        axis.set_xticklabels([str(int(value)) for value in x])
        axis.minorticks_off()
        axis.set_xlabel("observation length [days]")
        axis.grid(True, color="#e6e6e6", linewidth=0.8)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(frameon=False, fontsize=9)

    figure.suptitle(f"Classical baseline (lightkurve acf2d) on {n_stars} Kepler red giants, "
                    f"{int(summary['n_chunks'].sum())} chunks", fontsize=11)  # fmt: skip
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build chunk spectra and run the baseline.")
    parser.add_argument("--n-stars", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0, help="star selection and split")
    parser.add_argument("--n-quarters", type=int, default=4)
    parser.add_argument("--name", default="pilot_baseline", help="prefix of the output files")
    args = parser.parse_args()

    started = time.time()
    catalog = load_yu2018_catalog()
    stars = select_stars(catalog, args.n_stars, seed=args.seed)
    print(f"Selected {len(stars)} stars, numax {stars['numax'].min():.1f} "
          f"to {stars['numax'].max():.1f} uHz")  # fmt: skip

    index, failed_stars = build_dataset(stars, args.n_quarters)
    download_seconds = time.time() - started
    if len(index) == 0:
        raise SystemExit("No star could be processed; nothing to report.")

    index = add_labels_and_split(index, stars, args.seed)
    index.to_csv(PROCESSED_DIR / f"{args.name}_index.csv", index=False)

    baseline_started = time.time()
    chunks = run_baseline(index)
    chunks.to_csv(PROCESSED_DIR / f"{args.name}_chunks.csv", index=False)
    baseline_seconds = time.time() - baseline_started

    summary = summarise(chunks)
    n_stars_done = int(chunks["kic"].nunique())
    make_plot(summary, n_stars_done, OUTPUT_DIR / f"{args.name}.png")

    stars_per_split = chunks.groupby("split")["kic"].nunique().to_dict()
    failure_reasons = chunks.loc[~chunks["base_detected"], "base_reason"].value_counts().to_dict()
    report = {
        "n_stars_requested": args.n_stars,
        "n_stars_processed": n_stars_done,
        "stars_failed_to_download": failed_stars,
        "n_chunks": int(len(chunks)),
        "stars_per_split": {name: int(count) for name, count in stars_per_split.items()},
        "min_duty_cycle": MIN_DUTY_CYCLE,
        "outlier_threshold": OUTLIER_THRESHOLD,
        "baseline": "lightkurve seismology acf2d, default settings",
        "note": "Baseline has no tunable parameter, so it is reported on all splits together.",
        "download_and_psd_seconds": round(download_seconds, 1),
        "baseline_seconds": round(baseline_seconds, 1),
        "failure_reasons": failure_reasons,
        "by_obs_days": json.loads(summary.to_json(orient="records")),
        "stars": json.loads(stars[["kic", "numax", "dnu"]].to_json(orient="records")),
    }
    json_path = OUTPUT_DIR / f"{args.name}.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nDownload + spectra: {download_seconds:.0f} s, baseline: {baseline_seconds:.0f} s")
    print(f"Stars per split: {stars_per_split}")
    print("\nBaseline versus chunk length (errors are fractions, not percent):")
    print(summary.round(4).to_string(index=False))
    if failure_reasons:
        print("\nWhy the baseline failed:")
        for reason, count in failure_reasons.items():
            print(f"  {count:4d} x {reason}")
    if failed_stars:
        print(f"\nStars that could not be downloaded: {failed_stars}")
    print(f"\nSaved {json_path}\nSaved {OUTPUT_DIR / (args.name + '.png')}")


if __name__ == "__main__":
    main()
