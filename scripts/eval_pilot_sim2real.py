"""First look at the sim-to-real gap (CLAUDE.md section 4.1).

Runs the synthetic-only ensemble on the real Kepler pilot chunks and compares it
with the classical baseline on the SAME chunks. The pilot is tiny (about 11
stars), so this is a smoke test of the whole chain, not a result to quote.

Run from the project root, after build_pilot_dataset.py and train_synthetic.py:
    python scripts/eval_pilot_sim2real.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from starpulse.predict import load_predictor

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CHUNKS_CSV = PROCESSED / "pilot_baseline_chunks.csv"
OUT_JSON = ROOT / "outputs" / "pilot_sim2real.json"
BAD_THRESHOLD = 0.10  # "more than 10% off": descriptive only, nothing is tuned with it


def predict_chunk(predictor, row: pd.Series, cache: dict) -> dict:
    """Load one cached chunk spectrum and run the ensemble on it."""
    if row["npz_file"] not in cache:
        cache[row["npz_file"]] = np.load(PROCESSED / row["npz_file"])
    star = cache[row["npz_file"]]
    freq = star[f"freq_{int(row['obs_days']):03d}d"]
    power = star[row["npz_key"]]
    return predictor.predict(freq, power, float(row["obs_days"]))


def add_network_columns(chunks: pd.DataFrame, predictor) -> pd.DataFrame:
    """Add the network's estimate, error and interval hits to every chunk row."""
    cache: dict = {}
    rows = []
    for _, row in chunks.iterrows():
        p = predict_chunk(predictor, row, cache)
        rows.append(
            {
                "nn_numax": p["numax"],
                "nn_dnu": p["dnu"],
                "nn_abstain": p["abstain"],
                "nn_numax_err": abs(p["numax"] / row["numax"] - 1.0),
                "nn_dnu_err": abs(p["dnu"] / row["dnu"] - 1.0),
                "nn_numax_in68": p["numax_interval68"][0] <= row["numax"] <= p["numax_interval68"][1],
                "nn_dnu_in68": p["dnu_interval68"][0] <= row["dnu"] <= p["dnu_interval68"][1],
            }
        )
    return pd.concat([chunks.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def summarise(table: pd.DataFrame) -> list[dict]:
    """One summary row per observation length."""
    summary = []
    for obs_days, group in table.groupby("obs_days"):
        answered = group[~group["nn_abstain"]]
        summary.append(
            {
                "obs_days": int(obs_days),
                "stars": int(group["kic"].nunique()),
                "chunks": int(len(group)),
                "baseline_numax_median_err": float(group["numax_rel_err"].median()),
                "baseline_dnu_median_err": float(group["dnu_rel_err"].median()),
                "baseline_dnu_bad_rate": float((group["dnu_rel_err"] > BAD_THRESHOLD).mean()),
                "nn_numax_median_err": float(group["nn_numax_err"].median()),
                "nn_dnu_median_err": float(group["nn_dnu_err"].median()),
                "nn_dnu_bad_rate": float((group["nn_dnu_err"] > BAD_THRESHOLD).mean()),
                "nn_coverage68_numax": float(group["nn_numax_in68"].mean()),
                "nn_coverage68_dnu": float(group["nn_dnu_in68"].mean()),
                "nn_abstain_rate": float(group["nn_abstain"].mean()),
                "nn_dnu_median_err_when_answering": (
                    float(answered["nn_dnu_err"].median()) if len(answered) else None
                ),
            }
        )
    return summary


def main() -> None:
    chunks = pd.read_csv(CHUNKS_CSV)
    # Test stars stay unseen until the final evaluation (Phase 5).
    chunks = chunks[chunks["split"] != "test"]
    chunks["numax_rel_err"] = chunks["numax_rel_err"].abs()
    chunks["dnu_rel_err"] = chunks["dnu_rel_err"].abs()
    predictor = load_predictor(str(ROOT / "checkpoints"))
    table = add_network_columns(chunks, predictor)
    summary = summarise(table)
    OUT_JSON.write_text(
        json.dumps(
            {
                "note": "Synthetic-only network on real Kepler pilot chunks. Tiny sample, train+val stars only (test stars excluded). Smoke test, not a result.",
                "by_obs_length": summary,
            },
            indent=2,
        )
    )
    print(pd.DataFrame(summary).round(3).T.to_string())
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
