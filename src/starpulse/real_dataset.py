"""Real Kepler chunks as tensors the network can train on.

build_pilot_dataset.py stores one power spectrum per chunk on disk plus a table
(one row per chunk) with the catalog labels and the star's split. This module
turns that into four aligned arrays: features, observation length, nu_max, dnu.

Computing the features of several thousand chunks takes a minute, so the result
is cached next to the table.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data_kepler import PROCESSED_DIR
from .features import obs_length_feature, to_features


@dataclass
class RealChunks:
    """All chunks of one split, row i of every array is the same chunk."""

    features: torch.Tensor  # [N, G] standardised log power (float32)
    obs_feature: torch.Tensor  # [N] observation-length feature
    obs_days: np.ndarray  # [N] 27, 54, 80, 180 or 365
    numax: torch.Tensor  # [N] catalog nu_max in uHz
    dnu: torch.Tensor  # [N] catalog dnu in uHz
    table: pd.DataFrame  # the table rows, same order

    def __len__(self) -> int:
        return len(self.obs_days)


def load_table(name: str) -> pd.DataFrame:
    """The chunk table. Prefers '<name>_chunks.csv' (it also has the baseline)."""
    with_baseline = PROCESSED_DIR / f"{name}_chunks.csv"
    if with_baseline.exists():
        return pd.read_csv(with_baseline)
    return pd.read_csv(PROCESSED_DIR / f"{name}_index.csv")


def compute_features(table: pd.DataFrame, grid: torch.Tensor) -> np.ndarray:
    """Feature vector of every chunk in the table, shape [N, G]."""
    features = np.zeros((len(table), len(grid)), dtype=np.float32)
    open_files: dict[str, dict] = {}
    for position, row in enumerate(table.itertuples()):
        if row.npz_file not in open_files:
            with np.load(PROCESSED_DIR / row.npz_file) as saved:
                open_files = {row.npz_file: {key: saved[key] for key in saved.files}}
        star = open_files[row.npz_file]
        freq = star[f"freq_{int(row.obs_days):03d}d"]
        power = star[row.npz_key]
        good = np.isfinite(power) & (power > 0)
        features[position] = to_features(freq[good], power[good], grid.numpy())
    return features


def load_all_features(name: str, grid: torch.Tensor) -> tuple[pd.DataFrame, np.ndarray]:
    """(table, features [N, G]) for dataset `name`, using the cache if it fits."""
    table = load_table(name)
    cache_path = PROCESSED_DIR / f"{name}_features.npz"
    if cache_path.exists():
        with np.load(cache_path) as saved:
            same_rows = saved["features"].shape == (len(table), len(grid))
            same_grid = same_rows and np.allclose(saved["grid"], grid.numpy())
            if same_grid:
                return table, saved["features"]
    features = compute_features(table, grid)
    np.savez_compressed(cache_path, features=features, grid=grid.numpy())
    return table, features


def select_split(
    table: pd.DataFrame, features: np.ndarray, split: str, device: torch.device
) -> RealChunks:
    """The chunks whose STAR is in `split` ('train', 'val' or 'test')."""
    rows = (table["split"] == split).to_numpy()
    part = table[rows].reset_index(drop=True)
    obs_days = part["obs_days"].to_numpy()
    obs_feature = [obs_length_feature(float(days)) for days in obs_days]
    return RealChunks(
        features=torch.tensor(features[rows], dtype=torch.float32, device=device),
        obs_feature=torch.tensor(obs_feature, dtype=torch.float32, device=device),
        obs_days=obs_days,
        numax=torch.tensor(part["numax"].to_numpy(), dtype=torch.float32, device=device),
        dnu=torch.tensor(part["dnu"].to_numpy(), dtype=torch.float32, device=device),
        table=part,
    )


def cache_file(name: str) -> Path:
    """Where the feature cache of dataset `name` lives."""
    return PROCESSED_DIR / f"{name}_features.npz"
