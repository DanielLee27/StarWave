"""Tests for the fine-tuning helpers (fast, no data or checkpoints needed)."""

import numpy as np

from starpulse.finetune import sample_real_rows


def test_sampling_gives_every_observation_length_equal_weight():
    """27-day chunks are 12x more numerous, but must not be drawn 12x more often."""
    by_length = {27: np.arange(0, 1200), 365: np.arange(1200, 1300)}
    rows = sample_real_rows(by_length, 20000, np.random.default_rng(0))
    share_365 = np.mean(rows >= 1200)
    assert abs(share_365 - 0.5) < 0.02


def test_sampling_only_returns_existing_rows():
    by_length = {27: np.array([3, 5]), 80: np.array([9])}
    rows = sample_real_rows(by_length, 500, np.random.default_rng(1))
    assert set(rows.tolist()) <= {3, 5, 9}
