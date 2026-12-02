"""Train / validation / test split BY STAR (CLAUDE.md section 8, "Leakage").

Every star is cut into many chunks. Chunks of the same star share the same
nu_max and Delta_nu, the same noise level and the same granulation. If some
chunks of a star were in the training set and others in the test set, the
network could "recognise the star" instead of measuring the oscillations, and
the test error would look better than it really is.

So we never split chunks. We split the list of star IDs, and every chunk
inherits the split of its star.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

SPLIT_NAMES = ("train", "val", "test")


def split_by_star(
    kic_ids: Iterable[int],
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 0,
) -> dict[str, list[int]]:
    """Split star IDs into train / val / test. Same input + same seed = same split.

    Steps:
      1. Remove duplicate IDs and sort them, so the result does not depend on
         the order in which the IDs were passed in.
      2. Shuffle the sorted IDs with a random generator started from `seed`.
      3. Give the first 70% to train, the next 15% to val, the rest to test.

    Returns a dict {"train": [...], "val": [...], "test": [...]} of sorted IDs.
    """
    if len(fractions) != 3:
        raise ValueError("fractions must have three entries: train, val, test")
    if min(fractions) < 0:
        raise ValueError("fractions must not be negative")
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must add up to 1")

    unique_ids = sorted(set(int(kic) for kic in kic_ids))
    n_stars = len(unique_ids)

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(np.array(unique_ids, dtype=np.int64))

    n_train = int(round(fractions[0] * n_stars))
    n_val = int(round(fractions[1] * n_stars))
    # Guard against rounding pushing us past the end of the list.
    n_train = min(n_train, n_stars)
    n_val = min(n_val, n_stars - n_train)

    train_ids = shuffled[:n_train]
    val_ids = shuffled[n_train : n_train + n_val]
    test_ids = shuffled[n_train + n_val :]

    return {
        "train": sorted(int(kic) for kic in train_ids),
        "val": sorted(int(kic) for kic in val_ids),
        "test": sorted(int(kic) for kic in test_ids),
    }


def stable_split_of_star(
    kic: int,
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 0,
) -> str:
    """Split of ONE star, decided by its ID alone.

    `split_by_star` shuffles the whole list, so a star's split changes when the
    list changes (12 stars today, 300 tomorrow). That is dangerous: a star we
    trained on could later become a "test" star.

    Here each star gets its own random number u in [0, 1), produced by a random
    generator seeded with (seed, kic). u depends on nothing else, so the star
    keeps its split forever, whichever other stars are in the sample.
        u < 0.70          -> train
        0.70 <= u < 0.85  -> val
        otherwise         -> test
    The fractions are then only approximately 70/15/15 (each star is a coin flip).
    """
    u = np.random.default_rng([seed, int(kic)]).random()
    if u < fractions[0]:
        return "train"
    if u < fractions[0] + fractions[1]:
        return "val"
    return "test"


def stable_split(
    kic_ids: Iterable[int],
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 0,
) -> dict[str, list[int]]:
    """Like `split_by_star`, but each star's split never depends on the others."""
    splits: dict[str, list[int]] = {name: [] for name in SPLIT_NAMES}
    for kic in sorted(set(int(kic) for kic in kic_ids)):
        splits[stable_split_of_star(kic, fractions, seed)].append(kic)
    return splits


def split_lookup(splits: dict[str, list[int]]) -> dict[int, str]:
    """Turn {"train": [ids], ...} into {id: "train", ...} for quick look-up.

    Raises an error if a star appears in two splits, because that would be
    exactly the leakage this module exists to prevent.
    """
    lookup: dict[int, str] = {}
    for split_name, ids in splits.items():
        for kic in ids:
            if kic in lookup:
                raise ValueError(f"KIC {kic} is in both '{lookup[kic]}' and '{split_name}'")
            lookup[kic] = split_name
    return lookup
