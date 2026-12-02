"""Tests for the split by star: no leakage, right sizes, reproducible."""

import pytest

from starpulse.splits import split_by_star, split_lookup


def _fake_kic_ids(n: int) -> list[int]:
    """Made-up star IDs (the real ones are just integers too)."""
    return [1_000_000 + 7 * i for i in range(n)]


def test_no_star_in_two_splits():
    splits = split_by_star(_fake_kic_ids(300), seed=1)
    train, val, test = set(splits["train"]), set(splits["val"]), set(splits["test"])
    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)


def test_every_star_is_used_exactly_once():
    ids = _fake_kic_ids(300)
    splits = split_by_star(ids, seed=1)
    all_assigned = splits["train"] + splits["val"] + splits["test"]
    assert sorted(all_assigned) == sorted(ids)


def test_fractions_roughly_right():
    splits = split_by_star(_fake_kic_ids(1000), fractions=(0.70, 0.15, 0.15), seed=3)
    assert len(splits["train"]) == 700
    assert len(splits["val"]) == 150
    assert len(splits["test"]) == 150


def test_same_seed_gives_same_split():
    ids = _fake_kic_ids(200)
    assert split_by_star(ids, seed=42) == split_by_star(ids, seed=42)


def test_different_seed_gives_different_split():
    ids = _fake_kic_ids(200)
    assert split_by_star(ids, seed=1) != split_by_star(ids, seed=2)


def test_input_order_and_duplicates_do_not_matter():
    ids = _fake_kic_ids(100)
    shuffled_with_repeats = list(reversed(ids)) + ids[:10]
    assert split_by_star(ids, seed=5) == split_by_star(shuffled_with_repeats, seed=5)


def test_small_sample_still_disjoint():
    splits = split_by_star(_fake_kic_ids(12), seed=0)
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == 12
    assert len(split_lookup(splits)) == 12


def test_bad_fractions_are_rejected():
    with pytest.raises(ValueError):
        split_by_star(_fake_kic_ids(10), fractions=(0.5, 0.2, 0.2))


def test_lookup_detects_leakage():
    leaky = {"train": [1, 2, 3], "val": [3], "test": [4]}
    with pytest.raises(ValueError):
        split_lookup(leaky)


def test_stable_split_does_not_depend_on_the_other_stars():
    """A star keeps its split when more stars are added to the sample."""
    from starpulse.splits import stable_split

    small = split_lookup(stable_split(range(1000, 1100), seed=0))
    large = split_lookup(stable_split(range(1000, 5000), seed=0))
    for kic, split_name in small.items():
        assert large[kic] == split_name


def test_stable_split_fractions_roughly_right():
    from starpulse.splits import stable_split

    splits = stable_split(range(20000), seed=0)
    assert abs(len(splits["train"]) / 20000 - 0.70) < 0.02
    assert abs(len(splits["val"]) / 20000 - 0.15) < 0.02
    assert abs(len(splits["test"]) / 20000 - 0.15) < 0.02
