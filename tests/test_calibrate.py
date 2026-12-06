import math

import numpy as np

from starpulse.calibrate import (
    choose_threshold,
    conformal_quantile,
    coverage,
    cross_fitted_multipliers,
    fit_calibration,
    multiplier,
    star_folds,
)


def test_gaussian_z_has_nominal_coverage():
    z = np.random.default_rng(0).standard_normal(200_000)
    assert abs(coverage(z, 0.68) - 0.68) < 0.005
    assert abs(coverage(z, 0.95) - 0.95) < 0.005


def test_conformal_covers_heavy_tails_where_gaussian_does_not():
    rng = np.random.default_rng(1)
    calib, new = rng.standard_t(3, 500), rng.standard_t(3, 200_000)
    q = conformal_quantile(np.abs(calib), 0.95)
    assert np.mean(np.abs(new) <= 1.96) < 0.93  # Gaussian multiplier under-covers
    assert np.mean(np.abs(new) <= q) >= 0.94  # conformal keeps its promise (up to sampling noise)


def test_conformal_needs_enough_points():
    assert conformal_quantile(np.arange(10.0), 0.95) == math.inf  # rank 11 of 10
    assert conformal_quantile(np.arange(1.0, 20.0), 0.95) == 19.0  # rank ceil(20*0.95) = 19


def test_multiplier_interpolates_in_log_length_and_clamps():
    z = np.zeros((4, 2))
    table = fit_calibration(z, np.array([27, 27, 365, 365]), levels=(0.5,))
    table["27"]["dnu"]["0.5"], table["365"]["dnu"]["0.5"] = 1.0, 2.0
    middle = math.exp((math.log(27) + math.log(365)) / 2)
    assert abs(multiplier(table, middle, "dnu", 0.5) - 1.5) < 1e-9
    assert multiplier(table, 10, "dnu", 0.5) == 1.0
    assert multiplier(table, 1000, "dnu", 0.5) == 2.0


def test_no_star_in_two_folds():
    kic = np.repeat(np.arange(40), 7)
    folds = star_folds(kic, n_folds=5)
    for star in np.unique(kic):
        assert len(set(folds[kic == star])) == 1
    assert set(folds) == set(range(5))


def test_cross_fitting_never_uses_own_fold():
    # Fold 0's scores are huge; if fold 0 leaked into its own fit, its q would be huge.
    kic = np.repeat(np.arange(50), 4)
    folds = star_folds(kic, n_folds=5)
    z = np.ones((len(kic), 2))
    z[folds == 0] = 100.0
    q = cross_fitted_multipliers(z, np.full(len(kic), 27), folds, 0.68)
    assert np.all(q[folds == 0] == 1.0)


def test_choose_threshold_keeps_promise_and_answers_most():
    sigma = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    is_bad = np.array([0, 0, 0, 1, 0, 1], dtype=bool)
    # cut after 0.05: 1 bad of 5 = 20%; after 0.06: 2/6 = 33%
    assert choose_threshold(sigma, is_bad, 0.20) == 0.05
    assert choose_threshold(sigma, is_bad, 0.0) == 0.03
    assert choose_threshold(sigma[3:4], is_bad[3:4], 0.0) == 0.0
