import numpy as np

from starpulse.constants import KEPLER_LC_CADENCE_DAYS
from starpulse.data_tess import bin_to_cadence


def test_binning_averages_and_drops_mostly_empty_bins():
    step = 2.0 / 1440.0  # 2-minute cadence
    time = np.arange(0, 3.0, step)
    flux = np.sin(2 * np.pi * time / 1.5)
    gap = (time > 1.0) & (time < 1.2)
    binned_time, binned_flux = bin_to_cadence(time[~gap], flux[~gap], KEPLER_LC_CADENCE_DAYS)
    assert np.all(np.diff(binned_time) > 0.5 * KEPLER_LC_CADENCE_DAYS)
    assert not np.any((binned_time > 1.02) & (binned_time < 1.18))  # the gap stays a gap
    # A slow sine is barely changed by a 29-minute average.
    assert np.max(np.abs(binned_flux - np.sin(2 * np.pi * binned_time / 1.5))) < 0.01
