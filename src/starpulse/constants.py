"""Shared constants. One place, so synthetic and real pipelines can never disagree.

Units used everywhere in this project:
    frequency  -> microhertz (uHz)
    power      -> ppm^2 / uHz   (one-sided power spectral density)
    time       -> days
"""

# --- Solar reference values for the scaling relations (CLAUDE.md section 2.3).
# NOTE: different papers use slightly different values. Before comparing with a
# catalog's masses/radii, check which references that catalog used.
NUMAX_SUN = 3090.0  # uHz
DNU_SUN = 135.1  # uHz
TEFF_SUN = 5777.0  # K

# --- Kepler long cadence.
KEPLER_LC_CADENCE_DAYS = 29.4244 / (60.0 * 24.0)  # 29.4244 minutes
SECONDS_PER_DAY = 86400.0

# Nyquist frequency = 1 / (2 * cadence). For Kepler long cadence this is ~283.2 uHz.
KEPLER_LC_NYQUIST = 1e6 / (2.0 * KEPLER_LC_CADENCE_DAYS * SECONDS_PER_DAY)

# --- The observation lengths the whole project compares (signature figure x-axis).
OBS_LENGTHS_DAYS = (27, 54, 80, 180, 365)

# --- Range of nu_max we care about (red giants visible in long cadence).
NUMAX_MIN = 10.0  # uHz
NUMAX_MAX = 250.0  # uHz


def bin_width_uhz(obs_days: float) -> float:
    """Frequency resolution of a time series of length T: 1/T, converted to uHz."""
    return 1e6 / (obs_days * SECONDS_PER_DAY)
