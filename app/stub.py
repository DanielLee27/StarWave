"""PLACEHOLDER estimate, used only while no trained network is available.

This is NOT the StarPulse model and it does not look at the spectrum at all.
It starts from the true parameters and adds an error whose size follows a
rough rule of thumb (fewer frequency bins and weaker modes -> wider), so that
the app's estimate panel can be built and demonstrated before training.

The server marks every response that uses this module with
`prediction_source = "placeholder"`, and the page shows a visible notice.
Never report these numbers as results.
"""

from __future__ import annotations

import math

import numpy as np

N_MEMBERS = 5
ABSTAIN_DNU_REL_SIGMA = 0.05  # same idea as the real rule: too uncertain -> abstain


def placeholder_prediction(
    numax: float,
    dnu: float,
    snr: float,
    obs_days: float,
    seed: int = 0,
) -> dict:
    """A dict with the same keys as `starpulse.predict.Predictor.predict`."""
    bin_width = 1e6 / (obs_days * 86400.0)
    bins_per_dnu = dnu / bin_width

    # Rule of thumb only: error shrinks like 1/sqrt(T), grows for weak modes,
    # and blows up once a comb tooth is only a few bins wide.
    base = 0.035 * math.sqrt(27.0 / obs_days) * (8.0 / snr) ** 0.8
    resolution_penalty = 1.0 + (6.0 / bins_per_dnu) ** 2
    dnu_alea = base * resolution_penalty
    numax_alea = 1.6 * base * (1.0 + 0.3 * resolution_penalty)
    dnu_epi = 0.45 * dnu_alea
    numax_epi = 0.35 * numax_alea
    dnu_rel = math.hypot(dnu_alea, dnu_epi)
    numax_rel = math.hypot(numax_alea, numax_epi)

    # The random offsets depend on the seed but not on obs_days, so the
    # estimate converges smoothly towards the truth as the observation grows.
    rng = np.random.default_rng(1_000_003 + int(seed))
    z_numax, z_dnu = 0.7 * rng.standard_normal(2)
    member_z = rng.standard_normal((N_MEMBERS, 2))
    member_z -= member_z.mean(axis=0)

    members = []
    for zn, zd in member_z:
        m_numax = numax * math.exp(numax_alea * z_numax + numax_epi * zn)
        m_dnu = dnu * math.exp(dnu_alea * z_dnu + dnu_epi * zd)
        members.append(
            {
                "numax": m_numax,
                "dnu": m_dnu,
                # relative (ln-space) sigmas, as in starpulse.predict
                "numax_sigma": numax_alea,
                "dnu_sigma": dnu_alea,
            }
        )
    est_numax = float(np.exp(np.mean([math.log(m["numax"]) for m in members])))
    est_dnu = float(np.exp(np.mean([math.log(m["dnu"]) for m in members])))

    def interval(centre: float, rel: float, z: float) -> list[float]:
        return [centre * math.exp(-z * rel), centre * math.exp(z * rel)]

    reasons = []
    if dnu_rel > ABSTAIN_DNU_REL_SIGMA:
        reasons.append(
            f"relative uncertainty on the spacing is {100 * dnu_rel:.1f}%, "
            f"above the {100 * ABSTAIN_DNU_REL_SIGMA:.0f}% limit"
        )
    if snr < 1.5:
        reasons.append("no clear excess power above the background")

    return {
        "numax": est_numax,
        "dnu": est_dnu,
        "numax_rel_sigma": numax_rel,
        "dnu_rel_sigma": dnu_rel,
        "aleatoric": {"numax": numax_alea, "dnu": dnu_alea},
        "epistemic": {"numax": numax_epi, "dnu": dnu_epi},
        "numax_interval68": interval(est_numax, numax_rel, 1.0),
        "dnu_interval68": interval(est_dnu, dnu_rel, 1.0),
        "numax_interval95": interval(est_numax, numax_rel, 1.96),
        "dnu_interval95": interval(est_dnu, dnu_rel, 1.96),
        "members": members,
        "n_members": N_MEMBERS,
        "abstain": bool(reasons),
        "abstain_reasons": reasons,
    }
