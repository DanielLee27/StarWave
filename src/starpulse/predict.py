"""Load the trained ensemble and turn one spectrum into an answer with error bars.

How the ensemble is combined (all in ln space, where a sigma is a relative
error). Each member i gives a Gaussian N(m_i, s_i^2). The ensemble is the
equal-weight MIXTURE of these Gaussians, whose mean and variance are

    mean          = average of the m_i
    total variance = average of the s_i^2      (aleatoric: noise in the data)
                   + variance of the m_i       (epistemic: members disagree)

This is the law of total variance. The reported value is exp(mean).

Calibration (Phase 4). If the checkpoint folder holds a `calibration.json`
(written by scripts/calibrate_real.py), the Gaussian multipliers 1 and 1.96
are replaced by conformal multipliers fitted on validation stars, and the
abstention threshold is the one chosen there. Without the file the old
Gaussian intervals and the provisional threshold are used.

The public interface (`load_predictor`, `Predictor.predict`) is a contract
with the web app; do not change names or keys without changing the app.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from . import calibrate
from .constants import NUMAX_MAX, NUMAX_MIN
from .features import log_frequency_grid, obs_length_feature, to_features
from .model import ModelConfig, StarPulseNet, denormalise

# Fallback when no calibration.json exists: abstain when the relative 1-sigma
# error on dnu exceeds this (mass ~ dnu^-4, so 5% in dnu is already ~20% in
# mass). With a calibration file the threshold chosen on validation is used.
ABSTAIN_DNU_REL_SIGMA = 0.05

# PROVISIONAL: abstain when any member's mean lies more than this many of the
# ensemble's (aleatoric) sigmas away from the ensemble mean.
ABSTAIN_MEMBER_DISAGREEMENT_SIGMA = 3.0

# Half-widths of the central 68% and 95% intervals of a Gaussian, in sigmas.
Z_68 = 1.0
Z_95 = 1.96


def _project_root() -> Path:
    """Folder that contains src/, checkpoints/, outputs/ ..."""
    return Path(__file__).resolve().parents[2]


def find_member_checkpoints(checkpoint_dir: str | Path) -> list[Path]:
    """Sorted list of member_*.pt files in `checkpoint_dir`.

    A relative folder is looked up from the current directory first and, if it
    is not there, from the project root, so the app works wherever it is started.
    """
    folder = Path(checkpoint_dir)
    if not folder.is_absolute() and not folder.exists():
        folder = _project_root() / folder
    return sorted(folder.glob("member_*.pt"))


def load_member(path: Path, device: torch.device) -> tuple[StarPulseNet, dict]:
    """Rebuild one network from its checkpoint. Returns (model, grid settings)."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = StarPulseNet(ModelConfig.from_dict(checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, checkpoint["grid"]


class Predictor:
    """A trained ensemble plus the feature grid it was trained on."""

    def __init__(
        self,
        models: list[StarPulseNet],
        grid: torch.Tensor,
        device: torch.device,
        calibration: dict | None = None,
    ):
        self.models = models
        self.grid = grid
        self.device = device
        self.n_members = len(models)
        self.calibration = calibration  # contents of calibration.json, or None

    def predict_batch(self, features: torch.Tensor, obs_feature: torch.Tensor) -> dict:
        """Ensemble prediction for a batch of ready-made features.

        features [B, G], obs_feature [B]. Returns numpy arrays, columns are
        (nu_max, dnu), everything in ln space:
            ln_mean [B, 2]           mixture mean
            sigma_aleatoric [B, 2]   sqrt(mean of member variances)
            sigma_epistemic [B, 2]   std of member means
            sigma_total [B, 2]       sqrt(aleatoric^2 + epistemic^2)
            member_ln_mean [M, B, 2], member_sigma [M, B, 2]
        """
        features = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        obs_feature = torch.as_tensor(obs_feature, dtype=torch.float32, device=self.device)

        member_means = []
        member_sigmas = []
        with torch.no_grad():
            for model in self.models:
                ln_mean, ln_sigma = denormalise(*model(features, obs_feature))
                member_means.append(ln_mean)
                member_sigmas.append(ln_sigma)
        means = torch.stack(member_means)  # [M, B, 2]
        sigmas = torch.stack(member_sigmas)  # [M, B, 2]

        ln_mean = means.mean(dim=0)
        aleatoric_var = (sigmas**2).mean(dim=0)
        epistemic_var = ((means - ln_mean[None]) ** 2).mean(dim=0)
        total_var = aleatoric_var + epistemic_var

        return {
            "ln_mean": ln_mean.cpu().numpy(),
            "sigma_aleatoric": aleatoric_var.sqrt().cpu().numpy(),
            "sigma_epistemic": epistemic_var.sqrt().cpu().numpy(),
            "sigma_total": total_var.sqrt().cpu().numpy(),
            "member_ln_mean": means.cpu().numpy(),
            "member_sigma": sigmas.cpu().numpy(),
        }

    def predict(self, freq: np.ndarray, power: np.ndarray, obs_days: float) -> dict:
        """Estimate nu_max and dnu for ONE spectrum.

        freq [F] in uHz and power [F] in ppm^2/uHz are 1-D numpy arrays on a
        linear frequency grid; obs_days is the length of the light curve.
        Returns a dict of plain Python floats / lists (see module docstring
        and `summarise_one` for the keys).
        """
        freq = np.asarray(freq, dtype=np.float64)
        power = np.asarray(power, dtype=np.float64)
        # Real spectra can contain NaNs or non-positive values; drop those bins.
        good = np.isfinite(freq) & np.isfinite(power) & (power > 0)
        if good.sum() < 16:
            raise ValueError("spectrum has fewer than 16 usable frequency bins")

        features = to_features(freq[good], power[good], self.grid.numpy())
        obs_feature = np.array([obs_length_feature(obs_days)], dtype=np.float32)
        batch = self.predict_batch(features[None, :], obs_feature)
        return summarise_one(batch, index=0, calibration=self.calibration, obs_days=obs_days)


def interval(ln_mean: float, sigma: float, z: float) -> list[float]:
    """[low, high] in uHz: exp(mean -+ z * sigma). Symmetric in ln space."""
    return [math.exp(ln_mean - z * sigma), math.exp(ln_mean + z * sigma)]


def abstention(
    numax: float,
    dnu_rel_sigma: float,
    member_ln_mean: np.ndarray,
    ln_mean: np.ndarray,
    sigma_aleatoric: np.ndarray,
    threshold: float = ABSTAIN_DNU_REL_SIGMA,
) -> list[str]:
    """Reasons to refuse to answer (empty list = answer is given).

    member_ln_mean is [M, 2]; ln_mean and sigma_aleatoric are [2].
    `threshold` applies to dnu_rel_sigma (the calibrated one when calibrated).
    The app reads the "<x>% threshold" wording back; keep it.
    """
    reasons = []
    if dnu_rel_sigma > threshold:
        reasons.append(
            f"dnu uncertainty {100 * dnu_rel_sigma:.1f}% exceeds "
            f"{100 * threshold:.1f}% threshold"
        )
    # Largest distance of any member from the ensemble mean, in sigmas.
    disagreement = np.abs(member_ln_mean - ln_mean[None, :]) / sigma_aleatoric[None, :]
    if float(disagreement.max()) > ABSTAIN_MEMBER_DISAGREEMENT_SIGMA:
        reasons.append(
            f"ensemble members disagree by {float(disagreement.max()):.1f} sigma"
        )
    if not (NUMAX_MIN <= numax <= NUMAX_MAX):
        reasons.append("nu_max estimate outside the trained range 10-250 uHz")
    return reasons


def summarise_one(
    batch: dict, index: int, calibration: dict | None = None, obs_days: float | None = None
) -> dict:
    """Turn row `index` of a `predict_batch` result into the app's dict.

    With `calibration`, the 68% and 95% half-widths are q68 * sigma and
    q95 * sigma (conformal multipliers at this observation length), and
    numax_rel_sigma / dnu_rel_sigma report the calibrated 68% half-width.
    """
    ln_mean = batch["ln_mean"][index]  # [2]
    sigma_total = batch["sigma_total"][index]
    sigma_aleatoric = batch["sigma_aleatoric"][index]
    sigma_epistemic = batch["sigma_epistemic"][index]
    member_ln_mean = batch["member_ln_mean"][:, index, :]  # [M, 2]
    member_sigma = batch["member_sigma"][:, index, :]

    numax = math.exp(float(ln_mean[0]))
    dnu = math.exp(float(ln_mean[1]))
    if calibration is not None:
        table = calibration["multipliers"]
        q68 = [calibrate.multiplier(table, obs_days, t, 0.68) for t in calibrate.TARGETS]
        q95 = [calibrate.multiplier(table, obs_days, t, 0.95) for t in calibrate.TARGETS]
        threshold = calibration["abstain_dnu_rel_sigma"]
    else:
        q68, q95, threshold = [Z_68, Z_68], [Z_95, Z_95], ABSTAIN_DNU_REL_SIGMA
    numax_sigma = q68[0] * float(sigma_total[0])
    dnu_sigma = q68[1] * float(sigma_total[1])

    members = []
    for m in range(member_ln_mean.shape[0]):
        members.append(
            {
                "numax": math.exp(float(member_ln_mean[m, 0])),
                "dnu": math.exp(float(member_ln_mean[m, 1])),
                "numax_sigma": float(member_sigma[m, 0]),
                "dnu_sigma": float(member_sigma[m, 1]),
            }
        )

    reasons = abstention(numax, dnu_sigma, member_ln_mean, ln_mean, sigma_aleatoric, threshold)
    return {
        "numax": numax,
        "dnu": dnu,
        "numax_rel_sigma": numax_sigma,
        "dnu_rel_sigma": dnu_sigma,
        "aleatoric": {"numax": float(sigma_aleatoric[0]), "dnu": float(sigma_aleatoric[1])},
        "epistemic": {"numax": float(sigma_epistemic[0]), "dnu": float(sigma_epistemic[1])},
        "numax_interval68": interval(float(ln_mean[0]), float(sigma_total[0]), q68[0]),
        "dnu_interval68": interval(float(ln_mean[1]), float(sigma_total[1]), q68[1]),
        "numax_interval95": interval(float(ln_mean[0]), float(sigma_total[0]), q95[0]),
        "dnu_interval95": interval(float(ln_mean[1]), float(sigma_total[1]), q95[1]),
        "calibrated": calibration is not None,
        "members": members,
        "n_members": len(members),
        "abstain": len(reasons) > 0,
        "abstain_reasons": reasons,
    }


def load_predictor(
    checkpoint_dir: str | Path = "checkpoints",
    device: str | torch.device | None = None,
) -> Predictor:
    """Load every member_*.pt found in `checkpoint_dir` into a Predictor.

    Raises FileNotFoundError if there are none (i.e. nothing was trained yet).
    """
    paths = find_member_checkpoints(checkpoint_dir)
    if len(paths) == 0:
        raise FileNotFoundError(
            f"no member_*.pt checkpoints in '{checkpoint_dir}'; "
            "run scripts/train_synthetic.py first"
        )
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    models = []
    grid_settings = None
    for path in paths:
        model, member_grid = load_member(path, device)
        if grid_settings is not None and member_grid != grid_settings:
            raise ValueError(f"{path.name} was trained on a different feature grid")
        grid_settings = member_grid
        models.append(model)

    grid = log_frequency_grid(
        grid_settings["n_points"], grid_settings["f_min"], grid_settings["f_max"]
    )
    return Predictor(models, grid, device, calibrate.load(paths[0].parent / "calibration.json"))
