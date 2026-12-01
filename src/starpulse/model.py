"""The neural estimator: a small 1D CNN with a Gaussian output (CLAUDE.md 4.3).

Input : one standardised log-power spectrum on the fixed log-frequency grid
        (see features.py) plus one scalar, the observation-length feature.
Output: for each of the two targets ln(nu_max) and ln(dnu), a MEAN and a
        LOG-VARIANCE. The network therefore says "my best guess is m, and I
        think my error has standard deviation s". Training with the Gaussian
        negative log-likelihood is what makes s meaningful.

Targets are predicted in normalised units

    z = (ln(value) - centre) / half_range

with fixed constants taken from the prior range, so z lies roughly in [-1, 1]
and the network outputs are O(1) from the first step.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from .constants import NUMAX_MAX, NUMAX_MIN

# ---------------------------------------------------------------------------
# Target normalisation (fixed constants, never fitted to data)
# ---------------------------------------------------------------------------

# ln(nu_max) is uniform between ln(10) and ln(250) in the prior.
LN_NUMAX_CENTRE = 0.5 * (math.log(NUMAX_MIN) + math.log(NUMAX_MAX))
LN_NUMAX_HALF_RANGE = 0.5 * (math.log(NUMAX_MAX) - math.log(NUMAX_MIN))

# dnu follows dnu ~ 0.26 * nu_max^0.77 (Stello et al. 2009), so its prior range
# is that relation evaluated at the two ends of the nu_max range.
_LN_DNU_LOW = math.log(0.26 * NUMAX_MIN**0.77)
_LN_DNU_HIGH = math.log(0.26 * NUMAX_MAX**0.77)
LN_DNU_CENTRE = 0.5 * (_LN_DNU_LOW + _LN_DNU_HIGH)
LN_DNU_HALF_RANGE = 0.5 * (_LN_DNU_HIGH - _LN_DNU_LOW)

# Column order of every [.., 2] target / prediction tensor in this project.
TARGET_NAMES = ("numax", "dnu")
TARGET_CENTRES = (LN_NUMAX_CENTRE, LN_DNU_CENTRE)
TARGET_HALF_RANGES = (LN_NUMAX_HALF_RANGE, LN_DNU_HALF_RANGE)

# The predicted log-variance (normalised units) is clamped to this interval.
# exp(-14) -> sigma of 0.1% of the half range (far below any real precision);
# exp(4)   -> sigma of 7 half ranges (i.e. "no idea"). The clamp stops the loss
# from exploding if the network outputs an extreme value early in training.
LOG_VAR_MIN = -14.0
LOG_VAR_MAX = 4.0


def _constants_like(values: tuple[float, float], like: torch.Tensor) -> torch.Tensor:
    """A [2] tensor of constants with the dtype and device of `like`."""
    return torch.tensor(values, dtype=like.dtype, device=like.device)


def normalise_targets(numax: torch.Tensor, dnu: torch.Tensor) -> torch.Tensor:
    """(nu_max [B], dnu [B]) in uHz -> normalised targets z, shape [B, 2]."""
    ln_values = torch.stack([torch.log(numax), torch.log(dnu)], dim=1)
    centres = _constants_like(TARGET_CENTRES, ln_values)
    half_ranges = _constants_like(TARGET_HALF_RANGES, ln_values)
    return (ln_values - centres) / half_ranges


def denormalise(mean: torch.Tensor, log_var: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Network outputs -> (mean of ln(value), sigma of ln(value)), each [B, 2].

    A sigma in ln space is a RELATIVE error: sigma = 0.02 means about 2%.
    """
    centres = _constants_like(TARGET_CENTRES, mean)
    half_ranges = _constants_like(TARGET_HALF_RANGES, mean)
    ln_mean = centres + half_ranges * mean
    sigma_z = torch.exp(0.5 * log_var.clamp(LOG_VAR_MIN, LOG_VAR_MAX))
    return ln_mean, half_ranges * sigma_z


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def gaussian_nll(mean: torch.Tensor, log_var: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Average negative log-likelihood of `target` under N(mean, exp(log_var)).

    For one number:   -ln p(t) = 0.5 * [ ln(2 pi) + log_var + (t - mean)^2 / var ]

    The (t - mean)^2 / var term rewards accuracy; the log_var term punishes
    claiming a large uncertainty. Their balance is minimised exactly when
    var equals the true squared error, which is why the network's sigma
    becomes an honest error bar. (Plain MSE is this loss with var fixed.)
    """
    log_var = log_var.clamp(LOG_VAR_MIN, LOG_VAR_MAX)
    squared_error = (target - mean) ** 2
    per_element = 0.5 * (math.log(2.0 * math.pi) + log_var + squared_error * torch.exp(-log_var))
    return per_element.mean()


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------


@dataclass
class ModelConfig:
    """Everything needed to rebuild the network (stored inside checkpoints)."""

    n_grid: int = 2048  # length of the input spectrum
    channels: tuple[int, ...] = (32, 64, 96, 128, 128, 128)  # one entry per conv block
    kernel_size: int = 7
    pool_bins: int = 8  # frequency segments kept by the final pooling
    hidden: int = 128  # width of the MLP head
    norm_groups: int = 8

    def to_dict(self) -> dict:
        """Plain dict for saving in a checkpoint."""
        return asdict(self)

    @staticmethod
    def from_dict(values: dict) -> "ModelConfig":
        """Inverse of `to_dict` (lists saved by torch become tuples again)."""
        values = dict(values)
        values["channels"] = tuple(values["channels"])
        return ModelConfig(**values)


class ConvBlock(nn.Module):
    """Convolution -> GroupNorm -> ReLU -> halve the length with max pooling.

    The convolution looks for local patterns (a peak, a slope); pooling halves
    the resolution so the next block sees a wider stretch of the spectrum.
    GroupNorm (not BatchNorm) normalises each spectrum on its own, so the
    network behaves identically in training and prediction.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, groups: int):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.pool = nn.MaxPool1d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, C_in, L] -> [B, C_out, L / 2]."""
        return self.pool(torch.relu(self.norm(self.conv(x))))


class StarPulseNet(nn.Module):
    """1D CNN: spectrum [B, G] + observation feature [B] -> mean, log-variance.

    Two details that matter:

    * A second input channel holds the position along the grid (-1 .. 1).
      A convolution alone cannot tell WHERE a pattern is, but nu_max is
      precisely the position of the hump, so we hand the position over.
    * The final pooling averages over `pool_bins` frequency segments rather
      than the whole axis, so coarse position survives into the MLP head.
    """

    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config if config is not None else ModelConfig()
        cfg = self.config

        blocks = []
        in_channels = 2  # spectrum + position channel
        for out_channels in cfg.channels:
            blocks.append(ConvBlock(in_channels, out_channels, cfg.kernel_size, cfg.norm_groups))
            in_channels = out_channels
        self.blocks = nn.Sequential(*blocks)

        self.pool = nn.AdaptiveAvgPool1d(cfg.pool_bins)
        n_pooled = cfg.channels[-1] * cfg.pool_bins
        # "+ 1" is the observation-length feature joined on before the head.
        self.hidden = nn.Linear(n_pooled + 1, cfg.hidden)
        self.out = nn.Linear(cfg.hidden, 4)  # 2 means + 2 log-variances

        position = torch.linspace(-1.0, 1.0, cfg.n_grid)
        self.register_buffer("position", position, persistent=False)

    def forward(
        self, features: torch.Tensor, obs_feature: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """features [B, G], obs_feature [B] -> (mean [B, 2], log_var [B, 2]).

        Both outputs are in normalised target units; column 0 is nu_max,
        column 1 is dnu. Use `denormalise` to get back to ln(uHz).
        """
        batch = features.shape[0]
        position = self.position[None, :].expand(batch, -1)
        x = torch.stack([features, position], dim=1)  # [B, 2, G]
        x = self.blocks(x)  # [B, C, G / 2^n_blocks]
        x = self.pool(x).flatten(start_dim=1)  # [B, C * pool_bins]
        x = torch.cat([x, obs_feature[:, None]], dim=1)
        x = torch.relu(self.hidden(x))
        out = self.out(x)
        return out[:, :2], out[:, 2:]


def count_parameters(model: nn.Module) -> int:
    """Number of trainable numbers in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
