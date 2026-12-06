"""Training loop for the synthetic pre-training stage (CLAUDE.md 4.1, 4.3).

Data are generated on the fly: every training batch is a fresh set of stars
from the simulator, so the network never sees the same spectrum twice and
cannot memorise a training set. Each batch uses one observation length drawn
at random from OBS_LENGTHS_DAYS.

A *deep ensemble* is simply the same training run repeated with different
random seeds (different initial weights and different stars). Where the
members agree the answer is determined by the data; where they disagree the
model itself is unsure (epistemic uncertainty).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .constants import KEPLER_LC_NYQUIST, OBS_LENGTHS_DAYS
from .features import log_frequency_grid, obs_length_feature, to_features
from .model import (
    ModelConfig,
    StarPulseNet,
    count_parameters,
    denormalise,
    gaussian_nll,
    normalise_targets,
)
from .simulate import add_noise, frequency_grid, mean_psd, sample_prior

# Seed of the fixed validation set. Training seeds are small integers, so this
# large number can never collide with them.
VALIDATION_SEED = 900_001


@dataclass
class TrainConfig:
    """All training settings in one place (saved inside every checkpoint)."""

    # 9000 steps of 128 stars take ~4.5 min per member on an RTX 4060
    # (~30 ms per step, of which ~2/3 is the network and ~1/3 the simulator).
    steps: int = 9000  # number of gradient steps
    batch_size: int = 128  # stars per step
    learning_rate: float = 2e-3  # peak learning rate
    weight_decay: float = 1e-4
    warmup_steps: int = 200  # linear ramp-up of the learning rate
    grad_clip: float = 5.0  # maximum gradient norm
    val_every: int = 1000  # validate every this many steps
    val_stars_per_length: int = 256
    sim_chunk: int = 64  # stars simulated at once (memory limit)
    f_min: float = 1.0  # lower edge of the feature grid [uHz]
    f_max: float = KEPLER_LC_NYQUIST  # upper edge of the feature grid [uHz]
    dnu_scatter: float = 0.06  # prior scatter of dnu around the Stello relation


@dataclass
class Batch:
    """One batch ready for the network."""

    features: torch.Tensor  # [B, G] standardised log power
    obs_feature: torch.Tensor  # [B] observation-length feature
    targets: torch.Tensor  # [B, 2] normalised ln(nu_max), ln(dnu)
    numax: torch.Tensor  # [B] true nu_max in uHz
    dnu: torch.Tensor  # [B] true dnu in uHz


def pick_device(device: str | torch.device | None = None) -> torch.device:
    """Use the GPU when there is one, otherwise the CPU."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_generators(
    seed: int, device: torch.device
) -> tuple[torch.Generator, torch.Generator]:
    """Two seeded random generators: one on the CPU, one on `device`.

    The simulator draws star parameters on the CPU; the Exp(1) noise is drawn
    on the device where the spectra live. PyTorch needs a generator per device.
    """
    cpu_generator = torch.Generator().manual_seed(seed)
    if device.type == "cpu":
        return cpu_generator, cpu_generator
    device_generator = torch.Generator(device=device).manual_seed(seed)
    return cpu_generator, device_generator


def simulate_batch(
    n: int,
    obs_days: float,
    generators: tuple[torch.Generator, torch.Generator],
    device: torch.device,
    grid: torch.Tensor,
    sim_chunk: int = 64,
    dnu_scatter: float = 0.06,
) -> Batch:
    """Simulate `n` stars observed for `obs_days` and turn them into features.

    The mean model is evaluated in float32 on `device` (fast, and accurate
    enough for training data); features.py then works in float64.
    """
    cpu_generator, device_generator = generators
    theta = sample_prior(n, cpu_generator, dnu_scatter=dnu_scatter)
    theta_device = {name: value.to(device=device, dtype=torch.float32) for name, value in theta.items()}
    freq = frequency_grid(obs_days).to(device)

    with torch.no_grad():
        mean = mean_psd(freq, theta_device, chunk=sim_chunk)
        observed = add_noise(mean, device_generator)
        features = to_features(freq, observed, grid.to(device))

    numax = theta["numax"].to(device=device, dtype=torch.float32)
    dnu = theta["dnu"].to(device=device, dtype=torch.float32)
    obs_feature = torch.full((n,), obs_length_feature(obs_days), dtype=torch.float32, device=device)
    return Batch(features, obs_feature, normalise_targets(numax, dnu), numax, dnu)


def make_validation_set(
    stars_per_length: int,
    device: torch.device,
    grid: torch.Tensor,
    seed: int = VALIDATION_SEED,
    sim_chunk: int = 64,
    dnu_scatter: float = 0.06,
) -> dict[int, Batch]:
    """A fixed, seeded set of synthetic stars for every observation length.

    Being fixed, its loss is comparable between steps and between ensemble
    members. Returns {obs_days: Batch}.
    """
    generators = make_generators(seed, device)
    return {
        obs_days: simulate_batch(
            stars_per_length, obs_days, generators, device, grid, sim_chunk, dnu_scatter
        )
        for obs_days in OBS_LENGTHS_DAYS
    }


def learning_rate_at(step: int, config: TrainConfig) -> float:
    """Learning-rate schedule: linear warm-up, then half a cosine down to zero.

    Warm-up avoids huge first steps while the variance head is still random;
    the cosine decay lets the weights settle at the end.
    """
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    progress = (step - config.warmup_steps) / max(1, config.steps - config.warmup_steps)
    return 0.5 * config.learning_rate * (1.0 + math.cos(math.pi * progress))


def validation_metrics(model: StarPulseNet, val_set: dict[int, Batch]) -> dict:
    """Loss and median relative errors on the fixed validation set.

    Returns {"nll": average over lengths, "per_length": {days: {...}}}.
    """
    model.eval()
    per_length = {}
    with torch.no_grad():
        for obs_days, batch in val_set.items():
            mean, log_var = model(batch.features, batch.obs_feature)
            nll = gaussian_nll(mean, log_var, batch.targets).item()
            ln_mean, _ = denormalise(mean, log_var)
            numax_error = (torch.exp(ln_mean[:, 0]) / batch.numax - 1.0).abs().median().item()
            dnu_error = (torch.exp(ln_mean[:, 1]) / batch.dnu - 1.0).abs().median().item()
            per_length[str(obs_days)] = {
                "nll": nll,
                "numax_median_abs_rel_err": numax_error,
                "dnu_median_abs_rel_err": dnu_error,
            }
    model.train()
    average_nll = sum(entry["nll"] for entry in per_length.values()) / len(per_length)
    return {"nll": average_nll, "per_length": per_length}


def train_step(
    model: StarPulseNet,
    optimizer: torch.optim.Optimizer,
    batch: Batch,
    grad_clip: float,
) -> float:
    """One gradient step on one batch. Returns the loss before the step."""
    mean, log_var = model(batch.features, batch.obs_feature)
    loss = gaussian_nll(mean, log_var, batch.targets)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return loss.item()


def save_checkpoint(
    path: Path,
    model: StarPulseNet,
    train_config: TrainConfig,
    seed: int,
    val: dict,
) -> None:
    """Write the weights plus everything needed to rebuild the model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": model.config.to_dict(),
            "train_config": asdict(train_config),
            "grid": {
                "n_points": model.config.n_grid,
                "f_min": train_config.f_min,
                "f_max": train_config.f_max,
            },
            "seed": seed,
            "val": val,
        },
        path,
    )


def train_member(
    seed: int,
    member_index: int | None = None,
    train_config: TrainConfig | None = None,
    model_config: ModelConfig | None = None,
    checkpoint_dir: str | Path = "checkpoints",
    log_dir: str | Path = "outputs",
    device: str | torch.device | None = None,
    val_set: dict[int, Batch] | None = None,
    verbose: bool = True,
) -> dict:
    """Train one network from scratch and save checkpoints/member_{i}.pt.

    `seed` fixes the initial weights, the stars and the order of observation
    lengths, so a run can be repeated. Returns the training log (also written
    to outputs/train_log_member_{i}.json).
    """
    train_config = train_config if train_config is not None else TrainConfig()
    model_config = model_config if model_config is not None else ModelConfig()
    member_index = member_index if member_index is not None else seed
    device = pick_device(device)

    grid = log_frequency_grid(model_config.n_grid, train_config.f_min, train_config.f_max)
    if val_set is None:
        val_set = make_validation_set(
            train_config.val_stars_per_length, device, grid, sim_chunk=train_config.sim_chunk,
            dnu_scatter=train_config.dnu_scatter,
        )

    torch.manual_seed(seed)  # fixes the initial weights
    generators = make_generators(seed, device)  # fixes the training stars
    model = StarPulseNet(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay
    )

    log = {
        "member": member_index,
        "seed": seed,
        "device": str(device),
        "n_parameters": count_parameters(model),
        "train_config": asdict(train_config),
        "model_config": model_config.to_dict(),
        "history": [],
    }
    start_time = time.time()
    recent_losses: list[float] = []

    for step in range(train_config.steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate_at(step, train_config)

        # One observation length per batch, drawn with the seeded generator.
        choice = torch.randint(len(OBS_LENGTHS_DAYS), (1,), generator=generators[0]).item()
        obs_days = OBS_LENGTHS_DAYS[choice]
        batch = simulate_batch(
            train_config.batch_size, obs_days, generators, device, grid, train_config.sim_chunk,
            train_config.dnu_scatter,
        )
        recent_losses.append(train_step(model, optimizer, batch, train_config.grad_clip))

        is_last = step + 1 == train_config.steps
        if (step + 1) % train_config.val_every == 0 or is_last:
            val = validation_metrics(model, val_set)
            entry = {
                "step": step + 1,
                "elapsed_s": time.time() - start_time,
                "lr": learning_rate_at(step, train_config),
                "train_nll": sum(recent_losses) / len(recent_losses),
                "val_nll": val["nll"],
                "val_per_length": val["per_length"],
            }
            log["history"].append(entry)
            recent_losses = []
            if verbose:
                print(
                    f"member {member_index} step {entry['step']:5d} "
                    f"train NLL {entry['train_nll']:+.3f}  val NLL {entry['val_nll']:+.3f}  "
                    f"({entry['elapsed_s']:.0f} s)",
                    flush=True,
                )

    log["final_val_nll"] = log["history"][-1]["val_nll"]
    log["train_seconds"] = time.time() - start_time
    final_val = validation_metrics(model, val_set)
    save_checkpoint(
        Path(checkpoint_dir) / f"member_{member_index}.pt", model, train_config, seed, final_val
    )

    log_path = Path(log_dir) / f"train_log_member_{member_index}.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(log, indent=2))
    return log


def train_ensemble(
    n_members: int = 5,
    train_config: TrainConfig | None = None,
    model_config: ModelConfig | None = None,
    checkpoint_dir: str | Path = "checkpoints",
    log_dir: str | Path = "outputs",
    device: str | torch.device | None = None,
    verbose: bool = True,
) -> list[dict]:
    """Train `n_members` networks with seeds 0, 1, 2, ... and return their logs.

    All members share the same fixed validation set, so their validation
    losses can be compared directly.
    """
    train_config = train_config if train_config is not None else TrainConfig()
    model_config = model_config if model_config is not None else ModelConfig()
    device = pick_device(device)
    grid = log_frequency_grid(model_config.n_grid, train_config.f_min, train_config.f_max)
    val_set = make_validation_set(
        train_config.val_stars_per_length, device, grid, sim_chunk=train_config.sim_chunk
    )

    logs = []
    for member_index in range(n_members):
        logs.append(
            train_member(
                seed=member_index,
                member_index=member_index,
                train_config=train_config,
                model_config=model_config,
                checkpoint_dir=checkpoint_dir,
                log_dir=log_dir,
                device=device,
                val_set=val_set,
                verbose=verbose,
            )
        )
    return logs
