"""Fine-tuning: adapt the synthetic-trained network to real Kepler spectra.

Pre-training taught the network what an oscillation comb looks like, using
unlimited simulated stars. But the simulator is not the real sky (no mixed
modes, approximate granulation, no detrending filter). Fine-tuning continues
training FROM THE PRE-TRAINED WEIGHTS on real chunks whose labels come from the
4-year catalog.

Three choices keep it honest and stable:

* Small learning rate (10x below pre-training). We want to adjust what the
  network knows, not erase it.
* Every batch is half real, half fresh synthetic. A few hundred real stars are
  easy to memorise; the synthetic half keeps reminding the network of the
  general rule ("rehearsal").
* Only TRAIN stars are used for gradients. VAL stars decide when to stop
  (the weights with the best validation loss are kept). TEST stars are never
  loaded here.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .constants import OBS_LENGTHS_DAYS
from .features import log_frequency_grid
from .model import ModelConfig, StarPulseNet, denormalise, gaussian_nll, normalise_targets
from .real_dataset import RealChunks, load_all_features, select_split
from .train import TrainConfig, learning_rate_at, make_generators, pick_device, simulate_batch


@dataclass
class FinetuneConfig:
    """All fine-tuning settings (saved inside the fine-tuned checkpoint)."""

    steps: int = 2000
    real_per_batch: int = 64
    synthetic_per_batch: int = 64
    learning_rate: float = 2e-4  # pre-training used 2e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 100
    grad_clip: float = 5.0
    val_every: int = 100


def rows_by_length(chunks: RealChunks) -> dict[int, np.ndarray]:
    """{observation length: row numbers of the chunks with that length}."""
    return {
        obs_days: np.flatnonzero(chunks.obs_days == obs_days)
        for obs_days in OBS_LENGTHS_DAYS
        if np.any(chunks.obs_days == obs_days)
    }


def sample_real_rows(
    by_length: dict[int, np.ndarray], n: int, rng: np.random.Generator
) -> np.ndarray:
    """Pick `n` real chunks: first a random length, then a random chunk of it.

    A star gives ~12 chunks of 27 days but only one of 365 days. Picking rows
    uniformly would make the network see 27-day chunks 12x more often; picking
    the length first gives every observation length the same weight.
    """
    lengths = list(by_length.keys())
    rows = np.zeros(n, dtype=np.int64)
    for i in range(n):
        candidates = by_length[lengths[rng.integers(len(lengths))]]
        rows[i] = candidates[rng.integers(len(candidates))]
    return rows


def real_validation_metrics(model: StarPulseNet, chunks: RealChunks) -> dict:
    """Loss and median errors on real chunks, averaged over observation lengths."""
    model.eval()
    per_length = {}
    with torch.no_grad():
        mean, log_var = model(chunks.features, chunks.obs_feature)
        targets = normalise_targets(chunks.numax, chunks.dnu)
        ln_mean, _ = denormalise(mean, log_var)
        numax_error = (torch.exp(ln_mean[:, 0]) / chunks.numax - 1.0).abs()
        dnu_error = (torch.exp(ln_mean[:, 1]) / chunks.dnu - 1.0).abs()
        for obs_days, rows in rows_by_length(chunks).items():
            rows_t = torch.as_tensor(rows, device=mean.device)
            per_length[str(obs_days)] = {
                "nll": gaussian_nll(mean[rows_t], log_var[rows_t], targets[rows_t]).item(),
                "numax_median_abs_rel_err": numax_error[rows_t].median().item(),
                "dnu_median_abs_rel_err": dnu_error[rows_t].median().item(),
            }
    model.train()
    average_nll = sum(entry["nll"] for entry in per_length.values()) / len(per_length)
    return {"nll": average_nll, "per_length": per_length}


def finetune_member(
    member_index: int,
    train_chunks: RealChunks,
    val_chunks: RealChunks,
    grid: torch.Tensor,
    config: FinetuneConfig,
    source_dir: Path,
    target_dir: Path,
    device: torch.device,
    verbose: bool = True,
) -> dict:
    """Fine-tune one pre-trained member and save it to `target_dir`.

    Returns the log: validation loss before, during and after fine-tuning.
    """
    checkpoint = torch.load(
        source_dir / f"member_{member_index}.pt", map_location=device, weights_only=True
    )
    model = StarPulseNet(ModelConfig.from_dict(checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model_state"])  # start from the pre-trained weights
    # Rehearse with the prior the member was pre-trained on (older checkpoints: 0.06).
    dnu_scatter = checkpoint["train_config"].get("dnu_scatter", 0.06)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    # Reuse the warm-up + cosine schedule of pre-training with our own numbers.
    schedule = TrainConfig(
        steps=config.steps, learning_rate=config.learning_rate, warmup_steps=config.warmup_steps
    )

    seed = 10_000 + member_index  # different from every pre-training seed
    rng = np.random.default_rng(seed)
    generators = make_generators(seed, device)
    by_length = rows_by_length(train_chunks)
    real_targets = normalise_targets(train_chunks.numax, train_chunks.dnu)

    before = real_validation_metrics(model, val_chunks)
    best_nll = before["nll"]
    best_step = 0
    best_state = copy.deepcopy(model.state_dict())
    history = [{"step": 0, "val_nll": before["nll"], "val_per_length": before["per_length"]}]
    start_time = time.time()

    for step in range(config.steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate_at(step, schedule)

        # Real half of the batch.
        rows = torch.as_tensor(
            sample_real_rows(by_length, config.real_per_batch, rng), device=device
        )
        features = train_chunks.features[rows]
        obs_feature = train_chunks.obs_feature[rows]
        targets = real_targets[rows]

        # Synthetic half: fresh simulated stars at one random observation length.
        if config.synthetic_per_batch > 0:
            obs_days = OBS_LENGTHS_DAYS[rng.integers(len(OBS_LENGTHS_DAYS))]
            synthetic = simulate_batch(
                config.synthetic_per_batch, obs_days, generators, device, grid,
                dnu_scatter=dnu_scatter,
            )
            features = torch.cat([features, synthetic.features])
            obs_feature = torch.cat([obs_feature, synthetic.obs_feature])
            targets = torch.cat([targets, synthetic.targets])

        mean, log_var = model(features, obs_feature)
        loss = gaussian_nll(mean, log_var, targets)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        if (step + 1) % config.val_every == 0 or step + 1 == config.steps:
            val = real_validation_metrics(model, val_chunks)
            history.append(
                {"step": step + 1, "val_nll": val["nll"], "val_per_length": val["per_length"]}
            )
            if val["nll"] < best_nll:  # early stopping: remember the best weights
                best_nll = val["nll"]
                best_step = step + 1
                best_state = copy.deepcopy(model.state_dict())
            if verbose:
                print(
                    f"member {member_index} step {step + 1:5d}  real val NLL {val['nll']:+.3f}"
                    f"  (best {best_nll:+.3f} at step {best_step})",
                    flush=True,
                )

    # Save in the same format as pre-training, so predict.load_predictor reads it.
    checkpoint["model_state"] = best_state
    checkpoint["finetune"] = {
        "config": asdict(config),
        "best_step": best_step,
        "val_nll_before": before["nll"],
        "val_nll_after": best_nll,
        "n_train_chunks": len(train_chunks),
        "n_val_chunks": len(val_chunks),
    }
    target_dir.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, target_dir / f"member_{member_index}.pt")

    return {
        "member": member_index,
        "seconds": time.time() - start_time,
        "best_step": best_step,
        "val_nll_before": before["nll"],
        "val_nll_after": best_nll,
        "history": history,
    }


def finetune_ensemble(
    dataset_name: str,
    n_members: int = 5,
    config: FinetuneConfig | None = None,
    source_dir: str | Path = "checkpoints",
    target_dir: str | Path = "checkpoints_finetuned",
    log_path: str | Path = "outputs/finetune_log.json",
    device: str | torch.device | None = None,
) -> list[dict]:
    """Fine-tune every pre-trained member on the TRAIN stars of `dataset_name`."""
    config = config if config is not None else FinetuneConfig()
    device = pick_device(device)
    source_dir, target_dir = Path(source_dir), Path(target_dir)

    first = torch.load(source_dir / "member_0.pt", map_location="cpu", weights_only=True)
    grid = log_frequency_grid(
        first["grid"]["n_points"], first["grid"]["f_min"], first["grid"]["f_max"]
    )

    table, features = load_all_features(dataset_name, grid)
    train_chunks = select_split(table, features, "train", device)
    val_chunks = select_split(table, features, "val", device)
    print(
        f"train: {train_chunks.table['kic'].nunique()} stars, {len(train_chunks)} chunks | "
        f"val: {val_chunks.table['kic'].nunique()} stars, {len(val_chunks)} chunks"
    )

    logs = []
    for member_index in range(n_members):
        logs.append(
            finetune_member(
                member_index, train_chunks, val_chunks, grid, config, source_dir, target_dir, device
            )
        )
    Path(log_path).write_text(json.dumps({"config": asdict(config), "members": logs}, indent=2))
    return logs
