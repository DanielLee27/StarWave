"""Train the 5-member ensemble on synthetic spectra (pre-training stage).

Run from the project root:

    python scripts/train_synthetic.py
    python scripts/train_synthetic.py --steps 500 --members 1    # quick trial

Writes checkpoints/member_{i}.pt and outputs/train_log_member_{i}.json.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from starpulse.model import ModelConfig
from starpulse.train import TrainConfig, train_ensemble

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_arguments() -> argparse.Namespace:
    """Command-line options; the defaults are the settings used for the project."""
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--members", type=int, default=5, help="ensemble size")
    parser.add_argument("--steps", type=int, default=defaults.steps, help="gradient steps per member")
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (default: auto)")
    parser.add_argument("--dnu-scatter", type=float, default=defaults.dnu_scatter,
                        help="prior scatter of dnu around the Stello relation")  # fmt: skip
    parser.add_argument("--out", default="checkpoints", help="checkpoint folder")
    parser.add_argument("--log-dir", default="outputs", help="folder for the training logs")
    return parser.parse_args()


def main() -> None:
    """Train the ensemble and print one summary line per member."""
    args = parse_arguments()
    train_config = TrainConfig(
        steps=args.steps, batch_size=args.batch_size, dnu_scatter=args.dnu_scatter
    )
    start_time = time.time()
    logs = train_ensemble(
        n_members=args.members,
        train_config=train_config,
        model_config=ModelConfig(),
        checkpoint_dir=PROJECT_ROOT / args.out,
        log_dir=PROJECT_ROOT / args.log_dir,
        device=args.device,
    )
    print(f"\nensemble finished in {(time.time() - start_time) / 60:.1f} minutes")
    for log in logs:
        print(
            f"member {log['member']}: {log['train_config']['steps']} steps, "
            f"{log['train_seconds']:.0f} s, final validation NLL {log['final_val_nll']:+.3f}"
        )


if __name__ == "__main__":
    main()
