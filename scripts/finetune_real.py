"""Fine-tune the synthetic-trained ensemble on real Kepler chunks.

Needs: checkpoints/member_*.pt (scripts/train_synthetic.py) and a real dataset
(scripts/build_pilot_dataset.py --n-stars 300 --name real_300).

Run from the project root:
    python scripts/finetune_real.py --name real_300

Writes checkpoints_finetuned/member_*.pt and outputs/finetune_log.json.
The original checkpoints are left untouched, so the synthetic-only and the
fine-tuned network can be compared (that difference is the sim-to-real gap).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from starpulse.finetune import FinetuneConfig, finetune_ensemble

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune on real Kepler chunks.")
    parser.add_argument("--name", default="real_300", help="dataset name used when building it")
    parser.add_argument("--steps", type=int, default=FinetuneConfig.steps)
    parser.add_argument("--members", type=int, default=5)
    parser.add_argument("--source", default="checkpoints", help="pre-trained checkpoint folder")
    parser.add_argument("--target", default="checkpoints_finetuned", help="where to save")
    parser.add_argument("--log", default="outputs/finetune_log.json")
    args = parser.parse_args()

    logs = finetune_ensemble(
        args.name,
        n_members=args.members,
        config=FinetuneConfig(steps=args.steps),
        source_dir=ROOT / args.source,
        target_dir=ROOT / args.target,
        log_path=ROOT / args.log,
    )
    print("\nReal validation loss (lower is better):")
    for log in logs:
        print(
            f"  member {log['member']}: {log['val_nll_before']:+.3f} -> {log['val_nll_after']:+.3f}"
            f"  (best at step {log['best_step']}, {log['seconds']:.0f} s)"
        )


if __name__ == "__main__":
    main()
