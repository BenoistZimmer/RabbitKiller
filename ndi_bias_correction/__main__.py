import argparse

import torch

from .action_feed import action_feed
from .action_train import action_train
from .config import config

# Limit PyTorch CPU thread usage to avoid overwhelming the system
# This prevents PyTorch from spawning 32 threads on a 32-core machine
torch.set_num_threads(config.num_workers)
torch.set_num_interop_threads(config.num_workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NDI Bias Correction - CSV ingestion and neural network training"
    )
    parser.add_argument(
        "action",
        choices=["feed", "train"],
        help="Action to perform: feed (ingest CSV files) or train (train neural network)",
    )

    # Feed action arguments
    parser.add_argument(
        "--csv-pattern",
        default="*Plate Test Result*.csv",
        help="[feed] Glob pattern for CSV files (e.g., 'xxx*.csv')",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="[feed] Process files once and exit (instead of continuous monitoring)",
    )
    parser.add_argument(
        "--debounce",
        type=float,
        default=0.5,
        help="[feed] Seconds to wait after file detection before processing (default: 0.5)",
    )

    # Train action arguments
    parser.add_argument(
        "--epochs",
        type=int,
        help="[train] Number of training epochs (default: from config)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="[train] Batch size for training (default: from config)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        help="[train] Learning rate for optimizer (default: from config)",
    )
    parser.add_argument(
        "--validation-split",
        type=float,
        help="[train] Fraction of data for validation (default: from config)",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=10,
        help="[train] Save checkpoint every N epochs (default: 10)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        help="[train] Name for saved model (default: timestamped name)",
    )

    args = parser.parse_args()

    if args.action == "feed":
        action_feed(
            csv_pattern=args.csv_pattern,
            watch_mode=not args.once,
            debounce_time=args.debounce,
        )
    elif args.action == "train":
        action_train(
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            validation_split=args.validation_split,
            save_every=args.save_every,
            model_name=args.model_name,
        )
