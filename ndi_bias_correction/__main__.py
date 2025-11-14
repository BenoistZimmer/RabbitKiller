import argparse
import warnings

# Suppress deprecation warnings BEFORE importing torch
# (warnings are triggered during torch initialization and module imports)
warnings.filterwarnings("ignore", message=".*pynvml package is deprecated.*")
warnings.filterwarnings("ignore", message=".*verbose parameter is deprecated.*")

import torch

from .action_feed import action_feed
from .action_train import action_train
from .action_tune import action_tune
from .config import config

# Limit PyTorch CPU thread usage to avoid overwhelming the system
# This prevents PyTorch from spawning 32 threads on a 32-core machine
# Use max(1, num_workers) to ensure positive integer for set_num_threads
num_threads = max(1, config.num_workers)
torch.set_num_threads(num_threads)
torch.set_num_interop_threads(num_threads)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NDI Bias Correction - CSV ingestion, training, and hyperparameter optimization"
    )
    parser.add_argument(
        "action",
        choices=["feed", "train", "tune"],
        help="Action to perform: feed (ingest CSV), train (train network), tune (hyperparameter search)",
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

    # Tune action arguments
    parser.add_argument(
        "--num-samples",
        type=int,
        help="[tune] Number of trials to run (default: from tune_config)",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        help="[tune] Maximum epochs per trial (default: from tune_config)",
    )
    parser.add_argument(
        "--grace-period",
        type=int,
        help="[tune] Grace period before ASHA can stop trials (default: from tune_config)",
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
    elif args.action == "tune":
        action_tune(
            num_samples=args.num_samples,
            max_epochs=args.max_epochs,
            grace_period=args.grace_period,
        )
