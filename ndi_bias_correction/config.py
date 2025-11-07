import types
from pathlib import Path

_home = Path.home()
_base_dir = _home / "benoist_rabbit_killer"

config = types.SimpleNamespace(
    # Database settings
    database_path=_base_dir / "NDI_bias_correction.sqlite",
    # CSV settings
    csv_directory=_base_dir / "TestInputs_unprocessed",
    csv_delimiter=";",
    csv_processed_directory=_base_dir / "TestInputs_processed",
    # for when providing an explicit list of files rather than a pattern TODO still used?
    csv_files=["measurements.csv"],
    # NaviTracker hardware settings
    num_faces=3,  # Number of faces on NaviTracker (1 or 3)
    # Performance settings
    num_workers=4,  # Number of CPU threads for PyTorch (leave some cores free)
    num_filter_workers=20,  # Number of CPU cores for parallel noise filtering (can be high, it's preprocessing)
    # Neural network settings
    num_layers=5,  # Number of hidden layers in the fully connected network
    neurons_per_layer=2048,  # Number of neurons in each hidden layer
    gradient_clip_max_norm=1.0,  # Maximum gradient norm for clipping (prevents exploding gradients)
    batch_size=2048,  # Batch size for training (larger=better GPU utilization)
    num_epochs=1000,  # Number of training epochs
    device="cuda",  # Device to train on: 'cpu' or 'cuda'
    model_save_path=_base_dir / "models",  # Directory to save trained models
    validation_split=0.2,  # Fraction of data to use for validation
    save_every=10,  # Save model checkpoint every N epochs
    # Loss function settings
    regularization_weight_start=1.0,  # Initial regularization weight (strong constraint)
    regularization_weight_end=0.0,  # Final regularization weight (no constraint)
    regularization_decay_epochs=50,  # Number of epochs to decay from start to end
    # Noise filtering settings
    enable_noise_filter=True,  # Apply Savitzky-Golay filter to remove measurement noise (~0.2mm optical noise)
    noise_filter_window_size=31,  # Window size for filter (must be odd: 5, 7, 9, etc.)
    # Mixed precision training
    use_mixed_precision=False,  # Use FP16 for forward pass (faster, less memory, but may have gradient issues)
    # Metrics settings - list of (percentile, is_major) tuples
    # Major metrics appear in separate TensorBoard category for easy access
    error_percentiles=[
        (50, False),   # Median - informative but not critical
        (95, True),    # 95th percentile - MAJOR: worst-case guarantee for clinical use
        (99, True),    # 99th percentile - MAJOR: outlier detection
    ],
    # Percentile-based loss (robust to outliers)
    # Loss = (1-w)*mean + w*percentile - trades average accuracy for worst-case robustness
    percentile_loss_weight=0.8,  # Weight for percentile term in loss (0.0=pure mean, 1.0=pure percentile)
    percentile_loss_target=95,  # Which percentile to use in loss (typically 90, 95, or 99)
    # Early stopping settings (patience-based validation plateau detection)
    # UPDATED: Increased for slow final convergence phase (was stopping too early at 22-27 epochs)
    early_stopping_patience=100,  # Stop if no improvement for this many epochs (0 = disabled)
    early_stopping_min_delta=0.00001,  # Minimum change in validation loss to count as improvement (mm) - 10x more sensitive
    early_stopping_restore_best=True,  # Restore best weights after stopping (vs. keep final)
    # Learning rate parameters (ReduceLROnPlateau - automatically reduce LR when validation plateaus)
    learning_rate=0.01,  # Initial learning rate for optimizer (increased from 0.001 since scheduler will reduce it)
    use_lr_scheduler=True,  # Enable/disable learning rate scheduler
    lr_scheduler_type="plateau",  # Type: "plateau", "step", "cosine", or None
    lr_scheduler_factor=0.5,  # ReduceLROnPlateau: multiply LR by this when plateau detected (0.5 = halve LR)
    lr_scheduler_patience=10,  # ReduceLROnPlateau: epochs without improvement before reducing LR
    lr_scheduler_min_lr=1e-6,  # Minimum learning rate (stop reducing below this)
    lr_scheduler_threshold=0.00001,  # ReduceLROnPlateau: min improvement to count as "progress" (same as early_stopping_min_delta)
    # various epsilons to avoid divisions by 0
    eps_model=1e-8,
)


# Helper function to get all CSV files matching a pattern
def get_csv_files_pattern(pattern="*.csv"):
    """Get all CSV files in the input directory matching the pattern.

    Args:
        pattern (str): Glob pattern for CSV files (e.g., "*.csv", "xxx*.csv")

    Returns:
        list[Path]: List of Path objects for matching CSV files
    """
    csv_dir = Path(config.csv_directory)
    if not csv_dir.exists():
        return []
    return sorted(csv_dir.glob(pattern))
