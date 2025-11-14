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
    num_workers=4,  # Number of CPU threads for PyTorch data loading
    num_filter_workers=20,  # Number of CPU cores for parallel noise filtering (can be high, it's preprocessing)
    # Neural network settings
    num_layers=4,  # Number of hidden layers in the fully connected network
    neurons_per_layer=512,  # Number of neurons in each hidden layer
    gradient_clip_max_norm=1.0,  # Maximum gradient norm for clipping (prevents exploding gradients)
    batch_size=2048,  # Batch size for training (larger=better GPU utilization)
    num_epochs=1000,  # Number of training epochs
    device="cuda",  # Device to train on: 'cpu' or 'cuda'
    model_save_path=_base_dir / "models",  # Directory to save trained models
    validation_split=0.2,  # Fraction of data to use for validation
    save_every=10,  # Save model checkpoint every N epochs
    # Loss function settings
    regularization_weight_start=0.0,  # NO regularization - bugs fixed, let network learn freely
    regularization_weight_end=0.0,  # Final regularization weight (no constraint)
    regularization_decay_epochs=50,  # Number of epochs to decay from start to end (not used if start=0)
    # Noise filtering settings (DISABLED - filtering ground truth breaks geometry)
    enable_noise_filter=False,  # DISABLED: Filtering T1/T3 destroys geometric consistency (unit test proved 8x worse)
    savgol_window_size=7,  # Window size for Savitzky-Golay filter (unused - filtering disabled)
    savgol_polyorder=2,  # Polynomial order for Savitzky-Golay filter (unused - filtering disabled)
    quaternion_avg_window_size=7,  # Window size for quaternion averaging filter (unused - filtering disabled)
    noise_injection_coef=0.0,  # Coefficient for re-injecting filtered noise (unused - filtering disabled)
                                # 0.0 = fully filtered, 1.0 = raw data, 0.5 = half noise
    filter_discontinuity_threshold_mm=2.0,  # Exclude samples where filtered T3 differs from unfiltered by ≥ this value (mm)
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
    # Mean provides gradient stability, but p95 is the REAL clinical target - if we can't optimize p95, network is useless
    percentile_loss_weight=0.8,  # Weight for percentile term (0.8 = heavily favor p95, mean just helps gradients)
    percentile_loss_target=95,  # Which percentile to use in loss (95 = worst-case clinical guarantee)
    # Early stopping settings
    early_stopping_patience=1e6, #200,  # Number of epochs without improvement before stopping (very patient for weekend runs)
    early_stopping_min_delta=0.000001,  # Minimum improvement (mm) to be considered significant (extremely sensitive - 1 micrometer!)
    early_stopping_restore_best_weights=True,  # Restore best weights when stopping
    # Learning settings
    learning_rate=0.001,  # Adam optimizer learning rate (higher is safe with LR scheduler)
    # LR scheduler settings
    use_lr_scheduler=True,  # Enable learning rate scheduling
    lr_scheduler_type="",  # Type of scheduler, for now ReduceLROnPlateau or nothing
    lr_scheduler_factor=0.5,  # Factor to reduce LR by
    lr_scheduler_patience=20,  # Epochs without improvement before reducing LR (more patient)
    lr_scheduler_min_lr=1e-5,  # Minimum learning rate (don't let it go too low - was 1e-7)
    # GPU thermal protection
    gpu_temp_pause_threshold=105,  # Pause training if GPU temp exceeds this (°C)
    gpu_temp_resume_threshold=95,  # Resume training when GPU temp drops below this (°C)
    # T2 computation settings (SVD-based rigid registration)
    t2_witness_point_distance=100.0,  # Distance (mm) for witness points in SVD registration
    # various epsilons to avoid divisions by 0
    eps_model=1e-8,
)


# Helper function to get all CSV files matching a pattern
def get_csv_files_pattern(pattern="*.csv"):
    """Get all CSV files in the input directory matching the pattern (recursive).

    Args:
        pattern (str): Glob pattern for CSV files (e.g., "*.csv", "xxx*.csv")

    Returns:
        list[Path]: List of Path objects for matching CSV files in directory and subdirectories
    """
    csv_dir = Path(config.csv_directory)
    if not csv_dir.exists():
        return []
    return sorted(csv_dir.rglob(pattern))
