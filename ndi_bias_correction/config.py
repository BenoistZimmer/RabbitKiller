import types
from pathlib import Path

_home = Path.home()
_base_dir = _home / "benoist_rabbit_killer"

config = types.SimpleNamespace(
    # Database settings
    database_path=_base_dir / "NDI_bias_correction.sqlite",
    # CSV settings
    csv_directory=_base_dir / "TestInputs_unprocessed",
    # for when providing an explicit list of files rather than a pattern TODOBL still used?
    csv_files=["measurements.csv"],
    csv_processed_directory=_base_dir / "TestInputs_processed",
    csv_delimiter=";",
    # Neural network settings
    num_layers=3,  # Number of hidden layers in the fully connected network
    neurons_per_layer=128,  # Number of neurons in each hidden layer
    learning_rate=0.001,  # Learning rate for optimizer
    batch_size=32,  # Batch size for training
    num_epochs=100,  # Number of training epochs
    device="cpu",  # Device to train on: 'cpu' or 'cuda'
    model_save_path=_base_dir / "models",  # Directory to save trained models
    validation_split=0.2,  # Fraction of data to use for validation
    save_every=10,  # Save model checkpoint every N epochs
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
