import types
from pathlib import Path

config = types.SimpleNamespace(
    # Database settings
    database_path=r"D:\Tmp\RabitKillerDB\NDI_bias_correction.sqlite",
    # CSV settings
    csv_directory=Path(r"D:\Tmp\TestInputs_unprocessed"),
    csv_files=[
        "measurements.csv"
    ],  # for when providing an explicit list of files rather than a pattern TODOBL still used?
    csv_processed_directory=Path(
        r"D:\Tmp\TestInputs_processed"
    ),  # Directory to move processed CSV files
    csv_delimiter=";",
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
