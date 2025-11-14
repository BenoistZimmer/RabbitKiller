import csv
import shutil
from pathlib import Path
from .config import config
from .storage import COLUMN_SCHEMA, get_columns_by_usage

# Extract column name lists from schema
input_col_names = [col.name for col in COLUMN_SCHEMA if col.in_csv]
required_cols = [col.name for col in COLUMN_SCHEMA if col.in_database]


def ingest_csv(csv_path):
    """Ingest a single CSV file containing NDI measurements.

    Expected CSV columns are defined in COLUMN_SCHEMA (all columns with in_csv=True):
    - Timestamp, RMS, Visibility
    - Raw position: raw_pos.x/y/z(mm)
    - Raw rotation: raw_rot.Qw/Qx/Qy/Qz(quaternion in radians)
    - Face number: face_num
    - Marker positions: marker1/2/3.x/y/z(mm)
    - Witness transform: 4spheres-ForS6-B_05Feb25_witness_inSIZE_Tx/Ty/Tz/Qw/Qx/Qy/Qz (translation + quaternion)
    - Segments: segment12, segment23, segment13
    - Angles: angle marker1/2/3/sensor1/2(deg)

    Args:
        csv_path (Path): Path to the CSV file

    Returns:
        list or bool: List of measurement dictionaries, or False if error
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        print(f"Error: CSV file not found: {csv_path}")
        return False

    try:
        measurements = _process_csv_file(csv_path)
        print(
            f"Successfully read {len(measurements)} measurements from {csv_path.name}"
        )
        return measurements
    except (OSError, csv.Error, ValueError) as e:
        print(f"Error reading CSV file {csv_path}: {e}")
        return False


def _process_csv_file(csv_path):
    """Process a CSV file and return measurements.

    Args:
        csv_path (Path): Path to the CSV file

    Returns:
        list: List of measurement dictionaries

    Raises:
        ValueError: If required columns are missing
        OSError: If file cannot be read
        csv.Error: If CSV parsing fails
    """
    # Extract experiment name from filename (without extension)
    experiment_name = csv_path.stem
    
    with open(csv_path, "r", newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile, delimiter=config.csv_delimiter)

        # Check for Position column
        csv_required_cols = [col for col in required_cols if col != 'experiment_name']
        missing_cols = [col for col in csv_required_cols if col not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        return _read_measurements_from_csv(reader, experiment_name)


def _read_measurements_from_csv(reader, experiment_name):
    """Read and parse measurements from CSV reader.

    Args:
        reader (csv.DictReader): CSV reader object
        experiment_name (str): Name of experiment (from CSV filename)
    """

    measurements = []
    for row in reader:
        try:
            # Parse measurement from row
            measurement = {}
            for col_name in required_cols:
                if col_name == 'experiment_name':
                    # Added from filename, not CSV
                    measurement[col_name] = experiment_name
                elif col_name == 'Position':
                    # Convert "In movement" to -1, otherwise parse as int
                    pos_value = row[col_name].strip()
                    if pos_value.lower() == 'in movement':
                        measurement[col_name] = -1
                    else:
                        measurement[col_name] = int(pos_value)
                else:
                    # Parse as float
                    measurement[col_name] = float(row[col_name])
            measurements.append(measurement)
        except ValueError as e:
            measure_visibility_col = next(
                col for col in reader.fieldnames if "visibility" in col.lower()
            )
            baseline_any_col = next(
                col for col in reader.fieldnames if "spheres" in col.lower()
            )
            if (
                row.get(measure_visibility_col) != "visible"
                or abs(float(row.get(baseline_any_col))) > 1e10
            ):
                continue
            measurement = {col_name: float(row[col_name]) for col_name in required_cols}
            measurements.append(measurement)
        except (ValueError, KeyError) as ve:
            print(f"Warning: Skipping row due to conversion error: {ve}")
    return measurements


def process_csv_files(csv_files):
    """Process multiple CSV files and return all measurements.

    Args:
        csv_files (list[Path]): List of Path objects or strings pointing to CSV files

    Returns:
        list: List of all measurements from all files
    """
    all_measurements = []

    for csv_file in csv_files:
        result = ingest_csv(csv_file)
        if result:
            all_measurements.extend(result)

    return all_measurements


def move_processed_csv_files(csv_files):
    """Move processed CSV files to the processed directory.

    Args:
        csv_files (list[Path]): List of Path objects or strings pointing to CSV files
    """
    processed_dir = Path(config.csv_processed_directory)
    processed_dir.mkdir(parents=True, exist_ok=True)

    for csv_file in csv_files:
        csv_path = Path(csv_file)
        if csv_path.exists():
            destination = processed_dir / csv_path.name
            # If destination exists, add a counter to make it unique
            if destination.exists():
                counter = 1
                stem = csv_path.stem
                suffix = csv_path.suffix
                while destination.exists():
                    destination = processed_dir / f"{stem}_{counter}{suffix}"
                    counter += 1

            shutil.move(str(csv_path), str(destination))
            print(f"Moved {csv_path.name} -> {destination}")
