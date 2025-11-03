import csv
import shutil
from pathlib import Path
from .config import config

# Beware: this list must have the same order than the list used in db_outputs.py
input_col_names = [
    "Timestamp",
    "RMS",
    "Visibility",
    "raw_pos.x(mm)",
    "raw_pos.y(mm)",
    "raw_pos.z(mm)",
    "raw_rot.u(rad)",
    "raw_rot.v(rad)",
    "raw_rot.w(rad)",
    "face_num",
    "marker1.x(mm)",
    "marker1.y(mm)",
    "marker1.z(mm)",
    "marker2.x(mm)",
    "marker2.y(mm)",
    "marker2.z(mm)",
    "marker3.x(mm)",
    "marker3.y(mm)",
    "marker3.z(mm)",
    "5spheres-ForS3-05Feb25_witness_inSIZE_Tx",
    "5spheres-ForS3-05Feb25_witness_inSIZE_Ty",
    "5spheres-ForS3-05Feb25_witness_inSIZE_Tz",
    "5spheres-ForS3-05Feb25_witness_inSIZE_Qw",
    "5spheres-ForS3-05Feb25_witness_inSIZE_Qx",
    "5spheres-ForS3-05Feb25_witness_inSIZE_Qy",
    "5spheres-ForS3-05Feb25_witness_inSIZE_Qz",
    "segment12",
    "segment23",
    "segment13",
    "angle marker1/sensor1(deg)",
    "angle marker2/sensor1(deg)",
    "angle marker3/sensor1(deg)",
    "angle marker1/sensor2(deg)",
    "angle marker2/sensor2(deg)",
    "angle marker3/sensor2(deg)",
]
required_cols = [
    col
    for col in input_col_names
    if "visibility" not in col.lower() and "timestamp" not in col.lower()
]


def ingest_csv(csv_path):
    """Ingest a single CSV file containing NDI measurements.

    Expected CSV columns are defined in input_col_names:
    - Timestamp, RMS, Visibility
    - Raw position: raw_pos.x/y/z(mm)
    - Raw rotation: raw_rot.u/v/w(rad)
    - Face number: face_num
    - Marker positions: marker1/2/3.x/y/z(mm)
    - Witness transform: 5spheres-ForS3-05Feb25_witness_inSIZE_Tx/Ty/Tz/Qw/Qx/Qy/Qz (translation + quaternion)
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
    with open(csv_path, "r", newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile, delimiter=config.csv_delimiter)

        missing_cols = [col for col in required_cols if col not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        return _read_measurements_from_csv(reader)


def _read_measurements_from_csv(reader):
    """Read and parse measurements from CSV reader.

    Args:
        reader (csv.DictReader): CSV reader object
    """

    measurements = []
    for row in reader:
        try:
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
