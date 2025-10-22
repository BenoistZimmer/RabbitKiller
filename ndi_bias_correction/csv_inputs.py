import csv
import shutil
from pathlib import Path
from .config import config
# Beware: this list must have the same order than the list used in db_outputs.py
input_col_names = [
    'Frame_Index',
    'Tx_NavitrackER_inCAM', 'Ty_NavitrackER_inCAM', 'Tz_NavitrackER_inCAM',
    'Rx_NavitrackER_inCAM', 'Ry_NavitrackER_inCAM', 'Rz_NavitrackER_inCAM',
    '5spheres-ForS3-05Feb25_witness_inSIZE_Tx', '5spheres-ForS3-05Feb25_witness_inSIZE_Ty', '5spheres-ForS3-05Feb25_witness_inSIZE_Tz',
    '5spheres-ForS3-05Feb25_witness_inSIZE_Rx', '5spheres-ForS3-05Feb25_witness_inSIZE_Ry', '5spheres-ForS3-05Feb25_witness_inSIZE_Rz',
    'loss'
]

def ingest_csv(csv_path):
    """Ingest a single CSV file containing NDI measurements.
    
    Expected CSV columns:
    - frame_id: Batch identifier
    - xNdi, yNdi, zNdi, RNdi, TNdi, LNdi: Field method measurements
    - xTarget, yTarget, zTarget, RTarget, TTarget, LTarget: Reference method measurements
    - loss: Error metric
    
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
        print(f"Successfully read {len(measurements)} measurements from {csv_path.name}")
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
    with open(csv_path, 'r', newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile, delimiter=config.csv_delimiter)
        
        required_cols = input_col_names
        missing_cols = [col for col in required_cols if col not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        return _read_measurements_from_csv(reader, required_cols)


def _read_measurements_from_csv(reader, required_cols):
    """Read and parse measurements from CSV reader.
    
    Args:
        reader (csv.DictReader): CSV reader object
        required_cols (list): List of required column names
        
    Returns:
        list: List of measurement dictionaries
    """
    measurements = []
    for row in reader:
        try:
            if (row.get("5spheres-ForS3-05Feb25_witnessVisibility_") != "visible" or 
                row.get("Visibility_NavitrackER") != "visible"):
                continue
            measurement = {col_name: float(row[col_name]) for col_name in required_cols}
            measurement[required_cols[0]] = int(row[required_cols[0]])  # first column is an id so an int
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
