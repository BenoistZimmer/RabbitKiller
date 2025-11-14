# NDI Bias Correction

Neural network training pipeline for correcting bias in NDI Vega Polaris position sensor measurements.

## Overview

The NDI Vega Polaris position sensor tracks two rigidly-attached targets:
- **NaviTracker (size3)**: 3-marker target, field-usable but tracking is biased
- **5-spheres**: 5-marker reference target, accurate tracking but not field-deployable

This project trains a neural network to correct bias in NaviTracker measurements by learning to maintain consistent geometric relationships with the 5-spheres reference. Measurements are ingested from CSV files into a SQLite database for training.

## Project Structure

```
NDI_bias_correction/
├── __init__.py                 # Package initialization (triggers backend registration)
├── __main__.py                 # Entry point and CLI
├── storage_interface.py        # Abstract storage interface
├── storage.py                  # Factory + registry + column definitions
├── storage_sqlite.py           # SQLite implementation (auto-registers)
├── csv_inputs.py               # CSV file parsing and ingestion
├── dataset.py                  # PyTorch dataset loader
├── model.py                    # Neural network definition
├── loss.py                     # Loss function (RigidTransformConsistencyLoss)
├── geometrics.py               # Quaternion operations and transforms
├── action_feed.py              # CSV ingestion workflow
├── action_train.py             # Training workflow
├── data/
│   └── input/                  # CSV files from C++ measurement module
└── NDI_bias_correction.sqlite  # Training data database
```

## Data Pipeline

```
C++ Module → CSV Files → Python Ingestion → SQLite Database → Neural Network Training
```

## CSV Format

Input CSV files contain 44 columns defined in `storage.py`:

**Key columns**:
- **RMS**: Root mean square error
- **Raw measurements**: raw_pos.x/y/z (mm), raw_rot.u/v/w (rad), face_num
- **Marker positions**: marker1/2/3.x/y/z (mm) - 3D coordinates of NaviTracker markers
- **T2 witness transform**: 4spheres-ForS6-B_05Feb25_witness_inSIZE_Tx/Ty/Tz/Qw/Qx/Qy/Qz - rigid transform between targets
- **Geometric features**: segment12/23/13 - distances between markers
- **Angles**: angle marker1/2/3/sensor1/2 (deg) - visibility/orientation features

**Note**: Rotations use quaternions [w,x,y,z] to avoid gimbal lock and provide smooth gradients for neural network training

## Usage

### Feed CSV Data into Database

```powershell
# Use default pattern (*Plate Test Result*.csv)
python -m __main__ feed

# Use custom pattern (e.g., xxx0.csv, xxx1.csv, xxx2.csv)
python -m __main__ feed --csv-pattern "xxx*.csv"

# Feed specific file(s)
python -m __main__ feed --csv-files path/to/file.csv
```

### Configuration

Edit `config.py` to customize:
- `database_path`: SQLite database location
- `csv_directory`: Input CSV directory
- `csv_files`: List of CSV files to process

## Storage Architecture

Uses an **abstract factory pattern** with self-registration:

1. **`storage.py`**: Defines `StorageInterface` ABC + factory function `create_storage()` + registry
2. **`storage_sqlite.py`**: Implements SQLite backend, auto-registers on import
3. **`__init__.py`**: Imports `storage_sqlite` to trigger registration

**Database Schema (`plate_tests_data` table)**:
- Contains 42 columns (all `input_col_names` except Timestamp and Visibility)
- Primary key: `pk INTEGER PRIMARY KEY AUTOINCREMENT`
- Uses quaternions for rotations (Qw, Qx, Qy, Qz columns)
- SQLite database location: `NDI_bias_correction.sqlite`

## Development

### Debugging

Use VS Code's Run and Debug panel with the provided configurations:
- **NDI: Feed (Default Pattern)**: Debug with default CSV pattern
- **NDI: Feed (Custom Pattern)**: Debug with custom pattern
- **NDI: Feed (Specific File)**: Debug with specific file

### Training

Training is implemented via `action_train.py`. The neural network:
- Outputs 7DOF (3 translation + 4 normalized quaternion)
- Uses `RigidTransformConsistencyLoss` to maintain geometric consistency
- Leverages quaternion averaging via eigenvalue decomposition

## Dependencies

- **Core**: `torch` (neural network), `pathlib` (stdlib)
- **Storage**: `sqlite3` (only imported in `storage_sqlite.py`)
- **Data**: Standard library for CSV parsing and file operations

**Note**: `StorageInterface` is defined in `storage.py` - only `storage_sqlite.py` directly imports `sqlite3`

## License

[Add your license information here]
