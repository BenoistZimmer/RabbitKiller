# NDI Bias Correction

Neural network training pipeline for correcting bias in NDI Vega Polaris position sensor measurements.

## Overview

The NDI Vega Polaris sensor captures 6DOF (position and rotation) measurements using two methods:
- **Field method**: Standard tracking used in production (less accurate)
- **Reference method**: More robust ground truth (only usable in controlled environments)

This project ingests measurement data from CSV files into a SQLite database to train a neural network that corrects field measurements to match reference accuracy.

## Project Structure

```
NDI_bias_correction/
├── __init__.py          # Module initialization and utilities
├── __main__.py          # Entry point and CLI
├── config.py            # Configuration settings
├── csv_inputs.py        # CSV file parsing and ingestion
├── db_outputs.py        # Database storage operations
├── data/
│   └── input/           # CSV files from C++ measurement module
└── NDI_bias_correction.sqlite  # Training data database
```

## Data Pipeline

```
C++ Module → CSV Files → Python Ingestion → SQLite Database → Neural Network Training
```

## CSV Format

Expected columns in input CSV files:

| Column | Type | Description |
|--------|------|-------------|
| `frame_id` | int | Batch identifier for grouping measurements |
| `xNdi`, `yNdi`, `zNdi` | float | Field method position (mm) |
| `RNdi`, `TNdi`, `LNdi` | float | Field method rotation (degrees) |
| `xTarget`, `yTarget`, `zTarget` | float | Reference method position (mm) |
| `RTarget`, `TTarget`, `LTarget` | float | Reference method rotation (degrees) |
| `loss` | float | Error metric between field and reference |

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

## Database Schema

**Table: `plate_tests_data`**

```sql
CREATE TABLE plate_tests_data (
    pk INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id INTEGER,
    xNdi REAL, yNdi REAL, zNdi REAL,
    RNdi REAL, TNdi REAL, LNdi REAL,
    xTarget REAL, yTarget REAL, zTarget REAL,
    RTarget REAL, TTarget REAL, LTarget REAL,
    loss REAL
)
```

## Development

### Debugging

Use VS Code's Run and Debug panel with the provided configurations:
- **NDI: Feed (Default Pattern)**: Debug with default CSV pattern
- **NDI: Feed (Custom Pattern)**: Debug with custom pattern
- **NDI: Feed (Specific File)**: Debug with specific file

### Future Actions

- `train`: Train neural network on stored measurements
- `evaluate`: Evaluate model performance
- `export`: Export trained model for deployment

## Dependencies

Current implementation uses Python standard library only:
- `sqlite3`: Database operations
- `csv`: CSV file parsing
- `pathlib`: File path handling
- `argparse`: Command-line interface

Future training module will require:
- `torch`: Neural network framework
- `numpy`: Numerical operations

## License

[Add your license information here]
