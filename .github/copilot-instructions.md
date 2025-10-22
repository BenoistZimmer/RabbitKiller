# NDI Bias Correction - AI Agent Instructions

## Project Overview
This project trains a neural network to correct bias in NDI Vega Polaris position sensor measurements. 

**Data Pipeline**: C++ module generates CSV files → Python ingests CSVs → SQLite database → Neural network training

**Data Source**: The NDI Vega Polaris sensor captures each measurement using two methods simultaneously:
1. **Field method** (xNdi, yNdi, zNdi, RNdi, TNdi, LNdi): Standard tracking used in production but less accurate
2. **Reference method** (xTarget, yTarget, zTarget, RTarget, TTarget, LTarget): More robust ground truth, only usable in controlled environments

The goal is to train a model that corrects field measurements to match reference accuracy.

## Architecture

### Core Components
- **`storage.py`**: SQLite-based data persistence for training data
  - Schema: `plate_tests_data` table with 6DOF coordinates (x,y,z,R,T,L) for both field and reference measurements
  - Each record includes a `loss` metric quantifying measurement error
  - Database located at: `NDI_bias_correction.sqlite` (custom connection string: `some_remote_protocol://{name}`)
  
- **`__init__.py`**: Configuration and initialization (IN PROGRESS - currently contains template code from cglearn project)
  - Being adapted from cglearn project - cglearn references will be removed
  - Will handle config parsing, torch/numpy initialization for neural network training
  
- **`__main__.py`**: Entry point for CSV ingestion and training workflows (IN PROGRESS)
  - Primary action: "feed" - ingest CSV files into database
  - Future actions: train, evaluate, export model

## Data Model

### Database Schema (`plate_tests_data`)
```sql
frame_id INTEGER       -- Batch identifier for grouping related measurements
xNdi, yNdi, zNdi      -- Field method position (mm)
RNdi, TNdi, LNdi      -- Field method rotation (degrees)
xTarget, yTarget, zTarget  -- Reference method position (mm)
RTarget, TTarget, LTarget  -- Reference method rotation (degrees)
loss REAL             -- Error metric between field and reference
```

## Code Patterns & Conventions

### Data Serialization (from cglearn template)
- Complex objects: `zlib.compress(pickle.dumps(data))` for storage, `pickle.loads(zlib.decompress(data))` for retrieval
- Database operations: Always use context managers (`with self.cnx:`) for transaction safety

### Configuration System (adapted from cglearn)
- Uses `types.SimpleNamespace()` for config object
- Parse from command-line args and environment variables
- Neural network settings: device (cpu/cuda), torch dtype, buffer sizes

## Development Status & Next Steps

**Current State**: Early development, adapting cglearn template code
1. ✅ Database schema defined in `storage.py`
2. 🔄 Remove cglearn-specific code (game logic, player agents, game modules)
3. ⏳ Implement CSV parsing and ingestion in `__main__.py`
4. ⏳ Complete `Storage.add()` for inserting CSV data
5. ⏳ Adapt `Storage.sample()` for batch retrieval during training
6. ⏳ Create neural network training module

**CSV Ingestion**: Expect CSV files from C++ module with columns matching the database schema (xNdi, yNdi, zNdi, RNdi, TNdi, LNdi, xTarget, yTarget, zTarget, RTarget, TTarget, LTarget, loss)

**Dependencies**: Inferred from code - `sqlite3`, `pickle`, `zlib`, `datetime` (stdlib), likely `torch`, `numpy` for training
