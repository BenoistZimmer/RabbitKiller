# External Validation Action

## Purpose

Apply a trained bias correction model to **external CSV data** (not from the training database) and output corrected NaviTracker poses as additional columns.

This provides **independent validation** that corrections are significant using:
- ✅ External data collection (not used in training)
- ✅ External tools for analysis (user's choice)
- ✅ External loss computation/metrics (independent verification)

## Usage

### Basic Command
```bash
python -m ndi_bias_correction.action_external_validate \
    --model models/best_model_epoch_100.pt \
    --csv validation_data/external_measurements.csv \
    --output validation_data/corrected_measurements.csv
```

### Arguments
- `--model`: Path to trained model file (.pt)
- `--csv`: Path to input CSV file with measurements
- `--output`: Path to output CSV file with corrected poses
- `--device`: Optional, 'cpu' or 'cuda' (default: from config)

## Input CSV Requirements

The CSV must contain all columns required for model input:

### Required Columns (Network Inputs)
1. **Basic measurements:**
   - `RMS`
   - `raw_pos.x(mm)`, `raw_pos.y(mm)`, `raw_pos.z(mm)`
   - `raw_rot.Qw(rad)`, `raw_rot.Qx(rad)`, `raw_rot.Qy(rad)`, `raw_rot.Qz(rad)`

2. **Face identifier:**
   - `face_num` (1, 2, or 3)

3. **Marker positions (face-dependent):**
   - `marker1.x(mm)`, `marker1.y(mm)`, `marker1.z(mm)`
   - `marker2.x(mm)`, `marker2.y(mm)`, `marker2.z(mm)`
   - `marker3.x(mm)`, `marker3.y(mm)`, `marker3.z(mm)`

4. **Geometric features (face-dependent):**
   - `segment12`, `segment23`, `segment13`
   - `angle marker1/sensor1(deg)`, `angle marker2/sensor1(deg)`, `angle marker3/sensor1(deg)`
   - `angle marker1/sensor2(deg)`, `angle marker2/sensor2(deg)`, `angle marker3/sensor2(deg)`

### Optional Columns
- Any other columns (e.g., ground truth, timestamps) will be preserved in output
- Witness transform columns (T2) are NOT required for external validation

## Output CSV Format

The output CSV contains **all original columns** plus the following additions:

### Corrected Pose Columns
- `corrected_pos.x(mm)` - Corrected X position
- `corrected_pos.y(mm)` - Corrected Y position
- `corrected_pos.z(mm)` - Corrected Z position
- `corrected_rot.Qw(rad)` - Corrected quaternion W
- `corrected_rot.Qx(rad)` - Corrected quaternion X
- `corrected_rot.Qy(rad)` - Corrected quaternion Y
- `corrected_rot.Qz(rad)` - Corrected quaternion Z

### Correction Delta Columns (for analysis)
- `correction_delta.x(mm)` - Translation correction X
- `correction_delta.y(mm)` - Translation correction Y
- `correction_delta.z(mm)` - Translation correction Z
- `correction_delta.Qw(rad)` - Quaternion correction W
- `correction_delta.Qx(rad)` - Quaternion correction X
- `correction_delta.Qy(rad)` - Quaternion correction Y
- `correction_delta.Qz(rad)` - Quaternion correction Z

## Workflow

### 1. Data Preparation
Collect external measurements using NDI sensor:
```bash
# Use your C++ data collection tool
./ndi_collector --output validation_measurements.csv
```

### 2. Apply Model
```bash
python -m ndi_bias_correction.action_external_validate \
    --model models/best_model.pt \
    --csv validation_measurements.csv \
    --output validation_corrected.csv
```

### 3. External Analysis
Use your preferred tools to compute metrics:

**Example with Python/NumPy:**
```python
import pandas as pd
import numpy as np

df = pd.read_csv("validation_corrected.csv", delimiter=";")

# Compare raw vs corrected error (requires ground truth)
raw_error = compute_error(df, "raw_pos", "raw_rot", ground_truth)
corrected_error = compute_error(df, "corrected_pos", "corrected_rot", ground_truth)

print(f"Raw error:       {np.mean(raw_error):.3f} mm")
print(f"Corrected error: {np.mean(corrected_error):.3f} mm")
print(f"Improvement:     {(1 - corrected_error/raw_error).mean()*100:.1f}%")
```

**Example with MATLAB:**
```matlab
data = readtable('validation_corrected.csv', 'Delimiter', ';');

raw_error = compute_ndi_error(data, 'raw');
corrected_error = compute_ndi_error(data, 'corrected');

fprintf('Raw error:       %.3f mm\n', mean(raw_error));
fprintf('Corrected error: %.3f mm\n', mean(corrected_error));
```

## Output Statistics

The action automatically prints correction statistics:

```
Correction statistics:
  Translation correction norm:
    Mean: 2.345 mm
    Std:  1.234 mm
    Min:  0.123 mm
    Max:  8.901 mm
    Median: 2.100 mm
    95th percentile: 4.567 mm
  Quaternion correction norm:
    Mean: 0.0123
    Std:  0.0067
    Min:  0.0001
    Max:  0.0456
```

## Implementation Details

### Input Feature Preparation
The action replicates the exact input preparation from `dataset.py`:
1. Selects columns with `is_network_input=True`
2. Expands face-dependent columns with one-hot face masks
3. Concatenates in the same order as training

### Correction Application
```python
corrected_pose = raw_pose + correction
corrected_quaternion = normalize(corrected_pose.quaternion)
```

Simple additive correction for translation, with quaternion normalization.

### Device Support
- Automatically uses GPU if available and configured
- Falls back to CPU if needed
- No model retraining - pure inference

## Validation Best Practices

### 1. Use Truly External Data
- Don't use CSV files that were fed to the training database
- Collect new measurements specifically for validation
- Use different experimental conditions if possible

### 2. Independent Ground Truth
- Use a separate reference system (e.g., optical tracking, CMM)
- Don't rely on the witness transform from training
- Compute error independently

### 3. Statistical Significance
- Collect enough samples (>100 recommended)
- Use proper statistical tests (t-test, Wilcoxon)
- Report confidence intervals

### 4. Multiple Metrics
- Mean error (average performance)
- 95th percentile (worst-case guarantee)
- Standard deviation (consistency)
- Maximum error (outlier detection)

## Dependencies

Required Python packages:
- `torch` (already required for training)
- `numpy` (already required for training)
- `pandas` (for CSV I/O)

Install pandas if needed:
```bash
conda activate ndi_env
pip install pandas
```

## Error Handling

The action validates:
- ✅ Model file exists
- ✅ CSV file exists
- ✅ All required columns present
- ✅ Input size matches model expectations
- ✅ Face numbers are valid (1-3)

Errors are reported clearly with missing column lists.

## Example Output

```
================================================================================
EXTERNAL VALIDATION - Bias Correction Model
================================================================================
Model: models/best_model_epoch_100.pt
Input CSV: validation_data/external_measurements.csv
Output CSV: validation_data/corrected_measurements.csv
Device: cuda

Loading model...
Model loaded from models/best_model_epoch_100.pt
  Last completed epoch: 100
  Best validation loss: 0.4523mm

BiasCorrection Network Architecture:
  Input size: 75
  Hidden layers: 4
  Neurons per layer: 512
  Output size: 7
  Total parameters: 1,069,575

Loading CSV data...
Loaded 2500 samples from CSV
Columns found: 45

Preparing input features...
Input tensor shape: torch.Size([2500, 75])
Expected input size: 75

Applying bias correction...
Correction output shape: torch.Size([2500, 7])

Saving corrected data...
Saved corrected data to: validation_data/corrected_measurements.csv
Total samples: 2500

Correction statistics:
  Translation correction norm:
    Mean: 2.345 mm
    Std:  1.234 mm
    Min:  0.123 mm
    Max:  8.901 mm
    Median: 2.100 mm
    95th percentile: 4.567 mm
  Quaternion correction norm:
    Mean: 0.0123
    Std:  0.0067
    Min:  0.0001
    Max:  0.0456

================================================================================
External validation complete!
================================================================================

Next steps:
1. Use external tools to compute error metrics on corrected poses
2. Compare raw vs corrected error using independent ground truth
3. Validate that corrections are statistically significant
```

## Integration with External Tools

The output CSV can be directly imported into:
- **MATLAB** - Standard table reading
- **Python** - pandas, numpy
- **R** - read.csv
- **Excel** - Direct import
- **Custom C++** - Standard CSV parsing

The semicolon delimiter (`;`) is configurable in `config.py`.
