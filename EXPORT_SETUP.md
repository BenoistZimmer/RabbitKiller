# NDI Dataset Export - Setup Instructions

## Step 1: Download and Install Miniconda

1. **Download Miniconda installer** (Python 3.13, 88.8MB):
   ```
   https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe
   ```

2. **Run the installer**:
   - Save to `D:\Tmp\Miniconda3-latest-Windows-x86_64.exe`
   - Double-click to install
   - Accept defaults
   - **Important**: Check "Add Miniconda to PATH" during installation

## Step 2: Create Conda Environment

Open **Command Prompt** or **PowerShell** and run:

```powershell
# Create new environment with Python 3.10
conda create -n ndi_env python=3.10 -y

# Activate the environment
conda activate ndi_env

# Install required packages
conda install numpy pandas -y
```

**Note**: We use Python 3.10 (not 3.13) for better PyTorch compatibility. SQLite3 is included by default.

## Step 3: Export Database to CSV

```powershell
# Navigate to project directory
cd D:\_Sources\NDI_bias_correction

# Activate environment (if not already activated)
conda activate ndi_env

# Run export script
python export_dataset_to_csv.py --db "D:\Tmp\RabitKillerDB\NDI_bias_correction.sqlite" --output "D:\Tmp\RabitKillerDB\NDI_dataset_export.csv"
```

## What Gets Exported

The CSV file contains:

### Original Database Columns
- `RMS`: Root mean square error
- `raw_pos.x/y/z(mm)`: Raw position measurements
- `raw_rot.u/v/w(rad)`: Raw rotation (Euler angles)
- `face_num`: Face number
- `marker1/2/3.x/y/z(mm)`: Marker positions
- `segment12/23/13`: Distances between markers
- `angle_marker1/2/3/sensor1/2(deg)`: Angles
- `4spheres-ForS6-B_05Feb25_witness_inSIZE_*`: Witness transform columns

### Added Computed Columns
- **T1** (NaviTracker pose):
  - `T1_Tx`, `T1_Ty`, `T1_Tz`: Translation (mm)
  - `T1_Qw`, `T1_Qx`, `T1_Qy`, `T1_Qz`: Rotation (quaternion)
  
- **T3** (Spheres in camera):
  - `T3_Tx`, `T3_Ty`, `T3_Tz`: Translation (mm)
  - `T3_Qw`, `T3_Qx`, `T3_Qy`, `T3_Qz`: Rotation (quaternion)
  
- **T2_avg** (Average relative transform per experiment):
  - `T2_avg_Tx`, `T2_avg_Ty`, `T2_avg_Tz`: Translation (mm)
  - `T2_avg_Qw`, `T2_avg_Qx`, `T2_avg_Qy`, `T2_avg_Qz`: Rotation (quaternion)
  
- **Baseline Error**:
  - `baseline_error_mm`: Geometric consistency error = ||T1 × T2_avg - T3||

## Expected Output

The script will print:
```
Loading data from: D:\Tmp\RabitKillerDB\NDI_bias_correction.sqlite
Loaded XXXX rows from database
Experiments: X

Converting raw pose Euler angles to quaternions...

Computing T2_avg per experiment...
  experiment1: T2_avg = [...]
  experiment2: T2_avg = [...]
  ...

Computing baseline errors...

Baseline error statistics:
  Mean: X.XXXmm
  Median (p50): X.XXXmm
  p95: X.XXXmm
  p99: X.XXXmm
  Max: X.XXXmm

Saving to: D:\Tmp\RabitKillerDB\NDI_dataset_export.csv
Exported XXXX rows to CSV
```

## Important Notes

- **No filtering applied**: Export uses raw, unfiltered data
- **T2_avg computation**: Uses SVD optimization to minimize ||T1 × T2_avg - T3||
- **Baseline error**: Shows current geometric consistency (no neural network correction)
- **Quaternion format**: [w, x, y, z] (scalar first)
- **Expected baseline**: Should be ~2-3mm p95 based on expert knowledge

## Troubleshooting

### "conda: command not found"
- Reinstall Miniconda and check "Add to PATH" option
- Or add manually: `C:\Users\<YourUsername>\miniconda3\Scripts` to PATH

### "No module named 'numpy'"
- Make sure environment is activated: `conda activate ndi_env`
- Reinstall: `conda install numpy pandas -y`

### "Database not found"
- Verify path: `D:\Tmp\RabitKillerDB\NDI_bias_correction.sqlite`
- Check if file exists in correct location

## Next Steps

After export, the CSV can be:
1. Opened in Excel for expert review
2. Loaded in Python with: `pd.read_csv('NDI_dataset_export.csv')`
3. Analyzed for noise patterns, outliers, baseline statistics
