"""Export T3 (sphere absolute position) with different filtering windows.

Exports unfiltered, window=7, and window=31 for the first experiment only.
"""
import sqlite3
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.signal import savgol_filter


def apply_savgol_filter(data, window_length):
    """Apply Savitzky-Golay filter to 7DOF pose data.
    
    Args:
        data: Nx7 array (Tx,Ty,Tz,Qw,Qx,Qy,Qz)
        window_length: Filter window size (must be odd)
        
    Returns:
        Nx7 filtered array
    """
    if window_length % 2 == 0:
        window_length += 1  # Must be odd
    
    if len(data) < window_length:
        print(f"Warning: data length {len(data)} < window {window_length}, returning unfiltered")
        return data
    
    filtered = np.zeros_like(data)
    
    # Filter translation (first 3 columns)
    for i in range(3):
        filtered[:, i] = savgol_filter(data[:, i], window_length, polyorder=2)
    
    # Filter quaternion (last 4 columns) - component-wise then renormalize
    for i in range(3, 7):
        filtered[:, i] = savgol_filter(data[:, i], window_length, polyorder=2)
    
    # Renormalize quaternions
    for i in range(len(filtered)):
        quat_norm = np.linalg.norm(filtered[i, 3:7])
        filtered[i, 3:7] /= quat_norm
    
    return filtered


def compute_t3(t1, witness):
    """Compute T3 = T1 × witness (sphere in camera frame)."""
    def quat_to_matrix(quat):
        w, x, y, z = quat
        return np.array([
            [1-2*(y**2+z**2), 2*(x*y-w*z), 2*(x*z+w*y)],
            [2*(x*y+w*z), 1-2*(x**2+z**2), 2*(y*z-w*x)],
            [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x**2+y**2)]
        ])
    
    def matrix_to_quat(R):
        trace = np.trace(R)
        if trace > 0:
            s = np.sqrt(trace + 1.0) * 2
            w = 0.25 * s
            x = (R[2,1] - R[1,2]) / s
            y = (R[0,2] - R[2,0]) / s
            z = (R[1,0] - R[0,1]) / s
        elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
            s = np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2]) * 2
            w = (R[2,1] - R[1,2]) / s
            x = 0.25 * s
            y = (R[0,1] + R[1,0]) / s
            z = (R[0,2] + R[2,0]) / s
        elif R[1,1] > R[2,2]:
            s = np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2]) * 2
            w = (R[0,2] - R[2,0]) / s
            x = (R[0,1] + R[1,0]) / s
            y = 0.25 * s
            z = (R[1,2] + R[2,1]) / s
        else:
            s = np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1]) * 2
            w = (R[1,0] - R[0,1]) / s
            x = (R[0,2] + R[2,0]) / s
            y = (R[1,2] + R[2,1]) / s
            z = 0.25 * s
        return np.array([w, x, y, z])
    
    t1_rot = quat_to_matrix(t1[3:7])
    t1_trans = t1[:3]
    witness_rot = quat_to_matrix(witness[3:7])
    witness_trans = witness[:3]
    
    t3_rot = t1_rot @ witness_rot
    t3_trans = t1_rot @ witness_trans + t1_trans
    t3_quat = matrix_to_quat(t3_rot)
    
    return np.concatenate([t3_trans, t3_quat])


def export_filtered_t3(db_path, output_csv):
    """Export T3 with different filter windows for first experiment."""
    print(f"Loading data from: {db_path}")
    
    conn = sqlite3.connect(db_path)
    
    # Get first experiment only
    query = """
        SELECT experiment_name FROM plate_tests_data 
        GROUP BY experiment_name 
        ORDER BY experiment_name 
        LIMIT 1
    """
    first_exp = pd.read_sql_query(query, conn).iloc[0]['experiment_name']
    print(f"First experiment: {first_exp}")
    
    # Load data for first experiment
    query = f"""
        SELECT * FROM plate_tests_data 
        WHERE experiment_name = '{first_exp}'
        ORDER BY rowid
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    print(f"Loaded {len(df)} rows for experiment: {first_exp}")
    
    # Extract T1 (NaviTracker pose)
    t1_list = []
    for _, row in df.iterrows():
        trans = np.array([row['raw_pos.x(mm)'], row['raw_pos.y(mm)'], row['raw_pos.z(mm)']])
        quat = np.array([row['raw_rot.Qw(rad)'], row['raw_rot.Qx(rad)'], 
                        row['raw_rot.Qy(rad)'], row['raw_rot.Qz(rad)']])
        t1_list.append(np.concatenate([trans, quat]))
    t1_array = np.array(t1_list)
    
    # Extract witness data
    witness_cols = ['4spheres-ForS6-B_05Feb25_witness_inSIZE_Tx', 
                    '4spheres-ForS6-B_05Feb25_witness_inSIZE_Ty',
                    '4spheres-ForS6-B_05Feb25_witness_inSIZE_Tz',
                    '4spheres-ForS6-B_05Feb25_witness_inSIZE_Qw',
                    '4spheres-ForS6-B_05Feb25_witness_inSIZE_Qx',
                    '4spheres-ForS6-B_05Feb25_witness_inSIZE_Qy',
                    '4spheres-ForS6-B_05Feb25_witness_inSIZE_Qz']
    witness_array = df[witness_cols].values
    
    # Compute T3 unfiltered
    print("\nComputing T3 unfiltered...")
    t3_unfiltered = np.array([compute_t3(t1_array[i], witness_array[i]) for i in range(len(df))])
    
    # Apply filters to T3
    print("Applying Savitzky-Golay filter with window=7...")
    t3_filtered_7 = apply_savgol_filter(t3_unfiltered, window_length=7)
    
    print("Applying Savitzky-Golay filter with window=31...")
    t3_filtered_31 = apply_savgol_filter(t3_unfiltered, window_length=31)
    
    # Create output dataframe
    output_df = pd.DataFrame()
    
    # Add original columns
    output_df['Position'] = df['Position']
    output_df['RMS'] = df['RMS']
    
    # Add T3 unfiltered
    output_df['T3_unfiltered_Tx'] = t3_unfiltered[:, 0]
    output_df['T3_unfiltered_Ty'] = t3_unfiltered[:, 1]
    output_df['T3_unfiltered_Tz'] = t3_unfiltered[:, 2]
    output_df['T3_unfiltered_Qw'] = t3_unfiltered[:, 3]
    output_df['T3_unfiltered_Qx'] = t3_unfiltered[:, 4]
    output_df['T3_unfiltered_Qy'] = t3_unfiltered[:, 5]
    output_df['T3_unfiltered_Qz'] = t3_unfiltered[:, 6]
    
    # Add T3 filtered window=7
    output_df['T3_filtered_w7_Tx'] = t3_filtered_7[:, 0]
    output_df['T3_filtered_w7_Ty'] = t3_filtered_7[:, 1]
    output_df['T3_filtered_w7_Tz'] = t3_filtered_7[:, 2]
    output_df['T3_filtered_w7_Qw'] = t3_filtered_7[:, 3]
    output_df['T3_filtered_w7_Qx'] = t3_filtered_7[:, 4]
    output_df['T3_filtered_w7_Qy'] = t3_filtered_7[:, 5]
    output_df['T3_filtered_w7_Qz'] = t3_filtered_7[:, 6]
    
    # Add T3 filtered window=31
    output_df['T3_filtered_w31_Tx'] = t3_filtered_31[:, 0]
    output_df['T3_filtered_w31_Ty'] = t3_filtered_31[:, 1]
    output_df['T3_filtered_w31_Tz'] = t3_filtered_31[:, 2]
    output_df['T3_filtered_w31_Qw'] = t3_filtered_31[:, 3]
    output_df['T3_filtered_w31_Qx'] = t3_filtered_31[:, 4]
    output_df['T3_filtered_w31_Qy'] = t3_filtered_31[:, 5]
    output_df['T3_filtered_w31_Qz'] = t3_filtered_31[:, 6]
    
    # Save to CSV
    print(f"\nSaving to: {output_csv}")
    output_df.to_csv(output_csv, index=False)
    print(f"Exported {len(output_df)} rows with {len(output_df.columns)} columns")
    
    # Print statistics
    print("\n" + "="*70)
    print("T3 Translation Statistics (mm)")
    print("="*70)
    for col_name, data in [
        ("Unfiltered", t3_unfiltered),
        ("Filtered w=7", t3_filtered_7),
        ("Filtered w=31", t3_filtered_31)
    ]:
        print(f"\n{col_name}:")
        print(f"  Tx: mean={np.mean(data[:, 0]):.3f}, std={np.std(data[:, 0]):.3f}")
        print(f"  Ty: mean={np.mean(data[:, 1]):.3f}, std={np.std(data[:, 1]):.3f}")
        print(f"  Tz: mean={np.mean(data[:, 2]):.3f}, std={np.std(data[:, 2]):.3f}")
    
    return output_df


if __name__ == "__main__":
    db_path = Path("D:/Tmp/RabitKillerDB/NDI_bias_correction.sqlite")
    output_path = Path("D:/Tmp/RabitKillerDB/T3_filtered_comparison.csv")
    
    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}")
        exit(1)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    df = export_filtered_t3(str(db_path), str(output_path))
    
    print("\n" + "="*70)
    print("EXPORT COMPLETE")
    print("="*70)
    print(f"CSV file: {output_path}")
