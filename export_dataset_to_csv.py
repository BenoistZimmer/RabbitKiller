"""Export complete dataset from SQLite database to CSV for expert review.

This script:
1. Loads all data from the database (visibility already filtered during CSV import)
2. Computes T3 = T1 × witness_data for each sample
3. Filters out samples where filtered T3 differs from unfiltered by ≥ threshold
4. Computes T2_avg per experiment using SVD optimization
5. Exports everything to CSV: raw data + computed metrics
"""
import sqlite3
import pandas as pd
import numpy as np
from pathlib import Path
import argparse
from scipy.signal import savgol_filter

# Filter configuration (matches config.py)
SAVGOL_WINDOW_SIZE = 7
SAVGOL_POLYORDER = 2
FILTER_DISCONTINUITY_THRESHOLD_MM = 2.0


def apply_savgol_filter_to_poses(data, window_length, polyorder):
    """Apply Savitzky-Golay filter to 7DOF pose data.
    
    Args:
        data: Nx7 array (Tx,Ty,Tz,Qw,Qx,Qy,Qz)
        window_length: Filter window size (must be odd)
        polyorder: Polynomial order
        
    Returns:
        Nx7 filtered array
    """
    if window_length % 2 == 0:
        window_length += 1  # Must be odd
    
    if len(data) < window_length:
        return data  # Can't filter, return unfiltered
    
    filtered = np.zeros_like(data)
    
    # Filter translation (first 3 columns)
    for i in range(3):
        filtered[:, i] = savgol_filter(data[:, i], window_length, polyorder)
    
    # Filter quaternion (last 4 columns) - component-wise then renormalize
    for i in range(3, 7):
        filtered[:, i] = savgol_filter(data[:, i], window_length, polyorder)
    
    # Renormalize quaternions
    for i in range(len(filtered)):
        quat_norm = np.linalg.norm(filtered[i, 3:7])
        if quat_norm > 0:
            filtered[i, 3:7] /= quat_norm
    
    return filtered


def compute_t2_avg_svd(t1_data, t3_data):
    """Compute T2_avg that minimizes ||T1 × T2 - T3|| using SVD.
    
    Args:
        t1_data: Nx7 array (Tx,Ty,Tz,Qw,Qx,Qy,Qz) - NaviTracker poses in camera frame
        t3_data: Nx7 array (Tx,Ty,Tz,Qw,Qx,Qy,Qz) - Sphere absolute poses in camera frame
        
    Returns:
        7-element array: T2_avg (Tx,Ty,Tz,Qw,Qx,Qy,Qz) - Optimal relative transform
    """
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
    
    # Compute T2 = T1^{-1} × T3 for each sample
    n = len(t1_data)
    t2_samples = []
    
    for i in range(n):
        t1_rot = quat_to_matrix(t1_data[i, 3:7])
        t1_trans = t1_data[i, :3]
        t3_rot = quat_to_matrix(t3_data[i, 3:7])
        t3_trans = t3_data[i, :3]
        
        # T1^{-1}
        t1_rot_inv = t1_rot.T
        t1_trans_inv = -t1_rot_inv @ t1_trans
        
        # T2 = T1^{-1} × T3
        t2_rot = t1_rot_inv @ t3_rot
        t2_trans = t1_rot_inv @ t3_trans + t1_trans_inv
        t2_quat = matrix_to_quat(t2_rot)
        
        t2_samples.append(np.concatenate([t2_trans, t2_quat]))
    
    t2_samples = np.array(t2_samples)
    
    # Average translation
    t2_avg_trans = np.mean(t2_samples[:, :3], axis=0)
    
    # Average quaternion using Markley's method
    quats = t2_samples[:, 3:7]
    M = np.zeros((4, 4))
    for q in quats:
        M += np.outer(q, q)
    M /= len(quats)
    
    eigenvalues, eigenvectors = np.linalg.eigh(M)
    t2_avg_quat = eigenvectors[:, -1]
    
    if t2_avg_quat[0] < 0:
        t2_avg_quat = -t2_avg_quat
    
    return np.concatenate([t2_avg_trans, t2_avg_quat])


def export_database_to_csv(db_path, output_csv):
    """Export complete dataset to CSV."""
    print(f"Loading data from: {db_path}")
    
    # Connect to database
    conn = sqlite3.connect(db_path)
    
    # Load all data
    query = "SELECT * FROM plate_tests_data ORDER BY experiment_name, rowid"
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    print(f"Loaded {len(df)} rows from database")
    print(f"Experiments: {df['experiment_name'].nunique()}")
    
    # Get T1 (raw NaviTracker pose) and T3 (spheres in camera)
    # Database has raw pose columns: raw_pos.x/y/z, raw_rot.Qw/Qx/Qy/Qz (already quaternions!)
    # And witness columns: 4spheres-ForS6-B_05Feb25_witness_inSIZE_Tx/Ty/Tz/Qw/Qx/Qy/Qz
    
    # Build T1 from raw pose (already in quaternion format)
    print("\nExtracting T1 (NaviTracker pose) from database...")
    
    t1_list = []
    for _, row in df.iterrows():
        trans = np.array([row['raw_pos.x(mm)'], row['raw_pos.y(mm)'], row['raw_pos.z(mm)']])
        quat = np.array([row['raw_rot.Qw(rad)'], row['raw_rot.Qx(rad)'], 
                        row['raw_rot.Qy(rad)'], row['raw_rot.Qz(rad)']])
        t1_list.append(np.concatenate([trans, quat]))
    
    t1_array = np.array(t1_list)  # Nx7
    
    # Add T1 columns to dataframe
    df['T1_Tx'] = t1_array[:, 0]
    df['T1_Ty'] = t1_array[:, 1]
    df['T1_Tz'] = t1_array[:, 2]
    df['T1_Qw'] = t1_array[:, 3]
    df['T1_Qx'] = t1_array[:, 4]
    df['T1_Qy'] = t1_array[:, 5]
    df['T1_Qz'] = t1_array[:, 6]
    
    # Get witness data from database
    witness_cols = ['4spheres-ForS6-B_05Feb25_witness_inSIZE_Tx', 
                    '4spheres-ForS6-B_05Feb25_witness_inSIZE_Ty',
                    '4spheres-ForS6-B_05Feb25_witness_inSIZE_Tz',
                    '4spheres-ForS6-B_05Feb25_witness_inSIZE_Qw',
                    '4spheres-ForS6-B_05Feb25_witness_inSIZE_Qx',
                    '4spheres-ForS6-B_05Feb25_witness_inSIZE_Qy',
                    '4spheres-ForS6-B_05Feb25_witness_inSIZE_Qz']
    
    witness_array = df[witness_cols].values  # Nx7
    
    # Compute T3 = T1 × witness_data for each sample
    print("\nComputing T3 (sphere absolute positions)...")
    def compute_t3(t1, witness):
        """Compute T3 = T1 × witness_data (sphere in camera frame)."""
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
        t2_rot = quat_to_matrix(witness[3:7])
        t2_trans = witness[:3]
        
        t3_rot = t1_rot @ t2_rot
        t3_trans = t1_rot @ t2_trans + t1_trans
        t3_quat = matrix_to_quat(t3_rot)
        
        return np.concatenate([t3_trans, t3_quat])
    
    t3_array = np.array([compute_t3(t1_array[i], witness_array[i]) for i in range(len(df))])
    
    # Add T3 columns
    df['T3_Tx'] = t3_array[:, 0]
    df['T3_Ty'] = t3_array[:, 1]
    df['T3_Tz'] = t3_array[:, 2]
    df['T3_Qw'] = t3_array[:, 3]
    df['T3_Qx'] = t3_array[:, 4]
    df['T3_Qy'] = t3_array[:, 5]
    df['T3_Qz'] = t3_array[:, 6]
    
    # Apply discontinuity filtering for both T1 and T3
    print(f"\nApplying discontinuity filter (threshold={FILTER_DISCONTINUITY_THRESHOLD_MM}mm)...")
    initial_count = len(df)
    print(f"Initial samples: {initial_count}")
    
    # Process per experiment to apply filtering
    experiments = df['experiment_name'].unique()
    valid_mask = np.zeros(len(df), dtype=bool)
    
    t1_filtered_count = 0
    t3_filtered_count = 0
    
    for exp_name in experiments:
        exp_mask = df['experiment_name'] == exp_name
        exp_indices = np.where(exp_mask)[0]
        exp_t1 = t1_array[exp_mask]
        exp_t3 = t3_array[exp_mask]
        
        # Apply filter to T1 (NaviTracker)
        exp_t1_filtered = apply_savgol_filter_to_poses(exp_t1, SAVGOL_WINDOW_SIZE, SAVGOL_POLYORDER)
        t1_trans_diff = np.linalg.norm(exp_t1_filtered[:, :3] - exp_t1[:, :3], axis=1)
        t1_valid = t1_trans_diff < FILTER_DISCONTINUITY_THRESHOLD_MM
        
        # Apply filter to T3 (Spheres)
        exp_t3_filtered = apply_savgol_filter_to_poses(exp_t3, SAVGOL_WINDOW_SIZE, SAVGOL_POLYORDER)
        t3_trans_diff = np.linalg.norm(exp_t3_filtered[:, :3] - exp_t3[:, :3], axis=1)
        t3_valid = t3_trans_diff < FILTER_DISCONTINUITY_THRESHOLD_MM
        
        # Mark valid samples (both T1 and T3 must be valid)
        exp_valid = t1_valid & t3_valid
        valid_mask[exp_indices] = exp_valid
        
        t1_removed = np.sum(~t1_valid)
        t3_removed = np.sum(~t3_valid)
        total_removed = np.sum(~exp_valid)
        
        t1_filtered_count += t1_removed
        t3_filtered_count += t3_removed
        
        if total_removed > 0:
            print(f"  {exp_name}: removed {total_removed}/{len(exp_t3)} samples ({100*total_removed/len(exp_t3):.1f}%) - T1: {t1_removed}, T3: {t3_removed}")
    
    # Apply filter
    total_removed = np.sum(~valid_mask)
    df = df[valid_mask].reset_index(drop=True)
    t1_array = t1_array[valid_mask]
    witness_array = witness_array[valid_mask]
    t3_array = t3_array[valid_mask]
    
    print(f"\n{'='*70}")
    print(f"DISCONTINUITY FILTER SUMMARY")
    print(f"{'='*70}")
    print(f"T1 (NaviTracker) discontinuities: {t1_filtered_count} samples")
    print(f"T3 (Spheres) discontinuities: {t3_filtered_count} samples")
    print(f"Total removed: {total_removed} samples ({100*total_removed/initial_count:.2f}%)")
    print(f"Retained: {len(df)} samples ({100*len(df)/initial_count:.2f}%)")
    print(f"{'='*70}")
    
    # Compute T2_avg per experiment
    print("\nComputing T2_avg per experiment...")
    experiments = df['experiment_name'].unique()
    t2_avg_dict = {}
    
    for exp_name in experiments:
        exp_mask = df['experiment_name'] == exp_name
        exp_t1 = t1_array[exp_mask]
        exp_t3 = t3_array[exp_mask]
        
        t2_avg = compute_t2_avg_svd(exp_t1, exp_t3)
        
        # Validate T2_avg translation norm
        t2_avg_trans_norm = np.linalg.norm(t2_avg[:3])
        assert t2_avg_trans_norm <= 500.0, \
            f"T2_avg translation norm {t2_avg_trans_norm:.3f}mm exceeds 500mm for experiment {exp_name}"
        
        t2_avg_dict[exp_name] = t2_avg
        print(f"  {exp_name}: T2_avg = {t2_avg} (trans_norm={t2_avg_trans_norm:.3f}mm)")
    
    # Add T2_avg columns
    df['T2_avg_Tx'] = df['experiment_name'].map(lambda e: t2_avg_dict[e][0])
    df['T2_avg_Ty'] = df['experiment_name'].map(lambda e: t2_avg_dict[e][1])
    df['T2_avg_Tz'] = df['experiment_name'].map(lambda e: t2_avg_dict[e][2])
    df['T2_avg_Qw'] = df['experiment_name'].map(lambda e: t2_avg_dict[e][3])
    df['T2_avg_Qx'] = df['experiment_name'].map(lambda e: t2_avg_dict[e][4])
    df['T2_avg_Qy'] = df['experiment_name'].map(lambda e: t2_avg_dict[e][5])
    df['T2_avg_Qz'] = df['experiment_name'].map(lambda e: t2_avg_dict[e][6])
    
    # Compute baseline error: ||T1 × T2_avg - T3||
    print("\nComputing baseline errors and witness points...")
    def compute_baseline_error_and_points(t1, t2_avg, t3):
        """Compute geometric consistency error and witness points p1, p2."""
        # p1 = T1 × T2_avg (predicted sphere position using average T2)
        # Since witness point is [0,0,0], we just compute T1 × T2_avg translation
        t3_predicted = compute_t3(t1, t2_avg)
        p1 = t3_predicted[:3]  # Translation of predicted sphere position
        
        # p2 = T3 (measured sphere position)
        p2 = t3[:3]  # Translation of measured sphere position
        
        # Error
        error = np.linalg.norm(p1 - p2)
        
        return error, p1, p2
    
    errors = []
    p1_list = []
    p2_list = []
    
    for i in range(len(df)):
        exp_name = df.iloc[i]['experiment_name']
        t1 = t1_array[i]
        t2_avg = t2_avg_dict[exp_name]
        t3 = t3_array[i]
        error, p1, p2 = compute_baseline_error_and_points(t1, t2_avg, t3)
        errors.append(error)
        p1_list.append(p1)
        p2_list.append(p2)
    
    df['baseline_error_mm'] = errors
    
    # Add witness points p1 and p2
    p1_array = np.array(p1_list)
    p2_array = np.array(p2_list)
    
    df['p1_x'] = p1_array[:, 0]
    df['p1_y'] = p1_array[:, 1]
    df['p1_z'] = p1_array[:, 2]
    
    df['p2_x'] = p2_array[:, 0]
    df['p2_y'] = p2_array[:, 1]
    df['p2_z'] = p2_array[:, 2]
    
    # Summary statistics
    print(f"\nBaseline error statistics:")
    print(f"  Mean: {np.mean(errors):.3f}mm")
    print(f"  Median (p50): {np.median(errors):.3f}mm")
    print(f"  p95: {np.percentile(errors, 95):.3f}mm")
    print(f"  p99: {np.percentile(errors, 99):.3f}mm")
    print(f"  Max: {np.max(errors):.3f}mm")
    
    # Save to CSV
    print(f"\nSaving to: {output_csv}")
    df.to_csv(output_csv, index=False)
    print(f"Exported {len(df)} rows to CSV")
    print(f"Columns: {len(df.columns)}")
    
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export NDI dataset to CSV")
    parser.add_argument("--db", type=str, 
                       default=r"D:\Tmp\RabitKillerDB\NDI_bias_correction.sqlite",
                       help="Path to SQLite database")
    parser.add_argument("--output", type=str,
                       default=r"D:\Tmp\RabitKillerDB\NDI_dataset_export.csv",
                       help="Output CSV file path")
    
    args = parser.parse_args()
    
    db_path = Path(args.db)
    output_path = Path(args.output)
    
    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}")
        exit(1)
    
    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Export
    df = export_database_to_csv(str(db_path), str(output_path))
    
    print("\n" + "="*70)
    print("EXPORT COMPLETE")
    print("="*70)
    print(f"CSV file: {output_path}")
    print(f"Total rows: {len(df)}")
    print(f"Total columns: {len(df.columns)}")
    print("\nKey columns added:")
    print("  - T1_Tx/Ty/Tz/Qw/Qx/Qy/Qz: Raw NaviTracker pose (converted from Euler)")
    print("  - T3_Tx/Ty/Tz/Qw/Qx/Qy/Qz: Spheres in camera pose (from witness)")
    print("  - T2_avg_Tx/Ty/Tz/Qw/Qx/Qy/Qz: Average relative transform per experiment")
    print("  - baseline_error_mm: Geometric consistency error")
