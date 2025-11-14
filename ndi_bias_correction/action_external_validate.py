"""
External validation action for bias correction model.

This action applies a trained model to external CSV data (not from training database)
and outputs the corrected NaviTracker poses as additional columns.

Purpose: Provide independent validation that corrections are significant using:
- External data collection (not used in training)
- External tools for analysis
- External loss computation/metrics

Usage:
    python -m ndi_bias_correction.action_external_validate --model <model_path> --csv <csv_path> --output <output_path>

Example:
    python -m ndi_bias_correction.action_external_validate \
        --model models/best_model_epoch_100.pt \
        --csv validation_data/external_measurements.csv \
        --output validation_data/corrected_measurements.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ndi_bias_correction.config import config
from ndi_bias_correction.model import BiasCorrectionNetwork
from ndi_bias_correction.storage import COLUMN_SCHEMA, get_columns_by_usage


def prepare_input_features(df: pd.DataFrame, device: str = 'cpu') -> tuple[torch.Tensor, list[str]]:
    """Prepare input features from CSV data matching training format.
    
    This function must exactly match the input preparation in dataset.py:
    1. Select network input columns (is_network_input=True)
    2. Expand face-dependent columns with one-hot face masks
    3. Concatenate in the same order as training
    
    Args:
        df: DataFrame with CSV data
        device: Device to place tensors on
        
    Returns:
        Tuple of (input_tensor, missing_columns)
        - input_tensor: Shape (num_samples, input_size) ready for model
        - missing_columns: List of required columns not found in CSV
    """
    num_faces = config.num_faces
    
    # Get required columns from schema (network inputs only)
    input_cols = get_columns_by_usage(is_network_input=True, in_database=True)
    face_dep_cols = get_columns_by_usage(is_network_input=True, is_face_dependent=True, in_database=True)
    
    # Check for missing columns
    required_col_names = [col.name for col in input_cols] + ["face_num"]
    missing = [col for col in required_col_names if col not in df.columns]
    if missing:
        return None, missing
    
    # Separate face-dependent and non-face-dependent columns
    face_dep_col_names = [col.name for col in face_dep_cols]
    non_face_dep_cols = [col for col in input_cols if col.name not in face_dep_col_names]
    
    # Extract data
    num_samples = len(df)
    
    # Build prefix (non-face-dependent columns before face-dependent)
    # Order: RMS, raw position/rotation (non-face-dependent inputs)
    prefix_col_names = [col.name for col in non_face_dep_cols]
    prefix_data = torch.tensor(df[prefix_col_names].values, dtype=torch.float32, device=device)
    
    # Build face-dependent expanded columns
    face_nums = torch.tensor(df["face_num"].values, dtype=torch.int64, device=device)
    face_dep_data = torch.tensor(df[face_dep_col_names].values, dtype=torch.float32, device=device)
    
    # Expand face-dependent columns: [mask, face_dep_cols...] per face
    cols_per_face = 1 + len(face_dep_col_names)
    expanded_face_data = torch.zeros((num_samples, num_faces * cols_per_face), dtype=torch.float32, device=device)
    
    # Populate active face data
    for i in range(num_samples):
        face_idx = face_nums[i] - 1  # Convert 1-indexed to 0-indexed
        if 0 <= face_idx < num_faces:
            start_col = face_idx * cols_per_face
            expanded_face_data[i, start_col] = 1.0  # Face mask
            expanded_face_data[i, start_col + 1:start_col + cols_per_face] = face_dep_data[i]
    
    # Concatenate: [prefix, expanded_face_data]
    # Note: No suffix in current schema (all face-dep columns are at the end)
    input_tensor = torch.cat([prefix_data, expanded_face_data], dim=1)
    
    return input_tensor, []


def apply_correction(raw_pose_7dof: torch.Tensor, correction_7dof: torch.Tensor) -> torch.Tensor:
    """Apply correction to raw pose.
    
    The network outputs a correction in 7DOF format (Tx, Ty, Tz, Qw, Qx, Qy, Qz).
    We apply this as: corrected_pose = raw_pose + correction
    
    Args:
        raw_pose_7dof: Raw NaviTracker pose (N, 7) - [Tx, Ty, Tz, Qw, Qx, Qy, Qz]
        correction_7dof: Network output correction (N, 7)
        
    Returns:
        Corrected pose (N, 7)
    """
    # Simple additive correction for now
    # Translation: direct addition
    # Quaternion: normalize after addition (to maintain unit quaternion)
    corrected = raw_pose_7dof + correction_7dof
    
    # Normalize quaternion part
    quat = corrected[:, 3:7]
    quat_norm = torch.norm(quat, dim=1, keepdim=True)
    quat_norm = torch.clamp(quat_norm, min=1e-8)  # Avoid division by zero
    corrected[:, 3:7] = quat / quat_norm
    
    return corrected


def external_validate(model_path: str, csv_path: str, output_path: str, device: str = None):
    """Apply trained model to external CSV and save corrected poses.
    
    Args:
        model_path: Path to trained model file (.pt)
        csv_path: Path to input CSV file with measurements
        output_path: Path to output CSV file with corrected poses
        device: Device to run on ('cpu' or 'cuda', default: from config)
    """
    device = device or config.device
    
    print("="*80)
    print("EXTERNAL VALIDATION - Bias Correction Model")
    print("="*80)
    print(f"Model: {model_path}")
    print(f"Input CSV: {csv_path}")
    print(f"Output CSV: {output_path}")
    print(f"Device: {device}")
    print()
    
    # Load model
    print("Loading model...")
    if not Path(model_path).exists():
        print(f"ERROR: Model file not found: {model_path}")
        sys.exit(1)
    
    model, training_state = BiasCorrectionNetwork.load(model_path, device=device)
    print(model.get_architecture_summary())
    print()
    
    # Load CSV
    print("Loading CSV data...")
    if not Path(csv_path).exists():
        print(f"ERROR: CSV file not found: {csv_path}")
        sys.exit(1)
    
    df = pd.read_csv(csv_path, delimiter=config.csv_delimiter)
    print(f"Loaded {len(df)} samples from CSV")
    print(f"Columns found: {len(df.columns)}")
    print()
    
    # Prepare input features
    print("Preparing input features...")
    input_tensor, missing_cols = prepare_input_features(df, device=device)
    
    if missing_cols:
        print("ERROR: Missing required columns in CSV:")
        for col in missing_cols:
            print(f"  - {col}")
        print()
        print("Required columns for model input:")
        input_cols = get_columns_by_usage(is_network_input=True, in_database=True)
        for col in input_cols:
            print(f"  - {col.name}")
        print("  - face_num")
        sys.exit(1)
    
    print(f"Input tensor shape: {input_tensor.shape}")
    print(f"Expected input size: {model.input_size}")
    
    if input_tensor.shape[1] != model.input_size:
        print(f"ERROR: Input size mismatch!")
        print(f"  CSV provides: {input_tensor.shape[1]} features")
        print(f"  Model expects: {model.input_size} features")
        sys.exit(1)
    
    print()
    
    # Apply model
    print("Applying bias correction...")
    model.eval()
    with torch.no_grad():
        correction_7dof = model(input_tensor)
    
    print(f"Correction output shape: {correction_7dof.shape}")
    print()
    
    # Extract raw pose from CSV
    raw_pose_cols = [
        "raw_pos.x(mm)", "raw_pos.y(mm)", "raw_pos.z(mm)",
        "raw_rot.Qw(rad)", "raw_rot.Qx(rad)", "raw_rot.Qy(rad)", "raw_rot.Qz(rad)"
    ]
    
    if not all(col in df.columns for col in raw_pose_cols):
        print("ERROR: Raw pose columns not found in CSV")
        print("Required columns:")
        for col in raw_pose_cols:
            print(f"  - {col}")
        sys.exit(1)
    
    raw_pose_7dof = torch.tensor(df[raw_pose_cols].values, dtype=torch.float32, device=device)
    
    # Apply correction
    corrected_pose_7dof = apply_correction(raw_pose_7dof, correction_7dof)
    
    # Convert back to numpy for CSV export
    corrected_np = corrected_pose_7dof.cpu().numpy()
    
    # Add corrected columns to dataframe
    df["corrected_pos.x(mm)"] = corrected_np[:, 0]
    df["corrected_pos.y(mm)"] = corrected_np[:, 1]
    df["corrected_pos.z(mm)"] = corrected_np[:, 2]
    df["corrected_rot.Qw(rad)"] = corrected_np[:, 3]
    df["corrected_rot.Qx(rad)"] = corrected_np[:, 4]
    df["corrected_rot.Qy(rad)"] = corrected_np[:, 5]
    df["corrected_rot.Qz(rad)"] = corrected_np[:, 6]
    
    # Also add correction delta columns for analysis
    correction_np = correction_7dof.cpu().numpy()
    df["correction_delta.x(mm)"] = correction_np[:, 0]
    df["correction_delta.y(mm)"] = correction_np[:, 1]
    df["correction_delta.z(mm)"] = correction_np[:, 2]
    df["correction_delta.Qw(rad)"] = correction_np[:, 3]
    df["correction_delta.Qx(rad)"] = correction_np[:, 4]
    df["correction_delta.Qy(rad)"] = correction_np[:, 5]
    df["correction_delta.Qz(rad)"] = correction_np[:, 6]
    
    # Save output
    print("Saving corrected data...")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(output_path, sep=config.csv_delimiter, index=False)
    
    print(f"Saved corrected data to: {output_path}")
    print(f"Total samples: {len(df)}")
    print()
    
    # Print correction statistics
    print("Correction statistics:")
    trans_correction = correction_np[:, :3]
    trans_norm = np.linalg.norm(trans_correction, axis=1)
    print(f"  Translation correction norm:")
    print(f"    Mean: {trans_norm.mean():.3f} mm")
    print(f"    Std:  {trans_norm.std():.3f} mm")
    print(f"    Min:  {trans_norm.min():.3f} mm")
    print(f"    Max:  {trans_norm.max():.3f} mm")
    print(f"    Median: {np.median(trans_norm):.3f} mm")
    print(f"    95th percentile: {np.percentile(trans_norm, 95):.3f} mm")
    
    quat_correction = correction_np[:, 3:]
    quat_norm = np.linalg.norm(quat_correction, axis=1)
    print(f"  Quaternion correction norm:")
    print(f"    Mean: {quat_norm.mean():.4f}")
    print(f"    Std:  {quat_norm.std():.4f}")
    print(f"    Min:  {quat_norm.min():.4f}")
    print(f"    Max:  {quat_norm.max():.4f}")
    
    print()
    print("="*80)
    print("External validation complete!")
    print("="*80)
    print()
    print("Next steps:")
    print("1. Use external tools to compute error metrics on corrected poses")
    print("2. Compare raw vs corrected error using independent ground truth")
    print("3. Validate that corrections are statistically significant")


def main():
    """Main entry point for external validation action."""
    parser = argparse.ArgumentParser(
        description="Apply trained bias correction model to external CSV data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to trained model file (.pt)"
    )
    
    parser.add_argument(
        "--csv",
        type=str,
        required=True,
        help="Path to input CSV file with measurements"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to output CSV file with corrected poses"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cpu", "cuda"],
        help="Device to run on (default: from config)"
    )
    
    args = parser.parse_args()
    
    external_validate(
        model_path=args.model,
        csv_path=args.csv,
        output_path=args.output,
        device=args.device
    )


if __name__ == "__main__":
    main()
