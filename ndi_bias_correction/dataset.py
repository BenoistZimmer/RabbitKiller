"""
Dataset module for loading training data from storage.

This module provides functionality to load NDI sensor measurement data
from storage (database or files) and prepare it for neural network training.
"""

from __future__ import annotations

import pickle
import zlib
import numpy as np
import torch
from scipy import signal

from ndi_bias_correction.config import config
from ndi_bias_correction.storage import COLUMN_SCHEMA, create_storage, get_columns_by_usage


class NDIDataset:
    """Dataset class for NDI sensor bias correction training data.

    Loads data from database where each row is one observation.
    Database columns are defined by COLUMN_SCHEMA in storage.py (all columns with in_database=True):
    - RMS, raw position/rotation, face number, marker positions, witness transforms,
      segment lengths, and angles between markers and sensors

    The actual input/output features for the neural network should be selected
    based on which columns are most relevant for bias correction.
    """

    def __init__(
        self,
        database_path: str | None = None,
        test_id: int | None = None,
        device: str | None = None,
        storage_backend: str = "sqlite",
    ):
        """Initialize the dataset.

        Args:
            database_path: Path to database/storage (default: from config)
            test_id: Optional test_id to filter data for specific test
            device: Device to store tensors on - 'cpu' or 'cuda' (default: from config)
                   NOTE: For DataLoader with num_workers>0, data MUST be on CPU.
                   PyTorch will handle GPU transfer with pin_memory=True.
            storage_backend: Type of storage backend ('sqlite' for now)
        """
        self.database_path = database_path or config.database_path
        self.test_id = test_id
        # IMPORTANT: Force CPU for data storage when using DataLoader workers
        # DataLoader will transfer to GPU efficiently with pin_memory=True
        self.device = 'cpu'  # Always CPU, regardless of config.device
        self.storage_backend = storage_backend
        self.data_loaded = False
        self.inputs = None
        self.targets = None
        self.num_samples = 0
        
        # Per-experiment T2 lookup for loss computation
        self.positions = None  # Position indicators (-1=movement, 0-53=static)
        self.experiment_names = None  # Experiment name strings
        self.t2_lookup = None  # Dict mapping experiment name -> average T2 tensor
        self.experiment_indices = None  # Integer indices for fast batch lookup

        # Initialize storage
        self.storage = create_storage(
            storage_backend=storage_backend,
            database_path=self.database_path,
        )

    def _filter_transformation(self, transforms: torch.Tensor, window_size: int) -> torch.Tensor:
        """Filter rigid transformations (7DOF: translation + quaternion) respecting face boundaries.
        
        Translation (Tx, Ty, Tz): Apply Savitzky-Golay filter directly (Euclidean space)
        Rotation (Qw, Qx, Qy, Qz): Apply SLERP-based filtering (spherical interpolation)
        
        Args:
            transforms: Tensor of shape (N, 7) with columns [Tx, Ty, Tz, Qw, Qx, Qy, Qz]
            window_size: Size of the filter window (must be odd)
            
        Returns:
            Filtered transformations with same shape
        """
        if window_size <= 1:
            return transforms  # No filtering
            
        # Ensure window_size is odd
        if window_size % 2 == 0:
            window_size += 1
            
        device = transforms.device
        dtype = transforms.dtype
        
        # Convert to numpy for scipy processing
        transforms_np = transforms.cpu().numpy()
        filtered_np = transforms_np.copy()
        
        # Get face_num to filter within face groups
        db_columns = [col for col in COLUMN_SCHEMA if col.in_database and col.name != "experiment_name"]
        col_name_to_idx = {col.name: idx for idx, col in enumerate(db_columns)}
        face_num_idx = col_name_to_idx["face_num"]
        
        # Need to access the original 'data' tensor to get face_num
        # This is a bit tricky - we'll need face_num passed in or stored
        # For now, filter without face boundaries (simpler, still correct)
        # TODO: If needed, add face-aware filtering later
        
        print(f"  Filtering translations with Savitzky-Golay filter...")
        # Filter translation components (columns 0, 1, 2)
        for i in range(3):
            filtered_np[:, i] = signal.savgol_filter(
                transforms_np[:, i],
                window_length=window_size,
                polyorder=2,
                mode='nearest'
            )
        
        print(f"  Filtering rotations with SLERP-based approach...")
        # For quaternions, we need proper spherical interpolation
        # Simple approach: normalize after filtering (not ideal but better than nothing)
        # Proper approach would be quaternion averaging in sliding window
        
        # Extract quaternions
        quats = transforms_np[:, 3:7]  # (N, 4)
        
        # Apply savgol to each component
        filtered_quats = np.zeros_like(quats)
        for i in range(4):
            filtered_quats[:, i] = signal.savgol_filter(
                quats[:, i],
                window_length=window_size,
                polyorder=2,
                mode='nearest'
            )
        
        # Renormalize to unit quaternions (project back onto S³)
        norms = np.linalg.norm(filtered_quats, axis=1, keepdims=True)
        filtered_quats = filtered_quats / norms
        
        # Store filtered quaternions
        filtered_np[:, 3:7] = filtered_quats
        
        # Convert back to torch tensor
        filtered = torch.from_numpy(filtered_np).to(dtype=dtype, device=device)
        
        return filtered

    def _apply_noise_filter_by_face(self, data: torch.Tensor, window_size: int) -> torch.Tensor:
        """Apply Savitzky-Golay filter respecting face boundaries.
        
        Uses scipy.signal.savgol_filter which is a polynomial smoothing filter that:
        - Preserves signal features better than simple moving average
        - Removes high-frequency noise (~0.2mm optical sensor noise)
        - Is well-tested and optimized
        
        Face-dependent columns (markers, segments, angles) are filtered within
        each face group to avoid mixing data from different physical configurations.
        
        Args:
            data: Raw data tensor with shape (num_samples, num_columns)
                  NOTE: This should have experiment_name already removed
            window_size: Size of the filter window (must be odd, e.g., 5, 7, 9)
            
        Returns:
            Filtered data tensor with same shape
        """
        if window_size <= 1:
            return data  # No filtering
            
        # Ensure window_size is odd (required by savgol_filter)
        if window_size % 2 == 0:
            window_size += 1
            print(f"  Window size adjusted to {window_size} (must be odd)")
            
        # Convert to numpy for scipy processing (CPU is fine for preprocessing)
        data_np = data.cpu().numpy()
        filtered_np = data_np.copy()
        
        # Get column information from schema (excluding experiment_name which is already removed from data)
        db_columns = [col for col in COLUMN_SCHEMA if col.in_database and col.name != "experiment_name"]
        col_name_to_idx = {col.name: idx for idx, col in enumerate(db_columns)}
        
        # Identify face-dependent vs non-face-dependent columns
        face_dep_cols = get_columns_by_usage(is_face_dependent=True, in_database=True)
        face_dep_indices = set([col_name_to_idx[col.name] for col in face_dep_cols])
        face_num_idx = col_name_to_idx["face_num"]
        
        # 1. Filter non-face-dependent columns (excluding face_num itself)
        print(f"  Filtering non-face-dependent columns with Savitzky-Golay filter...")
        for col_idx in range(data_np.shape[1]):
            if col_idx in face_dep_indices or col_idx == face_num_idx:
                continue  # Skip face-dependent and face_num columns
            
            # Apply savgol_filter (polyorder=2 for quadratic smoothing)
            # mode='nearest' handles boundaries by extending edge values
            filtered_np[:, col_idx] = signal.savgol_filter(
                data_np[:, col_idx], 
                window_length=window_size, 
                polyorder=2,
                mode='nearest'
            )
        
        # 2. Filter face-dependent columns within each face group
        print(f"  Filtering face-dependent columns by face...")
        face_nums = data_np[:, face_num_idx].astype(int)
        unique_faces = np.unique(face_nums)
        
        for face_num in unique_faces:
            # Get indices where this face is active
            face_mask = (face_nums == face_num)
            
            # Check if we have enough samples for this face
            n_samples = np.sum(face_mask)
            if n_samples < window_size:
                print(f"    Face {face_num}: only {n_samples} samples, skipping filter")
                continue
            
            print(f"    Face {face_num}: filtering {n_samples} samples")
            
            # Filter each face-dependent column within this face group
            for col_idx in face_dep_indices:
                # Extract data for this face only
                face_col_data = data_np[face_mask, col_idx]
                
                # Apply savgol_filter
                filtered_face_data = signal.savgol_filter(
                    face_col_data,
                    window_length=window_size,
                    polyorder=2,
                    mode='nearest'
                )
                
                # Write back to original positions
                filtered_np[face_mask, col_idx] = filtered_face_data
        
        # Convert back to torch tensor on original device
        filtered_data = torch.from_numpy(filtered_np).to(dtype=data.dtype, device=data.device)
        
        return filtered_data

    def _normalize_data(
        self, data: torch.Tensor, mask_col_indices: list[int]
    ) -> torch.Tensor:
        """Normalize data while preserving binary mask columns.

        Computes mean and std for each column, then normalizes.
        Mask columns (binary 0/1 indicators) are NOT normalized.

        Args:
            data: Preprocessed tensor with face masks and markers
            mask_col_indices: Indices of columns that are binary masks (should not be normalized)

        Returns:
            Normalized tensor with masks unchanged
        """
        # Create a copy to avoid modifying original
        normalized = data.clone()

        mean = torch.mean(data, dim=0, keepdim=True)
        std = torch.std(data, dim=0, keepdim=True, unbiased=False)

        std = torch.where(std < config.eps_model, torch.ones_like(std), std)

        normalized = (data - mean) / std

        # Restore mask columns to their original binary values (0 or 1)
        # Masks should not be normalized - they're semantic indicators, not measurements
        for mask_idx in mask_col_indices:
            normalized[:, mask_idx] = data[:, mask_idx]

        # Store normalization parameters for later use (inference, denormalization)
        self.data_mean = mean
        self.data_std = std

        return normalized

    def _preprocess_face_dependent_columns(self, data: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
        """Expand face-dependent columns with binary validity masks using schema information.

        Uses COLUMN_SCHEMA to identify all face-dependent columns (markers, segments, angles).
        Each face-dependent column has different physical meaning depending on face_num.
        Expands them into face-specific columns with a binary mask that explicitly 
        indicates which face is active.

        For each face, creates:
        - 1 binary mask column (1=valid face, 0=invalid face)
        - N face-dependent columns (markers, segments, angles)

        Args:
            data: Raw data tensor with shape (num_samples, num_columns)
                  NOTE: This should have experiment_name already removed
                  Columns ordered as in COLUMN_SCHEMA with in_database=True (minus experiment_name)

        Returns:
            Tuple of:
            - Preprocessed tensor with face-specific columns + masks
            - List of mask column indices in the preprocessed tensor
        """
        num_faces = config.num_faces
        
        # Get column order from schema (excluding experiment_name which is already removed from data)
        db_columns = [col for col in COLUMN_SCHEMA if col.in_database and col.name != "experiment_name"]
        col_name_to_idx = {col.name: idx for idx, col in enumerate(db_columns)}
        
        # Identify face-dependent columns from schema
        face_dependent_cols = get_columns_by_usage(is_face_dependent=True, in_database=True)
        face_dep_indices = [col_name_to_idx[col.name] for col in face_dependent_cols]
        num_face_dep_cols = len(face_dep_indices)
        
        # Find face_num column index
        face_num_idx = col_name_to_idx["face_num"]
        
        # Extract face_nums
        face_nums = data[:, face_num_idx].long()  # Convert to integer indices
        
        # Extract face-dependent columns ONLY (not contiguous - skip T2 in the middle)
        # Use advanced indexing to grab only the columns we need
        face_dep_data = data[:, face_dep_indices]  # Shape: (num_samples, num_face_dep_cols)
        
        # Build prefix and suffix by splitting around face-dependent columns
        # Since face-dependent columns are not contiguous, we need to build these carefully
        # Strategy: collect all column indices that are NOT face-dependent and NOT face_num
        all_indices = set(range(data.shape[1]))
        skip_indices = set(face_dep_indices) | {face_num_idx}
        keep_indices = sorted(all_indices - skip_indices)
        
        # Split keep_indices into prefix (before face_dep) and suffix (after face_dep)
        first_face_dep = min(face_dep_indices)
        prefix_indices = [i for i in keep_indices if i < first_face_dep]
        suffix_indices = [i for i in keep_indices if i > first_face_dep]
        
        prefix_cols = data[:, prefix_indices] if prefix_indices else torch.empty((data.shape[0], 0), device=self.device)
        suffix_cols = data[:, suffix_indices] if suffix_indices else torch.empty((data.shape[0], 0), device=self.device)
        
        # Calculate columns per face: 1 mask + all face-dependent columns
        cols_per_face = 1 + num_face_dep_cols
        
        # Create expanded columns: [mask, face_dep_cols...] per face, initialized with 0
        # 0 for inactive faces is semantically correct (mask=0 means "ignore this")
        expanded_face_data = torch.zeros(
            (data.shape[0], num_faces * cols_per_face),
            dtype=torch.float32,
            device=self.device,
        )
        
        # Populate face-specific columns and masks for active faces only
        # face_num is 1-indexed, so we subtract 1 for 0-indexed array access
        for i in range(data.shape[0]):
            face_idx = face_nums[i] - 1  # Convert 1-indexed to 0-indexed
            if 0 <= face_idx < num_faces:
                face_start = face_idx * cols_per_face
                # Set mask to 1 (this face is valid)
                expanded_face_data[i, face_start] = 1.0
                # Copy all face-dependent data
                data_start = face_start + 1
                data_end = data_start + num_face_dep_cols
                expanded_face_data[i, data_start:data_end] = face_dep_data[i]
        
        # Concatenate: prefix + expanded_face_data + suffix (without face_num)
        preprocessed = torch.cat([prefix_cols, expanded_face_data, suffix_cols], dim=1)
        
        # Calculate mask column indices in preprocessed tensor (first column of each face group)
        mask_col_indices = [
            prefix_cols.shape[1] + (i * cols_per_face) for i in range(num_faces)
        ]
        
        return preprocessed, mask_col_indices

    def load_data(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Load all data from storage into memory as torch tensors.

        The storage contains all columns from COLUMN_SCHEMA with in_database=True:
        - Raw measurements (RMS, position, rotation, face_num)
        - Marker positions (marker1/2/3.x/y/z) - will be expanded per face
        - Witness transform (reference ground truth) - used as target
        - Geometric features (segments, angles)

        Preprocessing:
        - Expands marker columns into face-specific columns for consistent physical meaning
        - Removes face_num column (information encoded in expanded columns)

        Returns:
            Tuple of (inputs, targets) as torch tensors
            - inputs: all features with expanded markers (no face_num column)
            - targets: witness transform (7DOF: Tx, Ty, Tz, Qw, Qx, Qy, Qz)
        """
        # Load ALL columns using storage interface
        if self.test_id is not None:
            rows = self.storage.get_measurements_by_filter(
                filter_col="frame_id", filter_val=self.test_id, columns=None
            )
        else:
            rows = self.storage.get_all_measurements(columns=None)

        if not rows:
            raise ValueError(
                f"No data found in storage at {self.database_path}"
                + (f" for test_id={self.test_id}" if self.test_id else "")
            )

        # Get column order from schema to extract Position and experiment_name
        db_columns = [col for col in COLUMN_SCHEMA if col.in_database]
        col_name_to_idx = {col.name: idx for idx, col in enumerate(db_columns)}
        position_idx = col_name_to_idx["Position"]
        exp_name_idx = col_name_to_idx["experiment_name"]
        
        # Extract Position (numeric) and experiment_name (string) BEFORE tensor conversion
        positions_list = [row[position_idx] for row in rows]
        exp_names_list = [row[exp_name_idx] for row in rows]
        
        # Store Position as integer tensor (-1 for movement, 0-53 for static)
        self.positions = torch.tensor(positions_list, dtype=torch.int64, device=self.device)
        
        # Store experiment_names for later T2 grouping (will convert to indices after computing t2_lookup)
        self.experiment_names = exp_names_list  # Keep as list of strings for now

        # Convert numeric data to torch tensor (experiment_name is string, will cause conversion issues)
        # Solution: Convert row-by-row, skipping string columns (experiment_name)
        numeric_rows = []
        for row in rows:
            numeric_row = [row[i] for i in range(len(row)) if i != exp_name_idx]
            numeric_rows.append(numeric_row)
        
        data = torch.tensor(numeric_rows, dtype=torch.float32, device=self.device)
        
        # Update column mapping after removing experiment_name (shift indices after it)
        # This is needed for the rest of the preprocessing that uses col_name_to_idx
        numeric_db_columns = [col for col in db_columns if col.name != "experiment_name"]
        col_name_to_idx = {col.name: idx for idx, col in enumerate(numeric_db_columns)}

        # NOTE: Input data (NaviTracker measurements) are NOT filtered
        # Only the composed spheres_in_camera transformation is filtered (see below)
        # Input noise is beneficial for neural network generalization

        # Preprocess: expand face-dependent columns (markers, segments, angles) with masks
        preprocessed_data, mask_col_indices = self._preprocess_face_dependent_columns(data)

        # Find T2 (witness transform) columns in preprocessed data
        # T2 columns are marked with for_loss_computation=True in schema
        t2_columns = get_columns_by_usage(for_loss_computation=True, in_database=True)
        # Use numeric_db_columns (without experiment_name) since data already has it removed
        db_columns_numeric = [col for col in COLUMN_SCHEMA if col.in_database and col.name != "experiment_name"]
        col_name_to_idx_numeric = {col.name: idx for idx, col in enumerate(db_columns_numeric)}
        
        # Get original indices of T2 columns (before preprocessing, but after experiment_name removal)
        t2_original_indices = [col_name_to_idx_numeric[col.name] for col in t2_columns]
        
        # Calculate where T2 columns are in preprocessed data
        # T2 comes after face-dependent columns, which got expanded
        face_dep_cols = get_columns_by_usage(is_face_dependent=True, in_database=True)
        num_face_dep = len(face_dep_cols)
        face_num_idx = col_name_to_idx_numeric["face_num"]
        
        # In preprocessed data:
        # - Everything before face_num stays the same (prefix)
        # - face_num is removed
        # - Face-dependent columns become: num_faces * (1 mask + num_face_dep columns)
        # - Everything after face-dependent columns stays the same (suffix)
        
        prefix_size = face_num_idx  # Everything before face_num
        face_expanded_size = config.num_faces * (1 + num_face_dep)  # Expanded face data
        
        # T2 starts at: prefix + expanded_face_data
        witness_start = prefix_size + face_expanded_size
        witness_end = witness_start + len(t2_columns)  # 7 T2 columns

        # Extract T2 (witness transform: 5-spheres in NaviTracker frame) BEFORE normalization
        # This is the RELATIVE transform between NaviTracker and 5-spheres
        spheres_in_navitracker = preprocessed_data[:, witness_start:witness_end].clone()
        
        # Store UNFILTERED relative transform for T2_avg computation (SVD needs this)
        self.spheres_in_navitracker_unfiltered = spheres_in_navitracker.clone()
        
        # Extract raw_pos and raw_rot (T1_raw: NaviTracker in camera frame) from ORIGINAL data
        # These are the validation columns: raw_pos.x/y/z + raw_rot.Qw/Qx/Qy/Qz
        validation_cols = get_columns_by_usage(for_validation=True, in_database=True)
        t1_indices_in_data = [col_name_to_idx_numeric[col.name] for col in validation_cols]
        t1_raw = data[:, t1_indices_in_data].clone()  # Extract from 'data' (before preprocessing)
        
        # Compose transformations to get ABSOLUTE pose in camera frame
        # T3 = T1 × T2  (spheres_in_camera = NaviTracker_in_camera × spheres_in_NaviTracker)
        from ndi_bias_correction.geometrics import quaternion_multiply, transform_point_quat
        t1_trans, t1_quat = t1_raw[:, :3], t1_raw[:, 3:7]
        t2_trans, t2_quat = spheres_in_navitracker[:, :3], spheres_in_navitracker[:, 3:7]
        
        # Composed translation: t1_trans + R1 @ t2_trans
        composed_trans = transform_point_quat(t2_trans, t1_trans, t1_quat)
        
        # Composed rotation: q1 * q2
        composed_quat = quaternion_multiply(t1_quat, t2_quat)
        
        # Combine into single transformation (N x 7: Tx, Ty, Tz, Qw, Qx, Qy, Qz)
        spheres_in_camera = torch.cat([composed_trans, composed_quat], dim=1)
        
        # Store spheres_in_camera as t2_measured (HISTORICAL NAMING - actually T3: absolute spheres pose)
        # TODO: Rename t2_measured → t3_measured throughout codebase for clarity
        # T3 = T1 × T2 (spheres in camera = NaviTracker in camera × spheres in NaviTracker)
        # Filtering will be applied later in _apply_noise_filtering() after T2_avg computation
        self.t2_measured = spheres_in_camera
        
        # Remove T2 from the data before normalization (it shouldn't be an input feature)
        # Keep: prefix + face_data + suffix (without witness transform)
        data_without_t2 = torch.cat([
            preprocessed_data[:, :witness_start],
            preprocessed_data[:, witness_end:]
        ], dim=1)
        
        # Normalize data, preserving binary mask columns
        normalized_data = self._normalize_data(data_without_t2, mask_col_indices)

        self.inputs = normalized_data  # Features WITHOUT T2 (network shouldn't see it)
        
        # Extract raw 7DOF pose as targets (for baseline comparison in validation)
        # Use schema to identify validation columns (raw_pos.x/y/z + raw_rot.Qw/Qx/Qy/Qz)
        validation_cols = get_columns_by_usage(for_validation=True, in_database=True)
        if len(validation_cols) != 7:
            raise ValueError(
                f"Expected 7 validation columns for 7DOF pose, got {len(validation_cols)}: "
                f"{[col.name for col in validation_cols]}"
            )
        
        # Get indices of validation columns in the preprocessed data (experiment_name already removed from 'data')
        # Use the same column mapping that was used for the rest of preprocessing
        validation_indices_before_preprocess = [col_name_to_idx_numeric[col.name] for col in validation_cols]
        
        # Now map these indices through the face-dependent column expansion
        # This is complex, so let's extract from preprocessed_data using the expanded indices
        # Actually, validation columns (raw_pos, raw_rot) are NOT face-dependent, so they stay at the same relative position
        # Just need to account for the face-dependent columns that were expanded BEFORE them
        
        # Simpler approach: Extract from 'data' (before preprocessing) using validation_indices_before_preprocess
        # Then match these to preprocessed_data
        # Even simpler: Just use t1_raw that we already extracted correctly!
        raw_pose_data = t1_raw.clone()
        
        # CRITICAL: Renormalize quaternions to unit length (raw measurements may not be exactly unit norm)
        # This ensures targets match the quaternion renormalization done during training
        quat_part = raw_pose_data[:, 3:7]
        quat_norm = torch.norm(quat_part, dim=1, keepdim=True)
        raw_pose_data[:, 3:7] = quat_part / quat_norm
        
        self.targets = raw_pose_data
        
        # Correction-scale normalization: scale by expected correction magnitude, not data statistics
        # This makes the network learn corrections in a natural [-1, +1] range
        # Translation: 2mm typical max correction (pessimistic estimate)
        # Rotation (axis-angle): 0.05 rad typical max correction (~2.87 degrees)
        self.correction_scale = torch.tensor(
            [[2.0, 2.0, 2.0, 0.05, 0.05, 0.05]], 
            device=self.device
        )
        
        # Show correction-scale normalization parameters
        print(f"\nTarget (T1) correction-scale normalization:")
        print(f"  Translation scale: [{self.correction_scale[0,0]:.1f}, {self.correction_scale[0,1]:.1f}, {self.correction_scale[0,2]:.1f}] mm")
        print(f"  Rotation (axis-angle) scale: [{self.correction_scale[0,3]:.3f}, {self.correction_scale[0,4]:.3f}, {self.correction_scale[0,5]:.3f}] rad")
        print(f"  → Network output 1.0 = [{self.correction_scale[0,0]:.1f}, {self.correction_scale[0,1]:.1f}, {self.correction_scale[0,2]:.1f}] mm correction")
        print(f"  → Network output 1.0 = 0.05 rad (~2.87°) rotation correction")
        print(f"  → Network learns in natural [-1, +1] range for typical corrections")

        self.num_samples = len(self.inputs)
        self.data_loaded = True

        # Get face-dependent column count for reporting
        face_dep_cols = get_columns_by_usage(is_face_dependent=True, in_database=True)
        num_face_dep = len(face_dep_cols)
        
        print(f"Loaded {self.num_samples} samples from storage")
        print(f"Input shape: {self.inputs.shape} (without T2)")
        print(f"Data stored on: {self.device}")
        print(f"T3 (spheres in camera) shape: {self.t2_measured.shape}  [stored as 't2_measured']")
        print(
            f"Expanded face-dependent columns: {config.num_faces} faces × "
            f"(1 mask + {num_face_dep} columns: markers, segments, angles)"
        )
        print(f"Mask columns preserved at indices: {mask_col_indices}")
        print(f"Device: {self.device}")
        
        # Show T3 statistics (absolute spheres pose in camera) to understand scale and noise
        t2_trans = self.t2_measured[:, :3]
        t2_quat = self.t2_measured[:, 3:]
        print(f"T3 (spheres in camera) translation statistics:")
        print(f"  Mean: [{t2_trans.mean(dim=0)[0]:.3f}, {t2_trans.mean(dim=0)[1]:.3f}, {t2_trans.mean(dim=0)[2]:.3f}] mm")
        print(f"  Std:  [{t2_trans.std(dim=0)[0]:.3f}, {t2_trans.std(dim=0)[1]:.3f}, {t2_trans.std(dim=0)[2]:.3f}] mm")
        print(f"  Range: [{t2_trans.min():.1f}, {t2_trans.max():.1f}] mm")
        print(f"T3 rotation statistics:")
        print(f"  Quat std: [{t2_quat.std(dim=0)[0]:.4f}, {t2_quat.std(dim=0)[1]:.4f}, {t2_quat.std(dim=0)[2]:.4f}, {t2_quat.std(dim=0)[3]:.4f}]")

        # Apply discontinuity filtering to remove samples with large filter-induced discontinuities
        # This filters based on how much the Savitzky-Golay filter changes T1 and T3
        self._apply_discontinuity_filter()
        
        # Compute per-experiment T2 averages for loss function (uses FILTERED data after discontinuity removal)
        # IMPORTANT: T2_avg represents the true geometric relationship and must be computed after
        # discontinuity filtering to avoid including aberrant measurements
        self._compute_t2_per_experiment()
        
        # Apply noise filtering to INPUT FEATURES only (not to ground truth transforms)
        # The transforms T1 (targets) and T3 (t2_measured) should NOT be filtered
        # because filtering them separately destroys their geometric consistency
        if config.enable_noise_filter:
            self._apply_noise_filtering()

        return self.inputs, self.targets

    def _apply_discontinuity_filter(self):
        """Filter out samples where Savitzky-Golay filter creates large discontinuities.
        
        Applies filter to both T1 (NaviTracker) and T3 (spheres) per experiment.
        Removes samples where ||filtered - unfiltered|| >= threshold for translation.
        
        Updates:
        - self.inputs
        - self.targets (T1)
        - self.t2_measured (T3)
        - self.positions
        - self.experiment_names
        """
        from scipy.signal import savgol_filter
        
        print(f"\n{'='*70}")
        print(f"DISCONTINUITY FILTERING")
        print(f"{'='*70}")
        print(f"Threshold: {config.filter_discontinuity_threshold_mm}mm")
        print(f"Window: {config.savgol_window_size}, Polyorder: {config.savgol_polyorder}")
        
        initial_count = len(self.inputs)
        print(f"Initial samples: {initial_count}")
        
        # Process per experiment
        unique_experiments = list(set(self.experiment_names))
        valid_mask = torch.zeros(len(self.inputs), dtype=torch.bool, device=self.device)
        
        t1_filtered_count = 0
        t3_filtered_count = 0
        
        for exp_name in unique_experiments:
            # Get experiment mask
            exp_mask = torch.tensor(
                [name == exp_name for name in self.experiment_names],
                dtype=torch.bool,
                device=self.device
            )
            
            # Extract T1 and T3 for this experiment
            exp_t1 = self.targets[exp_mask].cpu().numpy()
            exp_t3 = self.t2_measured[exp_mask].cpu().numpy()
            
            if len(exp_t1) < config.savgol_window_size:
                # Can't filter, keep all
                valid_mask[exp_mask] = True
                continue
            
            # Apply Savitzky-Golay filter to T1
            exp_t1_filtered = self._apply_savgol_to_poses(exp_t1)
            t1_diff = np.linalg.norm(exp_t1_filtered[:, :3] - exp_t1[:, :3], axis=1)
            t1_valid = t1_diff < config.filter_discontinuity_threshold_mm
            
            # Apply Savitzky-Golay filter to T3
            exp_t3_filtered = self._apply_savgol_to_poses(exp_t3)
            t3_diff = np.linalg.norm(exp_t3_filtered[:, :3] - exp_t3[:, :3], axis=1)
            t3_valid = t3_diff < config.filter_discontinuity_threshold_mm
            
            # Both must be valid
            exp_valid = t1_valid & t3_valid
            
            # Update counts
            t1_filtered_count += np.sum(~t1_valid)
            t3_filtered_count += np.sum(~t3_valid)
            
            # Update mask
            exp_indices = torch.where(exp_mask)[0]
            valid_mask[exp_indices] = torch.from_numpy(exp_valid).to(self.device)
            
            removed = np.sum(~exp_valid)
            if removed > 0:
                print(f"  {exp_name}: removed {removed}/{len(exp_t1)} ({100*removed/len(exp_t1):.1f}%) - T1: {np.sum(~t1_valid)}, T3: {np.sum(~t3_valid)}")
        
        # Apply filter
        total_removed = torch.sum(~valid_mask).item()
        
        self.inputs = self.inputs[valid_mask]
        self.targets = self.targets[valid_mask]
        self.t2_measured = self.t2_measured[valid_mask]
        self.positions = self.positions[valid_mask]
        self.spheres_in_navitracker_unfiltered = self.spheres_in_navitracker_unfiltered[valid_mask]
        self.experiment_names = [name for i, name in enumerate(self.experiment_names) if valid_mask[i]]
        self.num_samples = len(self.inputs)
        
        print(f"\n{'='*70}")
        print(f"DISCONTINUITY FILTER SUMMARY")
        print(f"{'='*70}")
        print(f"T1 (NaviTracker) discontinuities: {t1_filtered_count}")
        print(f"T3 (Spheres) discontinuities: {t3_filtered_count}")
        print(f"Total removed: {total_removed} ({100*total_removed/initial_count:.2f}%)")
        print(f"Retained: {self.num_samples} ({100*self.num_samples/initial_count:.2f}%)")
        print(f"{'='*70}\n")
    
    def _apply_savgol_to_poses(self, poses_np):
        """Apply Savitzky-Golay filter to 7DOF poses (numpy array).
        
        Args:
            poses_np: Nx7 numpy array (Tx,Ty,Tz,Qw,Qx,Qy,Qz)
            
        Returns:
            Nx7 filtered numpy array
        """
        from scipy.signal import savgol_filter
        
        window = config.savgol_window_size
        polyorder = config.savgol_polyorder
        
        if window % 2 == 0:
            window += 1
        
        if len(poses_np) < window:
            return poses_np
        
        filtered = np.zeros_like(poses_np)
        
        # Filter translation
        for i in range(3):
            filtered[:, i] = savgol_filter(poses_np[:, i], window, polyorder)
        
        # Filter quaternion component-wise
        for i in range(3, 7):
            filtered[:, i] = savgol_filter(poses_np[:, i], window, polyorder)
        
        # Renormalize quaternions
        for i in range(len(filtered)):
            quat_norm = np.linalg.norm(filtered[i, 3:7])
            if quat_norm > 0:
                filtered[i, 3:7] /= quat_norm
        
        return filtered

    def _compute_t2_per_experiment(self):
        """Compute optimal T2 for each experiment using SVD-based rigid registration.
        
        Expert recommendation: T2 (rigid transform between NaviTracker and 5-spheres)
        cannot be properly "averaged" - we need to find the optimal rigid transform that
        best maps witness points from frame1 to frame2.
        
        Method: Generate witness point clouds in both frames (origin + axis points), then
        use SVD to find the optimal rotation + translation that minimizes squared error.
        
        Creates:
        - self.t2_lookup: Dict mapping experiment name -> optimal T2 tensor (7DOF)
        - self.experiment_indices: Integer tensor for fast batch lookup
        
        Uses caching: If t2_avg_cache table exists and is not empty, loads from cache.
        Otherwise, computes T2 values and saves to cache for future runs.
        """
        from ndi_bias_correction.geometrics import transform_point_quat, quaternion_to_rotation_matrix, rotation_matrix_to_quaternion
        
        # Try to load from cache first
        cached_data = self._load_t2_cache()
        if cached_data is not None:
            self.t2_lookup, self.experiment_indices = cached_data
            print(f"Loaded T2_avg from cache for {len(self.t2_lookup)} experiments")
            print(f"  Experiment indices shape: {self.experiment_indices.shape}")
            return
        
        # Cache miss - compute T2 values
        print(f"\nComputing per-experiment T2 using SVD-based rigid registration...")
        
        # Generate witness point cloud (origin + unit vectors on each axis)
        # Distance from origin configurable
        witness_distance = config.t2_witness_point_distance  # mm
        witness_points_local = torch.tensor([
            [0.0, 0.0, 0.0],  # Origin
            [witness_distance, 0.0, 0.0],  # X axis
            [0.0, witness_distance, 0.0],  # Y axis
            [0.0, 0.0, witness_distance],  # Z axis
        ], dtype=torch.float32, device=self.device)
        
        # Get unique experiment names
        unique_experiments = list(set(self.experiment_names))
        unique_experiments.sort()  # For reproducibility
        
        # Create experiment name -> index mapping
        exp_to_idx = {name: idx for idx, name in enumerate(unique_experiments)}
        self.experiment_indices = torch.tensor(
            [exp_to_idx[name] for name in self.experiment_names],
            dtype=torch.int64,
            device=self.device
        )
        
        # Compute optimal T2 for each experiment using SVD
        self.t2_lookup = {}
        total_static = 0
        total_movement = 0
        residuals = []  # Track residuals for summary
        
        for exp_name in unique_experiments:
            # Get mask for this experiment
            exp_mask_list = [name == exp_name for name in self.experiment_names]
            exp_mask = torch.tensor(exp_mask_list, dtype=torch.bool, device=self.device)
            
            # Filter for static positions only (Position >= 0)
            static_mask = exp_mask & (self.positions >= 0)
            n_static = static_mask.sum().item()
            n_movement = exp_mask.sum().item() - n_static
            
            total_static += n_static
            total_movement += n_movement
            
            if n_static < 4:
                # Safety: Need at least 4 samples for reliable SVD (4 witness points)
                print(f"  WARNING: {exp_name} has only {n_static} static samples, using all {exp_mask.sum().item()} samples")
                static_mask = exp_mask  # Fallback to all positions
                n_static = static_mask.sum().item()
            
            # Extract T2 measurements (RELATIVE transforms) for this experiment's static positions
            # CRITICAL: Use unfiltered relative transform, not filtered absolute pose!
            t2_static = self.spheres_in_navitracker_unfiltered[static_mask]  # Shape: (n_static, 7)
            t2_trans = t2_static[:, :3]  # Shape: (n_static, 3)
            t2_quat = t2_static[:, 3:7]  # Shape: (n_static, 4)
            
            # Transform witness points using each measured T2 to build point clouds
            # Source cloud: witness points in local frame (same for all measurements)
            # Target cloud: witness points transformed by each T2 measurement
            n_points = witness_points_local.shape[0]
            
            # Build source point cloud (replicate witness points for all measurements)
            source_points = witness_points_local.unsqueeze(0).expand(n_static, -1, -1)  # (n_static, n_points, 3)
            source_points = source_points.reshape(-1, 3)  # (n_static * n_points, 3)
            
            # Build target point cloud by transforming witness points with each T2
            target_points_list = []
            for i in range(n_static):
                # Transform each witness point using this T2 measurement
                transformed = transform_point_quat(
                    witness_points_local, 
                    t2_trans[i].unsqueeze(0).expand(n_points, -1),  # Broadcast translation
                    t2_quat[i]  # Quaternion applies to all points
                )
                target_points_list.append(transformed)
            
            target_points = torch.cat(target_points_list, dim=0)  # (n_static * n_points, 3)
            
            # Now find optimal rigid transform from source_points to target_points using SVD
            # This is the Kabsch algorithm / Procrustes analysis
            
            # 1. Center both point clouds
            source_centroid = source_points.mean(dim=0)
            target_centroid = target_points.mean(dim=0)
            
            source_centered = source_points - source_centroid
            target_centered = target_points - target_centroid
            
            # 2. Compute cross-covariance matrix H = source^T * target
            H = source_centered.T @ target_centered  # (3, 3)
            
            # 3. SVD: H = U * S * V^T
            U, S, Vh = torch.linalg.svd(H)
            V = Vh.T
            
            # 4. Compute optimal rotation matrix R = V * U^T
            R = V @ U.T
            
            # 5. Handle reflection case (det(R) = -1)
            if torch.det(R) < 0:
                V[:, -1] *= -1  # Flip last column of V
                R = V @ U.T
            
            # 6. Compute optimal translation t = target_centroid - R * source_centroid
            t = target_centroid - R @ source_centroid
            
            # 7. Convert rotation matrix to quaternion
            q = rotation_matrix_to_quaternion(R)
            
            # Store as 7DOF tensor (translation + quaternion)
            t2_optimal = torch.cat([t, q])
            self.t2_lookup[exp_name] = t2_optimal
            
            # Compute residual error to report quality
            transformed_source = (R @ source_centered.T).T + target_centroid
            residual = torch.norm(transformed_source - target_points, dim=1).mean()
            
            # Store residual for summary (don't print per-experiment)
            residuals.append(residual.item())
            
            # Only print warnings for problematic experiments
            if n_static < 10:
                print(f"  WARNING: {exp_name} has only {n_static} static samples")
            if residual > 1.0:
                print(f"  WARNING: {exp_name} has high residual={residual:.4f}mm")
        
        # Print summary statistics instead of per-experiment details
        residuals_tensor = torch.tensor(residuals)
        print(f"Computed optimal T2 for {len(self.t2_lookup)} experiments using SVD")
        print(f"  Static samples: {total_static}, Movement samples: {total_movement}")
        print(f"  Residual: mean={residuals_tensor.mean():.4f}mm, median={residuals_tensor.median():.4f}mm, max={residuals_tensor.max():.4f}mm")
        print(f"  Experiment indices shape: {self.experiment_indices.shape}")
        
        # Save to cache for future runs
        self._save_t2_cache(self.t2_lookup, self.experiment_indices)
        print(f"Saved T2_avg to cache")

    def _load_t2_cache(self) -> tuple[dict, torch.Tensor] | None:
        """Load T2 lookup and experiment indices from cache.
        
        Returns:
            Tuple of (t2_lookup dict, experiment_indices tensor) if cache exists, None otherwise
        """
        # Import here to avoid circular dependency
        import ndi_bias_correction.storage_sqlite
        
        storage = create_storage()
        
        # Check if cache table exists and has data
        if not storage.cache_table_exists("t2_avg_cache"):
            storage.close()
            return None
        
        cache_rows = storage.load_from_cache("t2_avg_cache")
        storage.close()
        
        if not cache_rows:
            return None
        
        # Deserialize the cached data
        # Each row should have: experiment_name, t2_tensor (blob), experiment_index
        t2_lookup = {}
        exp_name_to_idx = {}
        
        for row in cache_rows:
            exp_name = row["experiment_name"]
            t2_blob = row["t2_tensor"]
            exp_idx = row["experiment_index"]
            
            # Decompress and deserialize tensor
            t2_array = pickle.loads(zlib.decompress(t2_blob))
            t2_tensor = torch.tensor(t2_array, dtype=torch.float32, device=self.device)
            
            t2_lookup[exp_name] = t2_tensor
            exp_name_to_idx[exp_name] = exp_idx
        
        # Reconstruct experiment_indices tensor
        # Map each sample's experiment name to its index
        experiment_indices = torch.tensor(
            [exp_name_to_idx[name] for name in self.experiment_names],
            dtype=torch.int64,
            device=self.device
        )
        
        return t2_lookup, experiment_indices
    
    def _save_t2_cache(self, t2_lookup: dict, experiment_indices: torch.Tensor):
        """Save T2 lookup and experiment indices to cache.
        
        Args:
            t2_lookup: Dict mapping experiment name -> T2 tensor (7DOF)
            experiment_indices: Tensor mapping sample index -> experiment index
            
        Note: Includes retry logic for Ray Tune parallel trials where multiple
        processes might try to write cache simultaneously.
        """
        # Import here to avoid circular dependency
        import ndi_bias_correction.storage_sqlite
        import time
        import sqlite3
        
        storage = create_storage()
        
        # Create cache table if it doesn't exist
        if not storage.cache_table_exists("t2_avg_cache"):
            cache_schema = {
                "experiment_name": "TEXT PRIMARY KEY",
                "t2_tensor": "BLOB",  # Compressed pickle of tensor
                "experiment_index": "INTEGER",
                "residual_mm": "REAL",  # For debugging/validation
            }
            try:
                storage.create_cache_table("t2_avg_cache", cache_schema)
            except sqlite3.OperationalError as e:
                # Another process might have created it simultaneously
                if "already exists" not in str(e).lower():
                    raise
        
        # Check if cache already has data (another Ray Tune trial might have written it)
        existing_cache = storage.load_from_cache("t2_avg_cache")
        if existing_cache and len(existing_cache) > 0:
            # Cache already populated by another process - no need to write
            storage.close()
            return
        
        # Clear existing cache before writing new data (with retry for concurrency)
        max_retries = 3
        for attempt in range(max_retries):
            try:
                storage.clear_cache_table("t2_avg_cache")
                break
            except sqlite3.OperationalError as e:
                if attempt == max_retries - 1:
                    # Last attempt failed - another process is probably writing
                    # Check if cache is now populated and skip if so
                    existing_cache = storage.load_from_cache("t2_avg_cache")
                    if existing_cache and len(existing_cache) > 0:
                        storage.close()
                        return
                    raise  # Re-raise if cache still empty
                time.sleep(0.5 * (attempt + 1))  # Exponential backoff
        
        # Get unique experiment names and their indices
        unique_experiments = list(set(self.experiment_names))
        unique_experiments.sort()
        exp_to_idx = {name: idx for idx, name in enumerate(unique_experiments)}
        
        # Save each experiment's T2 (with retry on conflicts)
        for exp_name in unique_experiments:
            t2_tensor = t2_lookup[exp_name]
            
            # Serialize tensor (compress to save space)
            t2_array = t2_tensor.cpu().numpy()
            t2_blob = zlib.compress(pickle.dumps(t2_array))
            
            # Compute residual for this experiment (for validation)
            # Use translation norm as a simple metric
            residual = float(torch.norm(t2_tensor[:3]).item())
            
            row_data = {
                "experiment_name": exp_name,
                "t2_tensor": t2_blob,
                "experiment_index": exp_to_idx[exp_name],
                "residual_mm": residual,
            }
            
            for attempt in range(max_retries):
                try:
                    storage.save_to_cache("t2_avg_cache", row_data)
                    break
                except sqlite3.IntegrityError:
                    # PRIMARY KEY conflict - another process wrote this row
                    # This is OK, skip this experiment
                    break
                except sqlite3.OperationalError as e:
                    if attempt == max_retries - 1:
                        raise
                    time.sleep(0.1 * (attempt + 1))
        
        storage.close()
        
        storage.close()

    def _apply_noise_filtering(self):
        """Apply noise filtering to raw measurements.
        
        This method filters the data AFTER T2 computation, so T2 uses unfiltered measurements.
        
        Filtering strategy:
        1. Translation columns (x/y/z positions): Savitzky-Golay filter
        2. Rotation columns (quaternions): Sliding window quaternion averaging
        3. Derived features (segments, angles): Will be recomputed from filtered data
        
        After filtering, injects back a fraction of the noise:
            final = filtered + noise_coef * (raw - filtered)
        
        This allows training with realistic but reduced noise.
        
        Note: Stores unfiltered data separately for baseline comparison.
        Experts are used to unfiltered metrics, but network trains on filtered data.
        """
        from ndi_bias_correction.geometrics import filter_translations_savgol, filter_quaternions_window_avg
        
        print(f"\nApplying noise filtering:")
        print(f"  Savgol window={config.savgol_window_size}, polyorder={config.savgol_polyorder}")
        print(f"  Quaternion window={config.quaternion_avg_window_size}")
        print(f"  Noise injection coefficient={config.noise_injection_coef}")
        
        # Store unfiltered data for baseline comparison
        # IMPORTANT: Do NOT filter ground truth transforms (targets and t2_measured)!
        # Filtering them independently destroys their geometric relationship: T3 = T1 × T2
        # T2_avg is optimized for the unfiltered noise pattern.
        # When we filter T1 and T3 separately, they no longer satisfy T3 ≈ T1 × T2_avg
        # Unit test proves this: filtering increases baseline from 6mm to 48mm (8x worse!)
        # 
        # Instead, we keep ground truth transforms UNFILTERED and only filter input features.
        # The network learns to correct noise in unfiltered ground truth data.
        self.targets_unfiltered = self.targets.clone()
        self.t2_measured_unfiltered = self.t2_measured.clone()  # T3 unfiltered (historical naming)
        
        print("  Skipping filtering of ground truth transforms (targets, t2_measured)")
        print("  Reason: Filtering T1 and T3 independently destroys geometric consistency")
        print("  Network will learn from unfiltered ground truth data")
        
        # TODO: Filter INPUT FEATURES ONLY (not ground truth transforms)
        # Input features to filter:
        #   - Marker positions (marker1/2/3.x/y/z) - use Savgol
        #   - Angles (angle_marker*/sensor*) - use Savgol
        #   - Recompute segments from filtered markers
        # This is complex because inputs tensor has face-expanded columns.
        # For now, we train on completely unfiltered data.
        # Implementation needed:
        #   1. Extract marker x/y/z columns from inputs (accounting for face expansion)
        #   2. Filter with Savgol
        #   3. Recompute segments from filtered markers
        #   4. Filter angle columns with Savgol
        #   5. Reconstruct inputs tensor with filtered values
        
        print(f"  Filtering disabled for ground truth transforms")
        print(f"  Note: Input features (markers, angles) not yet filtered (TODO)")

    def to_device(self, device: str):
        """Move all data to specified device (CPU or GPU).
        
        Call this after load_data() to move preprocessed data to GPU for training.
        This avoids repeated CPU→GPU transfers during training.
        
        Args:
            device: Target device ('cpu' or 'cuda')
        """
        if not self.data_loaded:
            raise RuntimeError("Must call load_data() before to_device()")
        
        print(f"Moving data from {self.device} to {device}...")
        import time
        t1 = time.time()
        
        self.inputs = self.inputs.to(device)
        self.targets = self.targets.to(device)
        self.t2_measured = self.t2_measured.to(device)
        self.correction_scale = self.correction_scale.to(device)
        self.positions = self.positions.to(device)
        self.experiment_indices = self.experiment_indices.to(device)
        # Move t2_lookup values to device
        self.t2_lookup = {name: t2.to(device) for name, t2 in self.t2_lookup.items()}
        self.device = device
        
        t2 = time.time()
        print(f"  Data transfer complete ({t2-t1:.2f}s)")

    def get_batch(self, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Get a batch of data by indices.

        Args:
            indices: Tensor of indices to retrieve

        Returns:
            Tuple of (batch_inputs, batch_targets) as torch tensors
        """
        if not self.data_loaded:
            self.load_data()

        return self.inputs[indices], self.targets[indices]

    def get_random_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Get a random batch of data.

        Args:
            batch_size: Number of samples in the batch

        Returns:
            Tuple of (batch_inputs, batch_targets) as torch tensors
        """
        if not self.data_loaded:
            self.load_data()

        indices = torch.randperm(self.num_samples, device=self.device)[:batch_size]
        return self.get_batch(indices)

    def get_all_data(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Get all data as a single batch.

        Returns:
            Tuple of (all_inputs, all_targets) as torch tensors
        """
        if not self.data_loaded:
            self.load_data()

        return self.inputs, self.targets

    def split_train_validation(
        self, validation_split: float = 0.2
    ) -> tuple[NDIDataset, NDIDataset]:
        """Split dataset into training and validation sets.

        Args:
            validation_split: Fraction of data to use for validation (0.0 to 1.0)

        Returns:
            Tuple of (train_dataset, val_dataset)
        """
        if not self.data_loaded:
            self.load_data()

        # Shuffle indices with fixed seed for reproducibility
        generator = torch.Generator(device=self.device)
        generator.manual_seed(42)
        indices = torch.randperm(self.num_samples, device=self.device, generator=generator)
        split_idx = int(self.num_samples * (1 - validation_split))

        train_indices = indices[:split_idx]
        val_indices = indices[split_idx:]

        # Create train dataset
        train_dataset = NDIDataset(self.database_path, self.test_id, self.device)
        train_dataset.inputs = self.inputs[train_indices].contiguous()  # Ensure contiguous memory
        train_dataset.t2_measured = self.t2_measured[train_indices].contiguous()
        train_dataset.targets = self.targets[train_indices].contiguous()
        train_dataset.correction_scale = self.correction_scale
        train_dataset.positions = self.positions[train_indices].contiguous()
        train_dataset.experiment_indices = self.experiment_indices[train_indices].contiguous()
        train_dataset.t2_lookup = self.t2_lookup  # Shared reference (dict is not split)
        train_dataset.num_samples = len(train_indices)
        train_dataset.data_loaded = True
        train_dataset.device = self.device
        
        # Copy unfiltered data if available (for baseline comparison)
        if hasattr(self, 'targets_unfiltered'):
            train_dataset.targets_unfiltered = self.targets_unfiltered[train_indices].contiguous()
        if hasattr(self, 't2_measured_unfiltered'):
            train_dataset.t2_measured_unfiltered = self.t2_measured_unfiltered[train_indices].contiguous()

        # Create validation dataset
        val_dataset = NDIDataset(self.database_path, self.test_id, self.device)
        val_dataset.inputs = self.inputs[val_indices].contiguous()  # Ensure contiguous memory
        val_dataset.t2_measured = self.t2_measured[val_indices].contiguous()
        val_dataset.targets = self.targets[val_indices].contiguous()
        val_dataset.correction_scale = self.correction_scale
        val_dataset.positions = self.positions[val_indices].contiguous()
        val_dataset.experiment_indices = self.experiment_indices[val_indices].contiguous()
        val_dataset.t2_lookup = self.t2_lookup  # Shared reference (dict is not split)
        val_dataset.num_samples = len(val_indices)
        val_dataset.data_loaded = True
        val_dataset.device = self.device
        
        # Copy unfiltered data if available (for baseline comparison)
        if hasattr(self, 'targets_unfiltered'):
            val_dataset.targets_unfiltered = self.targets_unfiltered[val_indices].contiguous()
        if hasattr(self, 't2_measured_unfiltered'):
            val_dataset.t2_measured_unfiltered = self.t2_measured_unfiltered[val_indices].contiguous()

        print(
            f"Split data: {train_dataset.num_samples} training, {val_dataset.num_samples} validation"
        )
        
        # Diagnostic: Check memory contiguity
        print(f"Train dataset contiguity:")
        print(f"  inputs: {train_dataset.inputs.is_contiguous()}")
        print(f"  t2_measured: {train_dataset.t2_measured.is_contiguous()}")
        print(f"  targets: {train_dataset.targets.is_contiguous()}")

        return train_dataset, val_dataset

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        if not self.data_loaded:
            self.load_data()
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get a single sample by index.

        Args:
            idx: Index of the sample

        Returns:
            Tuple of (input, t2_measured, target, experiment_index) as torch tensors
            - input: Raw measurements and features (network input)
            - t2_measured: T3 (HISTORICAL NAMING - actually spheres in camera absolute pose)
            - target: T1 (NaviTracker pose to predict)
            - experiment_index: Integer index for looking up T2_avg in loss function
        """
        if not self.data_loaded:
            import os
            print(f"⚠️  WARNING: __getitem__ called but data not loaded! (PID: {os.getpid()})")
            self.load_data()

        return self.inputs[idx], self.t2_measured[idx], self.targets[idx], self.experiment_indices[idx]

    def close(self):
        """Close storage connection."""
        if hasattr(self, "storage"):
            self.storage.close()

    def __del__(self):
        """Cleanup on deletion."""
        self.close()


def create_batch_generator(dataset: NDIDataset, batch_size: int, shuffle: bool = True):
    """Create a generator that yields batches of data as torch tensors.

    Args:
        dataset: NDIDataset to generate batches from
        batch_size: Size of each batch
        shuffle: Whether to shuffle data at the start of each epoch

    Yields:
        Tuple of (batch_inputs, batch_targets) as torch tensors
    """
    if not dataset.data_loaded:
        dataset.load_data()

    num_samples = len(dataset)
    indices = torch.arange(num_samples, device=dataset.device)

    if shuffle:
        indices = indices[torch.randperm(num_samples, device=dataset.device)]

    for start_idx in range(0, num_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        batch_indices = indices[start_idx:end_idx]
        yield dataset.get_batch(batch_indices)
