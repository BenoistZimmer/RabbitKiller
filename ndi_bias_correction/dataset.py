"""
Dataset module for loading training data from storage.

This module provides functionality to load NDI sensor measurement data
from storage (database or files) and prepare it for neural network training.
"""

from __future__ import annotations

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

        # Initialize storage
        self.storage = create_storage(
            storage_backend=storage_backend,
            database_path=self.database_path,
        )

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
        
        # Get column information from schema
        db_columns = [col for col in COLUMN_SCHEMA if col.in_database]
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
                  Columns ordered as in COLUMN_SCHEMA with in_database=True

        Returns:
            Tuple of:
            - Preprocessed tensor with face-specific columns + masks
            - List of mask column indices in the preprocessed tensor
        """
        num_faces = config.num_faces
        
        # Get column order from schema (all columns stored in database)
        db_columns = [col for col in COLUMN_SCHEMA if col.in_database]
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

        # Convert to torch tensors
        data = torch.tensor(rows, dtype=torch.float32, device=self.device)

        # Apply noise filtering if enabled (removes high-frequency measurement noise)
        # IMPORTANT: Must be done BEFORE face-dependent column expansion, but respecting face boundaries
        if config.enable_noise_filter:
            print(f"Applying noise filter by face (window_size={config.noise_filter_window_size})...")
            data = self._apply_noise_filter_by_face(data, config.noise_filter_window_size)
            print(f"Noise filtering complete.")

        # Preprocess: expand face-dependent columns (markers, segments, angles) with masks
        preprocessed_data, mask_col_indices = self._preprocess_face_dependent_columns(data)

        # Find T2 (witness transform) columns in preprocessed data
        # T2 columns are marked with for_loss_computation=True in schema
        t2_columns = get_columns_by_usage(for_loss_computation=True, in_database=True)
        db_columns = [col for col in COLUMN_SCHEMA if col.in_database]
        col_name_to_idx = {col.name: idx for idx, col in enumerate(db_columns)}
        
        # Get original indices of T2 columns (before preprocessing)
        t2_original_indices = [col_name_to_idx[col.name] for col in t2_columns]
        
        # Calculate where T2 columns are in preprocessed data
        # T2 comes after face-dependent columns, which got expanded
        face_dep_cols = get_columns_by_usage(is_face_dependent=True, in_database=True)
        num_face_dep = len(face_dep_cols)
        face_num_idx = col_name_to_idx["face_num"]
        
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
        # This is the measured rigid relationship between the two targets
        self.t2_measured = preprocessed_data[:, witness_start:witness_end].clone()
        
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
        
        # Get indices of validation columns in the original (preprocessed, before T2 removal) data
        db_columns = [col for col in COLUMN_SCHEMA if col.in_database]
        col_name_to_idx = {col.name: idx for idx, col in enumerate(db_columns)}
        validation_indices = [col_name_to_idx[col.name] for col in validation_cols]
        
        # Extract unnormalized raw pose from preprocessed data (before normalization/T2 removal)
        raw_pose_data = preprocessed_data[:, validation_indices].clone()
        
        # CRITICAL: Renormalize quaternions to unit length (raw measurements may not be exactly unit norm)
        # This ensures targets match the quaternion renormalization done during training
        quat_part = raw_pose_data[:, 3:7]
        quat_norm = torch.norm(quat_part, dim=1, keepdim=True)
        raw_pose_data[:, 3:7] = quat_part / quat_norm
        
        self.targets = raw_pose_data
        
        # Correction-scale normalization: scale by expected correction magnitude, not data statistics
        # This makes the network learn corrections in a natural [-1, +1] range
        # Translation: 2mm typical max correction (pessimistic estimate)
        # Quaternion: 0.001 rad typical max correction (~0.057 degrees)
        self.correction_scale = torch.tensor(
            [[2.0, 2.0, 2.0, 0.001, 0.001, 0.001, 0.001]], 
            device=self.device
        )
        
        # Show correction-scale normalization parameters
        print(f"\nTarget (T1) correction-scale normalization:")
        print(f"  Translation scale: [{self.correction_scale[0,0]:.1f}, {self.correction_scale[0,1]:.1f}, {self.correction_scale[0,2]:.1f}] mm")
        print(f"  Quaternion scale: [{self.correction_scale[0,3]:.4f}, {self.correction_scale[0,4]:.4f}, {self.correction_scale[0,5]:.4f}, {self.correction_scale[0,6]:.4f}] rad")
        print(f"  → Network output 1.0 = [{self.correction_scale[0,0]:.1f}, {self.correction_scale[0,1]:.1f}, {self.correction_scale[0,2]:.1f}] mm correction")
        print(f"  → Network learns in natural [-1, +1] range for typical corrections")

        self.num_samples = len(self.inputs)
        self.data_loaded = True

        # Get face-dependent column count for reporting
        face_dep_cols = get_columns_by_usage(is_face_dependent=True, in_database=True)
        num_face_dep = len(face_dep_cols)
        
        print(f"Loaded {self.num_samples} samples from storage")
        print(f"Input shape: {self.inputs.shape} (without T2)")
        print(f"Data stored on: {self.device}")
        print(f"T2 (witness) shape: {self.t2_measured.shape}")
        print(
            f"Expanded face-dependent columns: {config.num_faces} faces × "
            f"(1 mask + {num_face_dep} columns: markers, segments, angles)"
        )
        print(f"Mask columns preserved at indices: {mask_col_indices}")
        print(f"Device: {self.device}")
        
        # Show T2 statistics to understand scale and noise
        t2_trans = self.t2_measured[:, :3]
        t2_quat = self.t2_measured[:, 3:]
        print(f"T2 translation statistics:")
        print(f"  Mean: [{t2_trans.mean(dim=0)[0]:.3f}, {t2_trans.mean(dim=0)[1]:.3f}, {t2_trans.mean(dim=0)[2]:.3f}] mm")
        print(f"  Std:  [{t2_trans.std(dim=0)[0]:.3f}, {t2_trans.std(dim=0)[1]:.3f}, {t2_trans.std(dim=0)[2]:.3f}] mm")
        print(f"  Range: [{t2_trans.min():.1f}, {t2_trans.max():.1f}] mm")
        print(f"T2 rotation statistics:")
        print(f"  Quat std: [{t2_quat.std(dim=0)[0]:.4f}, {t2_quat.std(dim=0)[1]:.4f}, {t2_quat.std(dim=0)[2]:.4f}, {t2_quat.std(dim=0)[3]:.4f}]")

        return self.inputs, self.targets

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

        # Shuffle indices
        indices = torch.randperm(self.num_samples, device=self.device)
        split_idx = int(self.num_samples * (1 - validation_split))

        train_indices = indices[:split_idx]
        val_indices = indices[split_idx:]

        # Create train dataset
        train_dataset = NDIDataset(self.database_path, self.test_id, self.device)
        train_dataset.inputs = self.inputs[train_indices].contiguous()  # Ensure contiguous memory
        train_dataset.t2_measured = self.t2_measured[train_indices].contiguous()
        train_dataset.targets = self.targets[train_indices].contiguous()
        train_dataset.correction_scale = self.correction_scale
        train_dataset.num_samples = len(train_indices)
        train_dataset.data_loaded = True
        train_dataset.device = self.device

        # Create validation dataset
        val_dataset = NDIDataset(self.database_path, self.test_id, self.device)
        val_dataset.inputs = self.inputs[val_indices].contiguous()  # Ensure contiguous memory
        val_dataset.t2_measured = self.t2_measured[val_indices].contiguous()
        val_dataset.targets = self.targets[val_indices].contiguous()
        val_dataset.correction_scale = self.correction_scale
        val_dataset.num_samples = len(val_indices)
        val_dataset.data_loaded = True
        val_dataset.device = self.device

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

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get a single sample by index.

        Args:
            idx: Index of the sample

        Returns:
            Tuple of (input, t2_measured, target) as torch tensors
            - input: Raw measurements and features (network input)
            - t2_measured: T2 transform (5-spheres in NaviTracker frame) for loss function
            - target: Placeholder (not used in geometric consistency loss)
        """
        if not self.data_loaded:
            self.load_data()

        return self.inputs[idx], self.t2_measured[idx], self.targets[idx]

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
