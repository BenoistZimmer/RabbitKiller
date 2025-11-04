"""
Dataset module for loading training data from storage.

This module provides functionality to load NDI sensor measurement data
from storage (database or files) and prepare it for neural network training.
"""

from __future__ import annotations

import torch

from ndi_bias_correction.config import config
from ndi_bias_correction.storage import create_storage


class NDIDataset:
    """Dataset class for NDI sensor bias correction training data.

    Loads data from SQLite database where each row is one observation.
    Database columns contain all fields from csv_inputs.input_col_names excluding Timestamp and Visibility:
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
            storage_backend: Type of storage backend ('sqlite' for now)
        """
        self.database_path = database_path or config.database_path
        self.test_id = test_id
        self.device = device or config.device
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

        # Compute statistics per column
        mean = torch.mean(data, dim=0, keepdim=True)
        std = torch.std(data, dim=0, keepdim=True, unbiased=False)

        # Avoid division by zero for constant columns
        std = torch.where(std < config.eps_model, torch.ones_like(std), std)

        # Normalize: (x - mean) / std
        normalized = (data - mean) / std

        # Restore mask columns to their original binary values (0 or 1)
        # Masks should not be normalized - they're semantic indicators, not measurements
        for mask_idx in mask_col_indices:
            normalized[:, mask_idx] = data[:, mask_idx]

        # Store normalization parameters for later use (inference, denormalization)
        self.data_mean = mean
        self.data_std = std

        return normalized

    def _preprocess_face_markers(self, data: torch.Tensor) -> torch.Tensor:
        """Expand marker columns based on face_num with binary validity masks.

        Each marker column (marker1/2/3.x/y/z) has different physical meaning depending
        on face_num. This expands them into face-specific columns with a binary mask
        that explicitly indicates which face is active.

        For each face, creates:
        - 1 binary mask column (1=valid face, 0=invalid face)
        - 9 marker columns (marker1/2/3.x/y/z)

        Args:
            data: Raw data tensor with shape (num_samples, num_columns)
                  Columns: [0-5: RMS+raw_pos/rot, 6: face_num, 7-15: marker1/2/3.x/y/z,
                           16-22: witness_transform, 23-33: segments+angles]

        Returns:
            Preprocessed tensor with face-specific marker columns + masks
            Shape: (num_samples, expanded_num_columns)
            Layout: [prefix, face1_mask, face1_markers(9), face2_mask, face2_markers(9), ..., suffix]
        """
        num_faces = config.num_faces
        face_num_col = 6  # Index of face_num column
        marker_start_col = 7  # First marker column (marker1.x)
        marker_end_col = 16  # After last marker column (marker3.z is col 15)
        num_marker_cols = 9  # 3 markers × 3 coords
        cols_per_face = 1 + num_marker_cols  # 1 mask + 9 marker columns

        # Extract components
        prefix_cols = data[:, :face_num_col]  # RMS + raw_pos/rot (before face_num)
        face_nums = data[:, face_num_col].long()  # Convert to integer indices
        marker_cols = data[:, marker_start_col:marker_end_col]  # marker1/2/3.x/y/z
        suffix_cols = data[:, marker_end_col:]  # witness_transform + segments + angles

        # Create expanded columns: [mask, 9 marker cols] per face, initialized with 0
        # 0 for inactive faces is now semantically correct (mask=0 means "ignore this")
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
                # Copy marker data
                marker_start = face_start + 1
                marker_end = marker_start + num_marker_cols
                expanded_face_data[i, marker_start:marker_end] = marker_cols[i]

        # Concatenate: prefix + expanded_face_data + suffix (without face_num)
        return torch.cat([prefix_cols, expanded_face_data, suffix_cols], dim=1)

    def load_data(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Load all data from storage into memory as torch tensors.

        The storage contains all columns from csv_inputs.required_cols:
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

        # Preprocess: expand marker columns based on face_num with binary masks
        preprocessed_data = self._preprocess_face_markers(data)

        # After preprocessing, witness transform is at different indices
        # Original: [0-5: prefix, 6: face_num, 7-15: markers, 16-22: witness, 23-33: suffix]
        # New: [0-5: prefix, 6-35: face_data (3 faces × 10 cols/face), 36-42: witness, 43-53: suffix]
        #      Each face has: [mask(1), marker1.x/y/z(3), marker2.x/y/z(3), marker3.x/y/z(3)]
        cols_per_face = 10  # 1 mask + 9 marker columns
        prefix_end = 6
        face_data_start = prefix_end
        face_data_end = face_data_start + (config.num_faces * cols_per_face)
        witness_start = face_data_end
        witness_end = witness_start + 7  # 7DOF witness transform

        # Identify mask column indices (first column of each face group)
        mask_col_indices = [
            face_data_start + (i * cols_per_face) for i in range(config.num_faces)
        ]

        # Normalize data, preserving binary mask columns
        normalized_data = self._normalize_data(preprocessed_data, mask_col_indices)

        self.inputs = normalized_data  # All features with masks + expanded markers
        self.targets = normalized_data[
            :, witness_start:witness_end
        ]  # Witness transform

        self.num_samples = len(self.inputs)
        self.data_loaded = True

        print(f"Loaded {self.num_samples} samples from storage")
        print(f"Input shape: {self.inputs.shape}, Target shape: {self.targets.shape}")
        print(
            f"Expanded markers: {config.num_faces} faces × (1 mask + 9 marker columns)"
        )
        print(f"Mask columns preserved at indices: {mask_col_indices}")
        print(f"Device: {self.device}")

        return self.inputs, self.targets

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
        train_dataset.inputs = self.inputs[train_indices]
        train_dataset.targets = self.targets[train_indices]
        train_dataset.num_samples = len(train_indices)
        train_dataset.data_loaded = True
        train_dataset.device = self.device

        # Create validation dataset
        val_dataset = NDIDataset(self.database_path, self.test_id, self.device)
        val_dataset.inputs = self.inputs[val_indices]
        val_dataset.targets = self.targets[val_indices]
        val_dataset.num_samples = len(val_indices)
        val_dataset.data_loaded = True
        val_dataset.device = self.device

        print(
            f"Split data: {train_dataset.num_samples} training, {val_dataset.num_samples} validation"
        )

        return train_dataset, val_dataset

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        if not self.data_loaded:
            self.load_data()
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Get a single sample by index.

        Args:
            idx: Index of the sample

        Returns:
            Tuple of (input, target) as torch tensors
        """
        if not self.data_loaded:
            self.load_data()

        return self.inputs[idx], self.targets[idx]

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
