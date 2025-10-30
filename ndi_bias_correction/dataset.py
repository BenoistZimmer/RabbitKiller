"""
Dataset module for loading training data from SQLite database.

This module provides functionality to load NDI sensor measurement data
from the database and prepare it for neural network training.
"""

from __future__ import annotations

import sqlite3
import torch

from ndi_bias_correction.config import config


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
    ):
        """Initialize the dataset.

        Args:
            database_path: Path to SQLite database (default: from config)
            test_id: Optional test_id to filter data for specific test
            device: Device to store tensors on - 'cpu' or 'cuda' (default: from config)
        """
        self.database_path = database_path or config.database_path
        self.test_id = test_id
        self.device = device or config.device
        self.data_loaded = False
        self.inputs = None
        self.targets = None
        self.num_samples = 0

    def load_data(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Load all data from database into memory as torch tensors.

        TODO: Currently loads ALL columns from the database. Need to define which columns
        should be used as inputs (features) vs targets (labels) for the neural network.

        The database contains all columns from csv_inputs.required_cols:
        - Raw measurements (RMS, position, rotation, face_num)
        - Marker positions (marker1/2/3.x/y/z)
        - Witness transform (reference ground truth)
        - Geometric features (segments, angles)

        Returns:
            Tuple of (inputs, targets) as torch tensors
            - Currently: inputs = all columns, targets = witness transform columns
        """
        conn = sqlite3.connect(self.database_path)
        cursor = conn.cursor()

        # Load ALL columns - TODO: select specific columns for input/target
        query = "SELECT * FROM plate_tests_data"

        if self.test_id is not None:
            query += f" WHERE frame_id = {self.test_id}"

        cursor.execute(query)
        rows = cursor.fetchall()
        conn.close()

        if not rows:
            raise ValueError(f"No data found in database at {self.database_path}")

        # Convert to torch tensors directly
        data = torch.tensor(rows, dtype=torch.float32, device=self.device)

        # TODO: Define proper input/target column split based on actual use case
        # For now, use all columns as both input and target (placeholder)
        # Witness transform columns are at indices 19-24 (Tx, Ty, Tz, Rz, Ry, Rx)
        self.inputs = data  # All features
        self.targets = data[:, 19:25]  # Witness transform as target

        self.num_samples = len(self.inputs)
        self.data_loaded = True

        print(f"Loaded {self.num_samples} samples from database")
        print(f"Input shape: {self.inputs.shape}, Target shape: {self.targets.shape}")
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
