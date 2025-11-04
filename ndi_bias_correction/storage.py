"""
Storage module for NDI measurements.

This module provides an abstract factory for creating storage instances
and defines the column schema used across the application.

Storage backends register themselves by calling register_storage_backend().
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ndi_bias_correction.config import config


class StorageInterface(ABC):
    """Abstract interface for measurement data storage."""

    @abstractmethod
    def add_measurements(self, measurements: list[dict[str, Any]]) -> int:
        """Add measurements to storage.

        Args:
            measurements: List of measurement dictionaries

        Returns:
            Number of measurements added
        """

    @abstractmethod
    def get_all_measurements(self, columns: list[str] | None = None) -> list[tuple]:
        """Get all measurements from storage.

        Args:
            columns: Optional list of column names to retrieve. If None, get all columns.

        Returns:
            List of tuples containing measurement data
        """

    @abstractmethod
    def get_measurements_by_filter(
        self, filter_col: str, filter_val: Any, columns: list[str] | None = None
    ) -> list[tuple]:
        """Get measurements filtered by a specific column value.

        Args:
            filter_col: Column name to filter by
            filter_val: Value to filter for
            columns: Optional list of column names to retrieve

        Returns:
            List of tuples containing filtered measurement data
        """

    @abstractmethod
    def get_measurement_count(self) -> int:
        """Get total number of measurements.

        Returns:
            Count of measurements in storage
        """

    @abstractmethod
    def get_column_names(self) -> list[str]:
        """Get list of all column names in storage.

        Returns:
            List of column name strings
        """

    @abstractmethod
    def close(self):
        """Close any open connections/resources."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# Column names for CSV input files
input_col_names = [
    "Timestamp",
    "RMS",
    "Visibility",
    "raw_pos.x(mm)",
    "raw_pos.y(mm)",
    "raw_pos.z(mm)",
    "raw_rot.Qw(rad)",
    "raw_rot.Qx(rad)",
    "raw_rot.Qy(rad)",
    "raw_rot.Qz(rad)",
    "face_num",
    "marker1.x(mm)",
    "marker1.y(mm)",
    "marker1.z(mm)",
    "marker2.x(mm)",
    "marker2.y(mm)",
    "marker2.z(mm)",
    "marker3.x(mm)",
    "marker3.y(mm)",
    "marker3.z(mm)",
    "5spheres-ForS3-05Feb25_witness_inSIZE_Tx",
    "5spheres-ForS3-05Feb25_witness_inSIZE_Ty",
    "5spheres-ForS3-05Feb25_witness_inSIZE_Tz",
    "5spheres-ForS3-05Feb25_witness_inSIZE_Qw",
    "5spheres-ForS3-05Feb25_witness_inSIZE_Qx",
    "5spheres-ForS3-05Feb25_witness_inSIZE_Qy",
    "5spheres-ForS3-05Feb25_witness_inSIZE_Qz",
    "segment12",
    "segment23",
    "segment13",
    "angle marker1/sensor1(deg)",
    "angle marker2/sensor1(deg)",
    "angle marker3/sensor1(deg)",
    "angle marker1/sensor2(deg)",
    "angle marker2/sensor2(deg)",
    "angle marker3/sensor2(deg)",
]

# Columns required for database storage (excludes Timestamp and Visibility)
required_cols = [
    col
    for col in input_col_names
    if "visibility" not in col.lower() and "timestamp" not in col.lower()
]


# Storage backend registry
_STORAGE_BACKENDS: dict[str, type[StorageInterface]] = {}


def register_storage_backend(name: str, backend_class: type[StorageInterface]):
    """Register a storage backend implementation.

    Storage backends should call this function when their module is imported
    to make themselves available to the factory.

    Args:
        name: Name of the backend (e.g., 'sqlite', 'csv')
        backend_class: Class implementing StorageInterface

    Example:
        register_storage_backend("sqlite", SQLiteStorage)
    """
    _STORAGE_BACKENDS[name] = backend_class


def create_storage(
    storage_backend: str = "sqlite",
    database_path: str | None = None,
    column_names: list[str] | None = None,
) -> StorageInterface:
    """Factory function to create storage instances.

    Storage backends must be registered before use via register_storage_backend().
    Import the backend module to trigger registration (e.g., import storage_sqlite).

    Args:
        storage_backend: Type of storage backend ('sqlite', etc.)
        database_path: Path to database/storage (default: from config)
        column_names: Column names for schema (default: required_cols)

    Returns:
        Storage instance of the requested backend type

    Raises:
        ValueError: If storage_backend is not registered
    """
    database_path = database_path or config.database_path
    column_names = column_names or required_cols

    if storage_backend not in _STORAGE_BACKENDS:
        raise ValueError(
            f"Unknown storage backend: '{storage_backend}'. "
            f"Available backends: {list(_STORAGE_BACKENDS.keys())}. "
            f"Did you forget to import the backend module?"
        )

    backend_class = _STORAGE_BACKENDS[storage_backend]
    return backend_class(database_path=database_path, column_names=column_names)
