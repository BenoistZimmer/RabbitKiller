"""
Storage module for NDI measurements.

This module provides an abstract factory for creating storage instances
and defines the column schema used across the application.

Storage backends register themselves by calling register_storage_backend().
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ndi_bias_correction.config import config


class ColumnUsage(Enum):
    """How a column is used in the data pipeline."""
    CSV_INPUT = "csv_input"  # Column appears in CSV files
    DATABASE = "database"  # Column stored in database
    NETWORK_INPUT = "network_input"  # Used as network input feature
    LOSS_COMPUTATION = "loss_computation"  # Used in loss function (not network input/output)
    FACE_DEPENDENT = "face_dependent"  # Needs one-hot encoding by face_num
    VALIDATION_METRIC = "validation_metric"  # Used for computing validation metrics


@dataclass(frozen=True)
class ColumnDefinition:
    """Definition of a data column with its usage flags.
    
    Attributes:
        name: Column name as it appears in CSV/database
        in_csv: Column exists in CSV input files
        in_database: Column is stored in database
        is_network_input: Used as input feature to neural network
        for_loss_computation: Used in loss function computation (not network input/output)
        is_face_dependent: Value depends on face_num (needs expansion per face)
        for_validation: Used in validation metrics
        is_derived: Computed from other columns (vs directly measured)
        derived_from: Source column names if is_derived=True
        description: Human-readable description of the column
    """
    name: str
    in_csv: bool = True
    in_database: bool = True
    is_network_input: bool = False
    for_loss_computation: bool = False
    is_face_dependent: bool = False
    for_validation: bool = False
    is_derived: bool = False
    derived_from: tuple[str, ...] = ()
    description: str = ""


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
    
    @abstractmethod
    def cache_table_exists(self, table_name: str) -> bool:
        """Check if a cache table exists.
        
        Args:
            table_name: Name of the cache table
            
        Returns:
            True if table exists, False otherwise
        """
    
    @abstractmethod
    def create_cache_table(self, table_name: str, columns: dict[str, str]):
        """Create a cache table with specified schema.
        
        Args:
            table_name: Name of the cache table to create
            columns: Dictionary mapping column names to SQL types (e.g., {'id': 'INTEGER', 'data': 'BLOB'})
        """
    
    @abstractmethod
    def clear_cache_table(self, table_name: str):
        """Clear all data from a cache table.
        
        Args:
            table_name: Name of the cache table to clear
        """
    
    @abstractmethod
    def drop_cache_table(self, table_name: str):
        """Drop a cache table entirely.
        
        Args:
            table_name: Name of the cache table to drop
        """
    
    @abstractmethod
    def save_to_cache(self, table_name: str, data: dict[str, Any]):
        """Save data to a cache table.
        
        Args:
            table_name: Name of the cache table
            data: Dictionary mapping column names to values
        """
    
    @abstractmethod
    def load_from_cache(self, table_name: str) -> list[dict[str, Any]]:
        """Load all data from a cache table.
        
        Args:
            table_name: Name of the cache table
            
        Returns:
            List of dictionaries, one per row
        """

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# Column schema definition
# Each column is defined with its usage across the pipeline
COLUMN_SCHEMA = [
    # Metadata columns (CSV only, not stored) or grouping columns
    ColumnDefinition("Timestamp", in_csv=True, in_database=False, is_network_input=False, 
                    description="Timestamp of measurement"),
    ColumnDefinition("Visibility", in_csv=True, in_database=False, is_network_input=False,
                    description="Marker visibility flag"),
    ColumnDefinition("Position", in_csv=True, in_database=True, is_network_input=False,
                    description="Position indicator: -1 for 'In movement', 0-53 for static positions"),
    ColumnDefinition("experiment_name", in_csv=False, in_database=True, is_network_input=False,
                    description="Experiment name derived from CSV filename for T2 grouping"),
    
    # Basic measurements (network inputs)
    ColumnDefinition("RMS", is_network_input=True, description="NDI instantaneous RMS of the NaviTrackER"),
    ColumnDefinition("raw_pos.x(mm)", is_network_input=True, for_validation=True, description="Raw X position"),
    ColumnDefinition("raw_pos.y(mm)", is_network_input=True, for_validation=True, description="Raw Y position"),
    ColumnDefinition("raw_pos.z(mm)", is_network_input=True, for_validation=True, description="Raw Z position"),
    ColumnDefinition("raw_rot.Qw(rad)", is_network_input=True, for_validation=True, description="Raw rotation quaternion W"),
    ColumnDefinition("raw_rot.Qx(rad)", is_network_input=True, for_validation=True, description="Raw rotation quaternion X"),
    ColumnDefinition("raw_rot.Qy(rad)", is_network_input=True, for_validation=True, description="Raw rotation quaternion Y"),
    ColumnDefinition("raw_rot.Qz(rad)", is_network_input=True, for_validation=True, description="Raw rotation quaternion Z"),
    
    # Face identifier (used for one-hot encoding, not a direct input)
    ColumnDefinition("face_num", is_network_input=False, 
                    description="Face number (1-3) determining which markers are active"),
    
    # Marker positions (face-dependent: need one-hot encoding by face)
    ColumnDefinition("marker1.x(mm)", is_network_input=True, is_face_dependent=True, description="Marker 1 X position"),
    ColumnDefinition("marker1.y(mm)", is_network_input=True, is_face_dependent=True, description="Marker 1 Y position"),
    ColumnDefinition("marker1.z(mm)", is_network_input=True, is_face_dependent=True, description="Marker 1 Z position"),
    ColumnDefinition("marker2.x(mm)", is_network_input=True, is_face_dependent=True, description="Marker 2 X position"),
    ColumnDefinition("marker2.y(mm)", is_network_input=True, is_face_dependent=True, description="Marker 2 Y position"),
    ColumnDefinition("marker2.z(mm)", is_network_input=True, is_face_dependent=True, description="Marker 2 Z position"),
    ColumnDefinition("marker3.x(mm)", is_network_input=True, is_face_dependent=True, description="Marker 3 X position"),
    ColumnDefinition("marker3.y(mm)", is_network_input=True, is_face_dependent=True, description="Marker 3 Y position"),
    ColumnDefinition("marker3.z(mm)", is_network_input=True, is_face_dependent=True, description="Marker 3 Z position"),
    
    # T2 transform: 5-spheres position in NaviTracker frame (used in loss, not network input)
    ColumnDefinition("4spheres-ForS6-B_05Feb25_witness_inSIZE_Tx", 
                    for_loss_computation=True, description="T2 translation X"),
    ColumnDefinition("4spheres-ForS6-B_05Feb25_witness_inSIZE_Ty",
                    for_loss_computation=True, description="T2 translation Y"),
    ColumnDefinition("4spheres-ForS6-B_05Feb25_witness_inSIZE_Tz",
                    for_loss_computation=True, description="T2 translation Z"),
    ColumnDefinition("4spheres-ForS6-B_05Feb25_witness_inSIZE_Qw",
                    for_loss_computation=True, description="T2 quaternion W"),
    ColumnDefinition("4spheres-ForS6-B_05Feb25_witness_inSIZE_Qx",
                    for_loss_computation=True, description="T2 quaternion X"),
    ColumnDefinition("4spheres-ForS6-B_05Feb25_witness_inSIZE_Qy",
                    for_loss_computation=True, description="T2 quaternion Y"),
    ColumnDefinition("4spheres-ForS6-B_05Feb25_witness_inSIZE_Qz",
                    for_loss_computation=True, description="T2 quaternion Z"),
    
    # Geometric features (face-dependent: distance between markers depends on which face)
    # These are derived from marker positions
    ColumnDefinition("segment12", is_network_input=True, is_face_dependent=True, is_derived=True,
                    derived_from=("marker1.x(mm)", "marker1.y(mm)", "marker1.z(mm)", 
                                 "marker2.x(mm)", "marker2.y(mm)", "marker2.z(mm)"),
                    description="Distance between marker 1 and 2"),
    ColumnDefinition("segment23", is_network_input=True, is_face_dependent=True, is_derived=True,
                    derived_from=("marker2.x(mm)", "marker2.y(mm)", "marker2.z(mm)",
                                 "marker3.x(mm)", "marker3.y(mm)", "marker3.z(mm)"),
                    description="Distance between marker 2 and 3"),
    ColumnDefinition("segment13", is_network_input=True, is_face_dependent=True, is_derived=True,
                    derived_from=("marker1.x(mm)", "marker1.y(mm)", "marker1.z(mm)",
                                 "marker3.x(mm)", "marker3.y(mm)", "marker3.z(mm)"),
                    description="Distance between marker 1 and 3"),
    
    # Angle measurements (face-dependent: angles depend on which markers are active)
    # These are derived from marker positions and sensor geometry
    ColumnDefinition("angle marker1/sensor1(deg)", is_network_input=True, is_face_dependent=True, is_derived=True,
                    derived_from=("marker1.x(mm)", "marker1.y(mm)", "marker1.z(mm)"),
                    description="Angle between marker 1 and sensor 1"),
    ColumnDefinition("angle marker2/sensor1(deg)", is_network_input=True, is_face_dependent=True, is_derived=True,
                    derived_from=("marker2.x(mm)", "marker2.y(mm)", "marker2.z(mm)"),
                    description="Angle between marker 2 and sensor 1"),
    ColumnDefinition("angle marker3/sensor1(deg)", is_network_input=True, is_face_dependent=True, is_derived=True,
                    derived_from=("marker3.x(mm)", "marker3.y(mm)", "marker3.z(mm)"),
                    description="Angle between marker 3 and sensor 1"),
    ColumnDefinition("angle marker1/sensor2(deg)", is_network_input=True, is_face_dependent=True, is_derived=True,
                    derived_from=("marker1.x(mm)", "marker1.y(mm)", "marker1.z(mm)"),
                    description="Angle between marker 1 and sensor 2"),
    ColumnDefinition("angle marker2/sensor2(deg)", is_network_input=True, is_face_dependent=True, is_derived=True,
                    derived_from=("marker2.x(mm)", "marker2.y(mm)", "marker2.z(mm)"),
                    description="Angle between marker 2 and sensor 2"),
    ColumnDefinition("angle marker3/sensor2(deg)", is_network_input=True, is_face_dependent=True, is_derived=True,
                    derived_from=("marker3.x(mm)", "marker3.y(mm)", "marker3.z(mm)"),
                    description="Angle between marker 3 and sensor 2"),
]


# Helper functions to query the schema
def get_column_by_name(name: str) -> ColumnDefinition | None:
    """Get column definition by name.
    
    Args:
        name: Column name to look up
        
    Returns:
        ColumnDefinition if found, None otherwise
    """
    for col in COLUMN_SCHEMA:
        if col.name == name:
            return col
    return None


def get_columns_by_usage(**filters) -> list[ColumnDefinition]:
    """Get columns matching specific usage criteria.
    
    Args:
        **filters: Keyword arguments matching ColumnDefinition attributes
                  (e.g., is_network_input=True, is_face_dependent=True)
    
    Returns:
        List of ColumnDefinition objects matching all specified filters
        
    Example:
        # Get all face-dependent network inputs
        cols = get_columns_by_usage(is_network_input=True, is_face_dependent=True)
    """
    result = []
    for col in COLUMN_SCHEMA:
        if all(getattr(col, key) == value for key, value in filters.items()):
            result.append(col)
    return result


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
    if column_names is None:
        column_names = [col.name for col in COLUMN_SCHEMA if col.in_database]

    if storage_backend not in _STORAGE_BACKENDS:
        raise ValueError(
            f"Unknown storage backend: '{storage_backend}'. "
            f"Available backends: {list(_STORAGE_BACKENDS.keys())}. "
            f"Did you forget to import the backend module?"
        )

    backend_class = _STORAGE_BACKENDS[storage_backend]
    return backend_class(database_path=database_path, column_names=column_names)
