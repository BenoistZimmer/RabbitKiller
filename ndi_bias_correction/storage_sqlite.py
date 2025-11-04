"""
SQLite database implementation of the storage interface.

Handles all SQLite-specific operations for storing and retrieving NDI measurements.
This module auto-registers the SQLiteStorage backend when imported.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from ndi_bias_correction.storage import StorageInterface, register_storage_backend


class SQLiteStorage(StorageInterface):
    """SQLite database implementation of storage interface."""

    def __init__(self, database_path: str, column_names: list[str]):
        """Initialize SQLite storage.

        Args:
            database_path: Path to SQLite database file
            column_names: List of column names for the table schema
        """
        self.db_path = Path(database_path)
        self.column_names = column_names
        self.cnx = sqlite3.connect(str(self.db_path))
        self._create_tables()

    def _create_tables(self):
        """Create the database schema if it doesn't exist."""
        create_table_sql = (
            "CREATE TABLE IF NOT EXISTS plate_tests_data ("
            + ",\r\n".join([f'"{col}" REAL' for col in self.column_names])
            + ")"
        )

        with self.cnx:
            self.cnx.execute(create_table_sql)

    def add_measurements(self, measurements: list[dict[str, Any]]) -> int:
        """Add measurements to the database.

        Args:
            measurements: List of measurement dictionaries

        Returns:
            Number of measurements inserted
        """
        insert_sql = (
            "INSERT INTO plate_tests_data ("
            + ", ".join([f'"{col}"' for col in self.column_names])
            + ") VALUES ("
            + "?," * (len(self.column_names) - 1)
            + "?)"
        )

        rows = []
        for m in measurements:
            row = [m[key] for key in self.column_names]
            rows.append(row)

        with self.cnx:
            self.cnx.executemany(insert_sql, rows)

        return len(rows)

    def get_all_measurements(self, columns: list[str] | None = None) -> list[tuple]:
        """Get all measurements from database.

        Args:
            columns: Optional list of column names to retrieve. If None, get all columns.

        Returns:
            List of tuples containing measurement data
        """
        if columns is None:
            col_str = "*"
        else:
            # Use double quotes for column identifiers in SQL
            col_str = ", ".join([f'"{col}"' for col in columns])

        query = f"SELECT {col_str} FROM plate_tests_data"
        cursor = self.cnx.execute(query)
        return cursor.fetchall()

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
        if columns is None:
            col_str = "*"
        else:
            # Use double quotes for column identifiers in SQL
            col_str = ", ".join([f'"{col}"' for col in columns])

        # Use double quotes for column identifier in WHERE clause
        query = f'SELECT {col_str} FROM plate_tests_data WHERE "{filter_col}" = ?'
        cursor = self.cnx.execute(query, (filter_val,))
        return cursor.fetchall()

    def get_measurement_count(self) -> int:
        """Get total number of measurements in database.

        Returns:
            Count of measurements
        """
        query = "SELECT COUNT(*) FROM plate_tests_data"
        cursor = self.cnx.execute(query)
        return cursor.fetchone()[0]

    def get_column_names(self) -> list[str]:
        """Get list of all column names in database.

        Returns:
            List of column name strings
        """
        return self.column_names.copy()

    def close(self):
        """Close the database connection."""
        if self.cnx:
            self.cnx.close()


# Auto-register this backend when module is imported
register_storage_backend("sqlite", SQLiteStorage)
