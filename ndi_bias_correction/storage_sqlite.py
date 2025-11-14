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
    """SQLite database implementation of storage interface.
    
    Configured for high concurrency to support Ray Tune parallel trials:
    - 60 second timeout (vs 5 second default)
    - WAL mode for better read concurrency
    - Immediate locking to reduce conflicts
    """

    def __init__(self, database_path: str, column_names: list[str]):
        """Initialize SQLite storage.

        Args:
            database_path: Path to SQLite database file
            column_names: List of column names for the table schema
        """
        self.db_path = Path(database_path)
        self.column_names = column_names
        
        # Configure for high concurrency (Ray Tune parallel trials)
        # timeout=60.0: Wait up to 60 seconds if database is locked (vs 5 second default)
        # This allows multiple processes to wait for cache writes without crashing
        self.cnx = sqlite3.connect(
            str(self.db_path),
            timeout=60.0,  # Increased from default 5 seconds
            isolation_level="DEFERRED"  # Don't lock until first write (better for reads)
        )
        
        # Enable WAL mode for better concurrency (multiple readers + 1 writer)
        # In WAL mode, readers don't block writers and vice versa
        try:
            self.cnx.execute("PRAGMA journal_mode=WAL")
            self.cnx.execute("PRAGMA synchronous=NORMAL")  # Faster writes, still safe with WAL
        except sqlite3.OperationalError:
            # WAL might not be available on some filesystems (e.g., network drives)
            # Fall back to default journal mode
            pass
        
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
    
    def cache_table_exists(self, table_name: str) -> bool:
        """Check if a cache table exists.
        
        Args:
            table_name: Name of the cache table
            
        Returns:
            True if table exists, False otherwise
        """
        query = "SELECT name FROM sqlite_master WHERE type='table' AND name=?"
        cursor = self.cnx.execute(query, (table_name,))
        return cursor.fetchone() is not None
    
    def create_cache_table(self, table_name: str, columns: dict[str, str]):
        """Create a cache table with specified schema.
        
        Args:
            table_name: Name of the cache table to create
            columns: Dictionary mapping column names to SQL types
        """
        column_defs = ", ".join([f'"{name}" {sql_type}' for name, sql_type in columns.items()])
        create_sql = f"CREATE TABLE IF NOT EXISTS {table_name} ({column_defs})"
        
        with self.cnx:
            self.cnx.execute(create_sql)
    
    def clear_cache_table(self, table_name: str):
        """Clear all data from a cache table.
        
        Args:
            table_name: Name of the cache table to clear
        """
        if self.cache_table_exists(table_name):
            with self.cnx:
                self.cnx.execute(f"DELETE FROM {table_name}")
    
    def drop_cache_table(self, table_name: str):
        """Drop a cache table entirely.
        
        Args:
            table_name: Name of the cache table to drop
        """
        if self.cache_table_exists(table_name):
            with self.cnx:
                self.cnx.execute(f"DROP TABLE {table_name}")
    
    def save_to_cache(self, table_name: str, data: dict[str, Any]):
        """Save data to a cache table (single row).
        
        Args:
            table_name: Name of the cache table
            data: Dictionary mapping column names to values
        """
        columns = list(data.keys())
        placeholders = ", ".join(["?" for _ in columns])
        column_names = ", ".join([f'"{col}"' for col in columns])
        
        insert_sql = f"INSERT INTO {table_name} ({column_names}) VALUES ({placeholders})"
        
        with self.cnx:
            self.cnx.execute(insert_sql, list(data.values()))
    
    def load_from_cache(self, table_name: str) -> list[dict[str, Any]]:
        """Load all data from a cache table.
        
        Args:
            table_name: Name of the cache table
            
        Returns:
            List of dictionaries, one per row
        """
        if not self.cache_table_exists(table_name):
            return []
        
        query = f"SELECT * FROM {table_name}"
        cursor = self.cnx.execute(query)
        
        # Get column names from cursor
        column_names = [desc[0] for desc in cursor.description]
        
        # Convert rows to dictionaries
        rows = cursor.fetchall()
        return [dict(zip(column_names, row)) for row in rows]


# Auto-register this backend when module is imported
register_storage_backend("sqlite", SQLiteStorage)
