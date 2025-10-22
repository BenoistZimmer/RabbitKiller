import sqlite3
from pathlib import Path
from .config import config

# TODO: the link between db columns and input_col_names is not very satisfactory
from .csv_inputs import input_col_names


class DatabaseStorage:
    """Handle storage and retrieval of NDI measurements in SQLite database."""

    def __init__(self):
        """Initialize database connection and create tables if needed."""

        self.db_path = Path(config.database_path)
        self.cnx = sqlite3.connect(self.db_path)
        self._create_tables()

    def _create_tables(self):
        """Create the database schema if it doesn't exist."""
        create_table_sql = """
        CREATE TABLE IF NOT EXISTS plate_tests_data (
            xNdi REAL,
            yNdi REAL,
            zNdi REAL,
            RNdi REAL,
            TNdi REAL,
            LNdi REAL,
            xTarget REAL,
            yTarget REAL,
            zTarget REAL,
            RTarget REAL,
            TTarget REAL,
            LTarget REAL,
            loss REAL
        )
        """
        with self.cnx:
            self.cnx.execute(create_table_sql)

    def add_measurements(self, measurements):
        """Add measurements to the database.

        Args:
            measurements (list[dict]): List of measurement dictionaries with keys:
                xNdi, yNdi, zNdi, RNdi, TNdi, LNdi,
                xTarget, yTarget, zTarget, RTarget, TTarget, LTarget, loss

        Returns:
            int: Number of measurements inserted
        """
        insert_sql = """
        INSERT INTO plate_tests_data (
            xNdi, yNdi, zNdi, RNdi, TNdi, LNdi,
            xTarget, yTarget, zTarget, RTarget, TTarget, LTarget,
            loss
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        rows = []
        for m in measurements:
            row = [m[key] for key in input_col_names[1:]]
            rows.append(row)

        with self.cnx:
            self.cnx.executemany(insert_sql, rows)

        return len(rows)

    def get_measurement_count(self):
        """Get total number of measurements in database.

        Returns:
            Integer count of measurements
        """
        query = "SELECT COUNT(*) FROM plate_tests_data"
        cursor = self.cnx.execute(query)
        return cursor.fetchone()[0]

    def get_frame_ids(self):
        """Get list of unique frame_id values in database.

        Returns:
            List of frame_id integers
        """
        query = "SELECT DISTINCT frame_id FROM plate_tests_data ORDER BY frame_id"
        cursor = self.cnx.execute(query)
        return [row[0] for row in cursor.fetchall()]

    def get_measurements_by_frame_id(self, frame_id):
        """Get all measurements for a specific frame_id.

        Args:
            frame_id (int): Test identifier

        Returns:
            list[dict]: List of measurement dictionaries
        """
        query = """
        SELECT frame_id, 
               xNdi, yNdi, zNdi, RNdi, TNdi, LNdi,
               xTarget, yTarget, zTarget, RTarget, TTarget, LTarget,
               loss
        FROM plate_tests_data
        WHERE frame_id = ?
        ORDER BY pk
        """
        cursor = self.cnx.execute(query, (frame_id,))

        measurements = []
        for row in cursor.fetchall():
            measurement = {
                "frame_id": row[0],
                "xNdi": row[1],
                "yNdi": row[2],
                "zNdi": row[3],
                "RNdi": row[4],
                "TNdi": row[5],
                "LNdi": row[6],
                "xTarget": row[7],
                "yTarget": row[8],
                "zTarget": row[9],
                "RTarget": row[10],
                "TTarget": row[11],
                "LTarget": row[12],
                "loss": row[13],
            }
            measurements.append(measurement)

        return measurements

    def close(self):
        """Close the database connection."""
        if self.cnx:
            self.cnx.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
