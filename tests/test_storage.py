"""Unit tests for storage module and abstract factory pattern."""

import tempfile
import unittest
from pathlib import Path

from ndi_bias_correction.storage import (
    COLUMN_SCHEMA,
    StorageInterface,
    _STORAGE_BACKENDS,
    create_storage,
    get_column_by_name,
    get_columns_by_usage,
    register_storage_backend,
)

# Extract column name lists from schema for backward compatibility in tests
input_col_names = [col.name for col in COLUMN_SCHEMA if col.in_csv]
required_cols = [col.name for col in COLUMN_SCHEMA if col.in_database]


class TestStorageSchema(unittest.TestCase):
    """Test cases for storage schema definitions."""

    def test_input_col_names_count(self):
        """Test that input_col_names has expected number of columns."""
        # Actual count is 36 columns in current schema
        self.assertEqual(len(input_col_names), 36)

    def test_required_cols_excludes_timestamp_and_visibility(self):
        """Test that required_cols excludes Timestamp and Visibility columns."""
        # Actual count is 34 columns after excluding Timestamp and Visibility
        self.assertEqual(len(required_cols), 34)
        self.assertNotIn("Timestamp", required_cols)
        self.assertNotIn("Visibility", required_cols)

        # Verify they exist in input_col_names
        self.assertIn("Timestamp", input_col_names)
        self.assertIn("Visibility", input_col_names)

    def test_required_cols_subset_of_input_cols(self):
        """Test that required_cols is a subset of input_col_names."""
        for col in required_cols:
            self.assertIn(col, input_col_names)

    def test_get_columns_by_usage_face_dependent(self):
        """Test getting face-dependent columns."""
        face_dep_cols = get_columns_by_usage(is_face_dependent=True)
        # 9 markers + 3 segments + 6 angles = 18 columns
        self.assertEqual(len(face_dep_cols), 18)
        
        # Verify all are marked as face-dependent
        for col in face_dep_cols:
            self.assertTrue(col.is_face_dependent)

    def test_get_columns_by_usage_derived(self):
        """Test getting derived columns."""
        derived_cols = get_columns_by_usage(is_derived=True)
        # 3 segments + 6 angles = 9 derived columns
        self.assertEqual(len(derived_cols), 9)
        
        # Verify all have source columns defined
        for col in derived_cols:
            self.assertTrue(col.is_derived)
            self.assertGreater(len(col.derived_from), 0)

    def test_get_columns_by_usage_network_input(self):
        """Test getting network input columns."""
        network_input_cols = get_columns_by_usage(is_network_input=True)
        # RMS (1) + raw_pos (3) + raw_rot (4) + markers (9) + segments (3) + angles (6) = 26
        self.assertEqual(len(network_input_cols), 26)
        
        # Verify face_num is NOT included (it's used for encoding, not direct input)
        col_names = [col.name for col in network_input_cols]
        self.assertNotIn("face_num", col_names)

    def test_get_columns_by_usage_loss_computation(self):
        """Test getting columns used in loss computation."""
        loss_cols = get_columns_by_usage(for_loss_computation=True)
        # T2 transform: 3 translation + 4 quaternion = 7 columns
        self.assertEqual(len(loss_cols), 7)
        
        # Verify all T2 columns are included
        col_names = [col.name for col in loss_cols]
        self.assertIn("4spheres-ForS6-B_05Feb25_witness_inSIZE_Tx", col_names)
        self.assertIn("4spheres-ForS6-B_05Feb25_witness_inSIZE_Qw", col_names)

    def test_get_columns_by_usage_validation(self):
        """Test getting columns used for validation baseline."""
        val_cols = get_columns_by_usage(for_validation=True, in_database=True)
        # Raw 7DOF pose: 3 translation + 4 quaternion = 7 columns
        self.assertEqual(len(val_cols), 7)
        
        # Verify correct columns in correct order (pos before rot)
        col_names = [col.name for col in val_cols]
        self.assertEqual(col_names[0], "raw_pos.x(mm)")
        self.assertEqual(col_names[1], "raw_pos.y(mm)")
        self.assertEqual(col_names[2], "raw_pos.z(mm)")
        self.assertEqual(col_names[3], "raw_rot.Qw(rad)")
        self.assertEqual(col_names[4], "raw_rot.Qx(rad)")
        self.assertEqual(col_names[5], "raw_rot.Qy(rad)")
        self.assertEqual(col_names[6], "raw_rot.Qz(rad)")
        
        # Verify all are also network inputs (raw measurements used as both)
        for col in val_cols:
            self.assertTrue(col.is_network_input)
            self.assertTrue(col.for_validation)

    def test_get_columns_by_usage_multiple_filters(self):
        """Test filtering with multiple criteria."""
        # Face-dependent AND derived
        face_derived = get_columns_by_usage(is_face_dependent=True, is_derived=True)
        # 3 segments + 6 angles = 9 columns (all face-dependent derived features)
        self.assertEqual(len(face_derived), 9)
        
        # Face-dependent AND network input (should include markers + segments + angles)
        face_input = get_columns_by_usage(is_face_dependent=True, is_network_input=True)
        # 9 markers + 3 segments + 6 angles = 18 columns
        self.assertEqual(len(face_input), 18)

    def test_get_column_by_name_exists(self):
        """Test getting a column definition by name."""
        col = get_column_by_name("segment12")
        self.assertIsNotNone(col)
        self.assertEqual(col.name, "segment12")
        self.assertTrue(col.is_derived)
        self.assertTrue(col.is_face_dependent)
        self.assertTrue(col.is_network_input)
        # segment12 should have 6 source columns (2 markers × 3 coords)
        self.assertEqual(len(col.derived_from), 6)

    def test_get_column_by_name_not_exists(self):
        """Test getting a non-existent column returns None."""
        col = get_column_by_name("nonexistent_column")
        self.assertIsNone(col)

    def test_column_definition_data_lineage(self):
        """Test that derived columns track their source columns."""
        # Test segment12: derived from marker1 and marker2 positions
        seg12 = get_column_by_name("segment12")
        self.assertEqual(len(seg12.derived_from), 6)
        self.assertIn("marker1.x(mm)", seg12.derived_from)
        self.assertIn("marker2.z(mm)", seg12.derived_from)
        
        # Test angle: derived from single marker position
        angle1 = get_column_by_name("angle marker1/sensor1(deg)")
        self.assertEqual(len(angle1.derived_from), 3)
        self.assertIn("marker1.x(mm)", angle1.derived_from)
        self.assertIn("marker1.y(mm)", angle1.derived_from)
        self.assertIn("marker1.z(mm)", angle1.derived_from)


class TestStorageInterface(unittest.TestCase):
    """Test cases for StorageInterface abstract base class."""

    def test_storage_interface_is_abstract(self):
        """Test that StorageInterface cannot be instantiated directly."""
        with self.assertRaises(TypeError):
            StorageInterface()  # pylint: disable=abstract-class-instantiated

    def test_storage_interface_has_required_methods(self):
        """Test that StorageInterface defines all required abstract methods."""
        required_methods = [
            "add_measurements",
            "get_all_measurements",
            "get_measurements_by_filter",
            "get_measurement_count",
            "get_column_names",
            "close",
        ]

        for method_name in required_methods:
            self.assertTrue(
                hasattr(StorageInterface, method_name),
                f"StorageInterface missing method: {method_name}",
            )

    def test_storage_interface_context_manager(self):
        """Test that StorageInterface supports context manager protocol."""
        self.assertTrue(hasattr(StorageInterface, "__enter__"))
        self.assertTrue(hasattr(StorageInterface, "__exit__"))


class TestStorageRegistry(unittest.TestCase):
    """Test cases for storage backend registry."""

    def test_sqlite_backend_registered(self):
        """Test that SQLite backend is registered."""
        # Import to trigger registration
        # pylint: disable=import-outside-toplevel,unused-import
        from ndi_bias_correction import storage_sqlite  # noqa: F401

        self.assertIn("sqlite", _STORAGE_BACKENDS)

    def test_registered_backend_implements_interface(self):
        """Test that registered backends implement StorageInterface."""
        # pylint: disable=import-outside-toplevel,unused-import
        from ndi_bias_correction import storage_sqlite  # noqa: F401

        for backend_name, backend_class in _STORAGE_BACKENDS.items():
            self.assertTrue(
                issubclass(backend_class, StorageInterface),
                f"Backend '{backend_name}' does not implement StorageInterface",
            )

    def test_register_storage_backend(self):
        """Test manual backend registration."""

        class MockStorage(StorageInterface):
            """Mock storage for testing."""

            def add_measurements(self, measurements):
                return len(measurements)

            def get_all_measurements(self, columns=None):
                return []

            def get_measurements_by_filter(self, filter_col, filter_val, columns=None):
                return []

            def get_measurement_count(self):
                return 0

            def get_column_names(self):
                return []

            def close(self):
                pass

        # Register mock backend
        register_storage_backend("mock", MockStorage)

        # Verify it's registered
        self.assertIn("mock", _STORAGE_BACKENDS)
        self.assertEqual(_STORAGE_BACKENDS["mock"], MockStorage)

        # Clean up
        del _STORAGE_BACKENDS["mock"]


class TestStorageFactory(unittest.TestCase):
    """Test cases for storage factory function."""

    def test_create_storage_returns_storage_interface(self):
        """Test that create_storage returns a StorageInterface instance."""
        storage = create_storage("sqlite", ":memory:", ["col1", "col2"])
        self.assertIsInstance(storage, StorageInterface)
        storage.close()

    def test_create_storage_with_sqlite_backend(self):
        """Test creating SQLite storage backend."""
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            storage = create_storage("sqlite", tmp_path, ["col1", "col2"])
            self.assertIsInstance(storage, StorageInterface)
            self.assertEqual(storage.get_column_names(), ["col1", "col2"])
            storage.close()
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_create_storage_with_unknown_backend(self):
        """Test that create_storage raises ValueError for unknown backend."""
        with self.assertRaises(ValueError) as context:
            create_storage("nonexistent_backend")

        self.assertIn("Unknown storage backend", str(context.exception))
        self.assertIn("nonexistent_backend", str(context.exception))
        self.assertIn("Available backends", str(context.exception))

    def test_create_storage_error_message_suggests_import(self):
        """Test that error message suggests importing backend module."""
        with self.assertRaises(ValueError) as context:
            create_storage("csv")

        error_msg = str(context.exception)
        self.assertIn("Did you forget to import the backend module?", error_msg)

    def test_create_storage_with_default_backend(self):
        """Test that create_storage defaults to sqlite backend."""
        storage = create_storage(database_path=":memory:", column_names=["col1"])
        self.assertIsInstance(storage, StorageInterface)
        storage.close()


class TestSQLiteStorage(unittest.TestCase):
    """Test cases for SQLite storage backend."""

    def setUp(self):
        """Set up test fixtures."""
        self.storage = create_storage("sqlite", ":memory:", ["col1", "col2", "col3"])

    def tearDown(self):
        """Clean up test fixtures."""
        self.storage.close()

    def test_add_measurements(self):
        """Test adding measurements to SQLite storage."""
        measurements = [
            {"col1": 1.0, "col2": 2.0, "col3": 3.0},
            {"col1": 4.0, "col2": 5.0, "col3": 6.0},
        ]
        count = self.storage.add_measurements(measurements)
        self.assertEqual(count, 2)

    def test_get_measurement_count(self):
        """Test getting measurement count from SQLite storage."""
        measurements = [
            {"col1": 1.0, "col2": 2.0, "col3": 3.0},
            {"col1": 4.0, "col2": 5.0, "col3": 6.0},
        ]
        self.storage.add_measurements(measurements)
        count = self.storage.get_measurement_count()
        self.assertEqual(count, 2)

    def test_get_all_measurements(self):
        """Test retrieving all measurements from SQLite storage."""
        measurements = [
            {"col1": 1.0, "col2": 2.0, "col3": 3.0},
            {"col1": 4.0, "col2": 5.0, "col3": 6.0},
        ]
        self.storage.add_measurements(measurements)
        data = self.storage.get_all_measurements()

        self.assertEqual(len(data), 2)
        # SQLite doesn't include pk in * results when not explicitly requested
        self.assertEqual(data[0], (1.0, 2.0, 3.0))
        self.assertEqual(data[1], (4.0, 5.0, 6.0))

    def test_get_all_measurements_with_column_filter(self):
        """Test retrieving specific columns from SQLite storage."""
        measurements = [{"col1": 1.0, "col2": 2.0, "col3": 3.0}]
        self.storage.add_measurements(measurements)
        data = self.storage.get_all_measurements(columns=["col1", "col3"])

        self.assertEqual(len(data), 1)
        # Should return only the requested columns
        self.assertEqual(data[0], (1.0, 3.0))

    def test_get_measurements_by_filter(self):
        """Test filtering measurements by column value."""
        measurements = [
            {"col1": 1.0, "col2": 2.0, "col3": 3.0},
            {"col1": 1.0, "col2": 5.0, "col3": 6.0},
            {"col1": 4.0, "col2": 8.0, "col3": 9.0},
        ]
        self.storage.add_measurements(measurements)

        # Filter by col1=1.0
        filtered = self.storage.get_measurements_by_filter("col1", 1.0)
        self.assertEqual(len(filtered), 2)

    def test_get_column_names(self):
        """Test getting column names from SQLite storage."""
        columns = self.storage.get_column_names()
        self.assertEqual(columns, ["col1", "col2", "col3"])

    def test_context_manager(self):
        """Test using SQLite storage as context manager."""
        with create_storage("sqlite", ":memory:", ["col1"]) as storage:
            storage.add_measurements([{"col1": 1.0}])
            count = storage.get_measurement_count()
            self.assertEqual(count, 1)
        # Storage should be closed after exiting context


if __name__ == "__main__":
    unittest.main()
