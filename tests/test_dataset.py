"""Unit tests for dataset preprocessing."""

import unittest

from ndi_bias_correction.config import config
from ndi_bias_correction.storage import COLUMN_SCHEMA, get_columns_by_usage


class TestDatasetPreprocessing(unittest.TestCase):
    """Test cases for dataset preprocessing functions."""

    def test_face_dependent_column_identification(self):
        """Test that schema correctly identifies all face-dependent columns."""
        face_dep_cols = get_columns_by_usage(is_face_dependent=True, in_database=True)
        
        # Should have 9 markers + 3 segments + 6 angles = 18 columns
        self.assertEqual(len(face_dep_cols), 18)
        
        # Verify markers are included (marker columns but not segment/angle)
        marker_names = [col.name for col in face_dep_cols 
                       if "marker" in col.name and "segment" not in col.name 
                       and "angle" not in col.name]
        self.assertEqual(len(marker_names), 9)  # 3 markers × 3 coords
        
        # Verify segments are included
        segment_names = [col.name for col in face_dep_cols if "segment" in col.name]
        self.assertEqual(len(segment_names), 3)  # 3 segments
        
        # Verify angles are included
        angle_names = [col.name for col in face_dep_cols if "angle" in col.name]
        self.assertEqual(len(angle_names), 6)  # 6 angles

    def test_t2_witness_column_identification(self):
        """Test that schema correctly identifies T2 witness transform columns."""
        t2_cols = get_columns_by_usage(for_loss_computation=True, in_database=True)
        
        # Should have 7 T2 columns (3 translation + 4 quaternion)
        self.assertEqual(len(t2_cols), 7)
        
        # Verify all are witness columns
        for col in t2_cols:
            self.assertIn("witness", col.name)
            self.assertTrue(col.for_loss_computation)
            self.assertFalse(col.is_network_input)

    def test_database_column_ordering(self):
        """Test that database columns are in expected order."""
        db_columns = [col for col in COLUMN_SCHEMA if col.in_database]
        col_name_to_idx = {col.name: idx for idx, col in enumerate(db_columns)}
        
        # face_num should exist
        self.assertIn("face_num", col_name_to_idx)
        
        # RMS should be first (excluding Timestamp/Visibility which aren't in DB)
        self.assertEqual(db_columns[0].name, "RMS")
        
        # face_num should come before face-dependent columns
        face_num_idx = col_name_to_idx["face_num"]
        marker1_idx = col_name_to_idx["marker1.x(mm)"]
        self.assertLess(face_num_idx, marker1_idx)

    def test_preprocessing_expansion_calculation(self):
        """Test that preprocessing expansion size is calculated correctly."""
        num_faces = config.num_faces
        face_dep_cols = get_columns_by_usage(is_face_dependent=True, in_database=True)
        num_face_dep = len(face_dep_cols)
        
        # Each face should have: 1 mask + all face-dependent columns
        cols_per_face = 1 + num_face_dep
        expected_expansion = num_faces * cols_per_face
        
        # For 3 faces and 18 face-dependent columns: 3 × (1 + 18) = 57 columns
        self.assertEqual(cols_per_face, 19)
        self.assertEqual(expected_expansion, 57)

    def test_preprocessing_maintains_non_face_columns(self):
        """Test that preprocessing doesn't affect non-face-dependent columns."""
        db_columns = [col for col in COLUMN_SCHEMA if col.in_database]
        face_dep_cols = get_columns_by_usage(is_face_dependent=True, in_database=True)
        
        # Count non-face-dependent columns (excluding face_num which is removed)
        non_face_dep = [col for col in db_columns 
                       if not col.is_face_dependent and col.name != "face_num"]
        
        # Should have: RMS (1) + raw_pos (3) + raw_rot (4) + T2 (7) = 15 columns
        self.assertEqual(len(non_face_dep), 15)
        
        # All should be either network inputs or loss computation
        for col in non_face_dep:
            self.assertTrue(col.is_network_input or col.for_loss_computation)

    def test_mask_column_indices_calculation(self):
        """Test that mask column indices are calculated correctly."""
        num_faces = config.num_faces
        face_dep_cols = get_columns_by_usage(is_face_dependent=True, in_database=True)
        num_face_dep = len(face_dep_cols)
        cols_per_face = 1 + num_face_dep
        
        db_columns = [col for col in COLUMN_SCHEMA if col.in_database]
        col_name_to_idx = {col.name: idx for idx, col in enumerate(db_columns)}
        face_num_idx = col_name_to_idx["face_num"]
        
        # Mask columns start after prefix (everything before face_num)
        prefix_size = face_num_idx
        
        # Calculate expected mask indices
        expected_mask_indices = [
            prefix_size + (i * cols_per_face) for i in range(num_faces)
        ]
        
        # For face_num at index 8, with 19 cols per face:
        # Masks at: 8, 8+19=27, 8+38=46
        self.assertEqual(expected_mask_indices, [8, 27, 46])

    def test_t2_location_after_preprocessing(self):
        """Test that T2 columns are correctly located after preprocessing."""
        num_faces = config.num_faces
        face_dep_cols = get_columns_by_usage(is_face_dependent=True, in_database=True)
        num_face_dep = len(face_dep_cols)
        t2_cols = get_columns_by_usage(for_loss_computation=True, in_database=True)
        
        db_columns = [col for col in COLUMN_SCHEMA if col.in_database]
        col_name_to_idx = {col.name: idx for idx, col in enumerate(db_columns)}
        face_num_idx = col_name_to_idx["face_num"]
        
        # Calculate T2 location in preprocessed data
        prefix_size = face_num_idx
        face_expanded_size = num_faces * (1 + num_face_dep)
        witness_start = prefix_size + face_expanded_size
        witness_end = witness_start + len(t2_cols)
        
        # With face_num at 8, expanded size 57: T2 starts at 8+57=65
        self.assertEqual(witness_start, 65)
        self.assertEqual(witness_end, 72)  # 65 + 7 T2 columns

    def test_schema_derived_columns_included(self):
        """Test that derived columns (segments, angles) are in face-dependent set."""
        face_dep_cols = get_columns_by_usage(is_face_dependent=True, in_database=True)
        derived_face_cols = [col for col in face_dep_cols if col.is_derived]
        
        # Should have 3 segments + 6 angles = 9 derived columns
        self.assertEqual(len(derived_face_cols), 9)
        
        # All derived columns should have source dependencies
        for col in derived_face_cols:
            self.assertTrue(col.is_derived)
            self.assertGreater(len(col.derived_from), 0)

    def test_preprocessing_column_count_validation(self):
        """Test that preprocessing produces expected total column count."""
        num_faces = config.num_faces
        db_columns = [col for col in COLUMN_SCHEMA if col.in_database]
        face_dep_cols = get_columns_by_usage(is_face_dependent=True, in_database=True)
        
        # Before preprocessing: 34 database columns
        original_cols = len(db_columns)
        self.assertEqual(original_cols, 34)
        
        # After preprocessing:
        # - Remove face_num: -1
        # - Replace 18 face-dependent with 3 × (1 mask + 18) = 57: +39
        # Total: 34 - 1 + 39 = 72 columns
        expected_after = original_cols - 1 + (num_faces * (1 + len(face_dep_cols)) - len(face_dep_cols))
        self.assertEqual(expected_after, 72)


if __name__ == "__main__":
    unittest.main()
