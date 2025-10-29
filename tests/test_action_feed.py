"""Unit tests for action_feed module."""

import unittest
import tempfile
import time
from pathlib import Path
from unittest.mock import patch, mock_open
from ndi_bias_correction.action_feed import CSVFileHandler


class TestCSVFileHandler(unittest.TestCase):
    """Test cases for CSVFileHandler class."""

    def setUp(self):
        """Set up test fixtures."""
        self.handler = CSVFileHandler(csv_pattern="*.csv", debounce_time=0.5)
        self.temp_dir = tempfile.mkdtemp()

    def test_wait_for_file_ready_immediate_success(self):
        """Test that _wait_for_file_ready returns True when file is immediately accessible."""
        # Create a real temporary file that's ready for reading
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".csv") as f:
            test_file = Path(f.name)
            f.write("test,data\n")

        try:
            result = self.handler._wait_for_file_ready(test_file, timeout=5)
            self.assertTrue(result)
        finally:
            test_file.unlink()

    def test_wait_for_file_ready_timeout(self):
        """Test that _wait_for_file_ready returns False when timeout is reached."""
        # Create a file path that doesn't exist
        test_file = Path(self.temp_dir) / "nonexistent.csv"

        start_time = time.time()
        result = self.handler._wait_for_file_ready(
            test_file, timeout=0.2, check_interval=0.05
        )
        elapsed_time = time.time() - start_time

        self.assertFalse(result)
        # Verify timeout was respected (should be around 0.2 seconds)
        self.assertGreaterEqual(elapsed_time, 0.2)
        self.assertLess(elapsed_time, 0.5)  # Should not take much longer than timeout

    def test_wait_for_file_ready_delayed_access(self):
        """Test that _wait_for_file_ready waits for file to become accessible."""
        test_file = Path(self.temp_dir) / "delayed.csv"

        def delayed_file_creation():
            """Create file after a short delay."""
            time.sleep(0.1)
            with open(test_file, "w") as f:
                f.write("test,data\n")

        # Start file creation in background
        import threading

        thread = threading.Thread(target=delayed_file_creation)
        thread.start()

        try:
            # This should wait and then succeed
            start_time = time.time()
            result = self.handler._wait_for_file_ready(
                test_file, timeout=2, check_interval=0.05
            )
            elapsed_time = time.time() - start_time

            thread.join()

            self.assertTrue(result)
            # Should have waited at least 0.1 seconds for file creation
            self.assertGreaterEqual(elapsed_time, 0.1)
        finally:
            if test_file.exists():
                test_file.unlink()

    @patch("builtins.open", side_effect=PermissionError("File locked"))
    def test_wait_for_file_ready_permission_error(self, mock_file_open):
        """Test that _wait_for_file_ready handles PermissionError (file locked)."""
        test_file = Path(self.temp_dir) / "locked.csv"
        # Create the file so exists() returns True
        test_file.touch()

        try:
            result = self.handler._wait_for_file_ready(
                test_file, timeout=0.2, check_interval=0.05
            )
            self.assertFalse(result)
        finally:
            test_file.unlink()

    @patch("builtins.open")
    def test_wait_for_file_ready_retries_on_error(self, mock_file_open):
        """Test that _wait_for_file_ready retries multiple times before timing out."""
        test_file = Path(self.temp_dir) / "retry.csv"
        test_file.touch()

        # First 2 calls raise OSError, 3rd call succeeds
        mock_file_open.side_effect = [
            OSError("Busy"),
            OSError("Busy"),
            mock_open(read_data="test")(),
        ]

        try:
            result = self.handler._wait_for_file_ready(
                test_file, timeout=1, check_interval=0.05
            )
            self.assertTrue(result)
            # Should have been called 3 times
            self.assertEqual(mock_file_open.call_count, 3)
        finally:
            test_file.unlink()

    def test_wait_for_file_ready_check_interval(self):
        """Test that check_interval parameter controls polling frequency."""
        test_file = Path(self.temp_dir) / "nonexistent.csv"

        # With check_interval=0.1 and timeout=0.3, should check approximately 3 times
        with patch("builtins.open", side_effect=OSError("Not ready")) as mock_file_open:
            result = self.handler._wait_for_file_ready(
                test_file, timeout=0.3, check_interval=0.1
            )

            self.assertFalse(result)
            # Should have tried roughly 3 times (0.3 / 0.1)
            call_count = mock_file_open.call_count
            self.assertGreaterEqual(call_count, 2)
            self.assertLessEqual(call_count, 4)


class TestCSVFileHandlerIntegration(unittest.TestCase):
    """Integration tests for file watching behavior."""

    def setUp(self):
        """Set up test fixtures."""
        self.handler = CSVFileHandler(csv_pattern="*.csv", debounce_time=0.1)
        self.temp_dir = tempfile.mkdtemp()

    @patch("builtins.open")
    def test_wait_for_network_file_simulation(self, mock_file_open):
        """Simulate a file being copied over network (file locked then unlocked)."""
        test_file = Path(self.temp_dir) / "network_file.csv"
        test_file.touch()  # Create file so exists() returns True

        # Track call count to simulate file becoming ready after several attempts
        call_count = {"count": 0}

        def delayed_success(*args, **kwargs):
            call_count["count"] += 1
            # Fail for first 4 attempts (0.2 seconds total at 0.05 interval)
            if call_count["count"] <= 4:
                raise OSError("File is locked during network transfer")
            # Succeed on 5th attempt
            return mock_open(read_data="header1,header2\ndata1,data2\n")()

        mock_file_open.side_effect = delayed_success

        try:
            start_time = time.time()
            result = self.handler._wait_for_file_ready(
                test_file, timeout=1, check_interval=0.05
            )
            elapsed_time = time.time() - start_time

            self.assertTrue(result)
            # Should have waited roughly 4 * 0.05 = 0.2 seconds
            self.assertGreaterEqual(elapsed_time, 0.15)
            self.assertLess(elapsed_time, 0.4)  # But not too long
            # Should have been called 5 times (4 failures + 1 success)
            self.assertEqual(call_count["count"], 5)
        finally:
            if test_file.exists():
                test_file.unlink()


if __name__ == "__main__":
    unittest.main()
