import time
import fnmatch
import threading
import weakref
from pathlib import Path
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from .config import config, get_csv_files_pattern
from .csv_inputs import process_csv_files, move_processed_csv_files
from .storage import create_storage

# Thread-local storage for database connections
# Note: watchdog's Observer uses a single dedicated thread for event callbacks,
# so typically only 2 connections will be created:
# - 1 for the main thread (initial file processing)
# - 1 for the observer's event handler thread (ongoing file detection)
# These connections are reused for the entire lifetime of the process.
_thread_local = threading.local()

# Global registry of all database connections (using weakref to avoid preventing GC)
_all_connections = []
_connections_lock = threading.Lock()


def get_database():
    """Get thread-local database connection.

    Each thread gets its own Storage instance to avoid
    SQLite thread-safety issues. The connection is reused for all
    operations within the same thread.

    Returns:
        Storage: Thread-local database connection
    """
    if not hasattr(_thread_local, "database_storage"):
        db = create_storage()
        _thread_local.database_storage = db

        # Register this connection globally for cleanup
        with _connections_lock:
            _all_connections.append(weakref.ref(db))

        # Log connection creation for monitoring
        thread_name = threading.current_thread().name
        print(f"[DEBUG] Created new database connection for thread: {thread_name}")

    return _thread_local.database_storage


def cleanup_database():
    """Cleanup the database connection for the current thread."""
    if hasattr(_thread_local, "database_storage"):
        _thread_local.database_storage.close()
        delattr(_thread_local, "database_storage")


def cleanup_all_databases():
    """Cleanup all database connections from all threads."""
    with _connections_lock:
        for db_ref in _all_connections:
            db = db_ref()  # Dereference the weak reference
            if db is not None:
                try:
                    db.close()
                except OSError as e:
                    print(f"Warning: Error closing database connection: {e}")
        _all_connections.clear()

    # Also cleanup the current thread's connection
    cleanup_database()


def process_and_store_csv_files(csv_files):
    """Process CSV files and store them in the database.

    Args:
        csv_files (list[Path]): List of CSV file paths

    Returns:
        bool: True if files were processed successfully, False otherwise
    """
    if not csv_files:
        return False

    measurements = process_csv_files(csv_files)

    if not measurements:
        print("No measurements to store.")
        return False

    count = get_database().add_measurements(measurements)
    total_count = get_database().get_measurement_count()

    print(f"\nInserted {count} measurements into database")
    print(f"Total measurements in database: {total_count}")

    move_processed_csv_files(csv_files)
    return True


class CSVFileHandler(FileSystemEventHandler):
    """Handler for file system events to detect new CSV files.

    Threading behavior:
    - Watchdog calls event handlers (on_created, on_modified) from a single observer thread
    - All file processing happens synchronously in that thread
    - This means only ONE database connection is used for all file events
    - Files arriving every few seconds will reuse the same connection
    - Processing is serialized: next file waits if previous one is still being processed
    """

    def __init__(self, csv_pattern, debounce_time=0.5):
        super().__init__()
        self.csv_pattern = csv_pattern
        self.debounce_time = debounce_time
        self.pending_files = set()
        self.last_check_time = 0

    def on_created(self, event):
        """Called when a file is created."""
        if event.is_directory:
            return

        file_path = Path(event.src_path)
        if fnmatch.fnmatch(file_path.name, self.csv_pattern):
            print(f"\nDetected new file: {file_path.name}")
            self.pending_files.add(file_path)
            self._process_pending_files()

    def on_modified(self, event):
        """Called when a file is modified (e.g., write completion)."""
        if event.is_directory:
            return

        file_path = Path(event.src_path)
        if fnmatch.fnmatch(file_path.name, self.csv_pattern):
            self.pending_files.add(file_path)
            self._process_pending_files()

    def _process_pending_files(self):
        """Process pending files after debounce period."""
        current_time = time.time()

        # Debounce: only process if enough time has passed since last check
        if current_time - self.last_check_time < self.debounce_time:
            return

        self.last_check_time = current_time

        if self.pending_files:
            # Wait for write access to each file (ensures network transfer is complete)
            files_to_process = []
            for file_path in self.pending_files:
                if file_path.exists() and self._wait_for_file_ready(file_path):
                    files_to_process.append(file_path)

            if files_to_process:
                print(f"Processing {len(files_to_process)} file(s)...")
                process_and_store_csv_files(files_to_process)

            self.pending_files.clear()

    def _wait_for_file_ready(self, file_path, timeout=30, check_interval=0.05):
        """Wait until file is ready for reading (write access complete).

        Args:
            file_path (Path): Path to the file to check
            timeout (int): Maximum time to wait in seconds (default: 30)
            check_interval (float): Time between checks in seconds (default: 0.05)

        Returns:
            bool: True if file is ready, False if timeout
        """
        start_time = time.time()

        while time.time() - start_time < timeout:
            try:
                # Try to open file in exclusive write mode to check if it's being written
                with open(file_path, "r+b"):
                    # File is accessible for reading/writing, so transfer is complete
                    return True
            except OSError:
                # File is still being written or not accessible yet (includes PermissionError)
                time.sleep(check_interval)

        print(f"Warning: Timeout waiting for file to be ready: {file_path.name}")
        return False


def action_feed(csv_pattern, watch_mode=True, debounce_time=0.5):
    """Feed CSV data into the database continuously.

    Args:
        csv_pattern (str): Glob pattern for CSV files (e.g., '*.csv', 'xxx*.csv')
        watch_mode (bool): If True, continuously monitor for new files. If False, process once
        debounce_time (float): Seconds to wait after file detection before processing (default: 0.5)
    """
    print(f"Starting feed action in {'watch' if watch_mode else 'single-run'} mode...")
    print(f"Monitoring pattern: {csv_pattern}")

    # Process any existing files first
    csv_files = get_csv_files_pattern(csv_pattern)
    if csv_files:
        print(f"\nFound {len(csv_files)} existing CSV file(s) to process:")
        for f in csv_files:
            print(f"  - {f.name}")
        process_and_store_csv_files(csv_files)
    else:
        print(f"No existing CSV files found matching pattern '{csv_pattern}'")

    # Exit if not in watch mode
    if not watch_mode:
        print("\nSingle-run mode: exiting.")
        return

    # Ensure both watch and processed directories exist
    watch_dir = Path(config.csv_directory).resolve()
    processed_dir = Path(config.csv_processed_directory).resolve()

    print("\nEnsuring directories exist:")
    print(f"  Watch directory: {watch_dir}")
    print(f"  Processed directory: {processed_dir}")

    if not watch_dir.exists():
        print("  Creating watch directory...")
        watch_dir.mkdir(parents=True, exist_ok=True)

    if not watch_dir.is_dir():
        print(f"\nError: Path is not a directory: {watch_dir}")
        return

    if not processed_dir.exists():
        print("  Creating processed directory...")
        processed_dir.mkdir(parents=True, exist_ok=True)

    # Set up file system watcher
    print(f"\nDatabase directory: {config.database_path}")
    print(f"Watching directory: {watch_dir}")
    print(f"Debounce time: {debounce_time} seconds")
    print("Press Ctrl+C to stop.\n")

    event_handler = CSVFileHandler(csv_pattern, debounce_time)
    observer = Observer()
    observer.schedule(event_handler, str(watch_dir), recursive=False)
    observer.start()

    try:
        while True:
            time.sleep(1)  # Keep the main thread alive
    except KeyboardInterrupt:
        print("\n\nFeed action stopped by user.")
    except (OSError, RuntimeError) as e:
        print(f"\nError in feed action: {e}")
        raise
    finally:
        observer.stop()
        observer.join()
        cleanup_all_databases()
