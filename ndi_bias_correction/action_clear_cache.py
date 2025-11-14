"""
Action to clear preprocessing cache tables.

This module manages cache tables that store preprocessed results to avoid
recomputing expensive operations like SVD-based T2 averaging on every run.

Usage:
    python -m ndi_bias_correction.action_clear_cache <table_name>
    python -m ndi_bias_correction.action_clear_cache --list
    python -m ndi_bias_correction.action_clear_cache --all
    
Examples:
    # List all cache tables and their status
    python -m ndi_bias_correction.action_clear_cache --list
    
    # Clear T2_avg cache (forces recomputation on next training run)
    python -m ndi_bias_correction.action_clear_cache t2_avg_cache
    
    # Clear all cache tables
    python -m ndi_bias_correction.action_clear_cache --all

Cache Tables:
    - t2_avg_cache: Stores per-experiment T2 averages computed via SVD
                    Clearing this forces recomputation of optimal rigid transforms

Note: Database must be accessible (check config.database_path)
"""

import sys
from pathlib import Path

# Ensure storage_sqlite is imported to register the backend
import ndi_bias_correction.storage_sqlite
from ndi_bias_correction.storage import create_storage
from ndi_bias_correction.config import config


KNOWN_CACHE_TABLES = [
    "t2_avg_cache",
    # Add more cache tables here as they are implemented
]


def clear_cache(table_name: str):
    """Clear a specific cache table.
    
    Args:
        table_name: Name of the cache table to clear
    """
    storage = create_storage()
    
    if not storage.cache_table_exists(table_name):
        print(f"Cache table '{table_name}' does not exist. Nothing to clear.")
        return
    
    # Get row count before clearing
    try:
        cursor = storage.cnx.execute(f"SELECT COUNT(*) FROM {table_name}")
        count_before = cursor.fetchone()[0]
    except Exception:
        count_before = "unknown"
    
    storage.clear_cache_table(table_name)
    print(f"Cleared cache table '{table_name}' ({count_before} rows deleted)")
    
    storage.close()


def clear_all_caches():
    """Clear all known cache tables."""
    storage = create_storage()
    
    cleared_count = 0
    for table_name in KNOWN_CACHE_TABLES:
        if storage.cache_table_exists(table_name):
            try:
                cursor = storage.cnx.execute(f"SELECT COUNT(*) FROM {table_name}")
                count_before = cursor.fetchone()[0]
            except Exception:
                count_before = "unknown"
            
            storage.clear_cache_table(table_name)
            print(f"Cleared cache table '{table_name}' ({count_before} rows deleted)")
            cleared_count += 1
    
    if cleared_count == 0:
        print("No cache tables found to clear.")
    else:
        print(f"\nCleared {cleared_count} cache table(s)")
    
    storage.close()


def list_cache_tables():
    """List all cache tables and their row counts."""
    storage = create_storage()
    
    print("Cache tables:")
    print("-" * 60)
    
    found_any = False
    for table_name in KNOWN_CACHE_TABLES:
        if storage.cache_table_exists(table_name):
            try:
                cursor = storage.cnx.execute(f"SELECT COUNT(*) FROM {table_name}")
                count = cursor.fetchone()[0]
                status = "empty" if count == 0 else f"{count} rows"
            except Exception as e:
                status = f"error: {e}"
            
            print(f"  {table_name}: {status}")
            found_any = True
    
    if not found_any:
        print("  (no cache tables found)")
    
    print("-" * 60)
    storage.close()


def main():
    """Main entry point for cache clearing action."""
    if len(sys.argv) < 2:
        print(__doc__)
        print("\nAvailable cache tables:")
        for table in KNOWN_CACHE_TABLES:
            print(f"  - {table}")
        print("\nUse --list to show current cache status")
        print("Use --all to clear all cache tables")
        sys.exit(1)
    
    arg = sys.argv[1]
    
    if arg == "--help" or arg == "-h":
        print(__doc__)
        sys.exit(0)
    
    if arg == "--list" or arg == "-l":
        list_cache_tables()
        sys.exit(0)
    
    if arg == "--all" or arg == "-a":
        print("Clearing all cache tables...")
        clear_all_caches()
        sys.exit(0)
    
    # Clear specific table
    table_name = arg
    if table_name not in KNOWN_CACHE_TABLES:
        print(f"Warning: '{table_name}' is not a known cache table.")
        print(f"Known tables: {', '.join(KNOWN_CACHE_TABLES)}")
        response = input("Continue anyway? [y/N]: ")
        if response.lower() != 'y':
            print("Aborted.")
            sys.exit(1)
    
    clear_cache(table_name)


if __name__ == "__main__":
    main()
