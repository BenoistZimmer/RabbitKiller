# Preprocessing Cache System

## Overview

The cache system stores expensive preprocessing computations (like SVD-based T2 averaging) in database tables to avoid recomputing them on every training run.

## Architecture

### Storage Layer Extensions

**New Methods in `StorageInterface` (storage.py):**
- `cache_table_exists(table_name)` - Check if cache table exists
- `create_cache_table(table_name, columns)` - Create new cache table with schema
- `clear_cache_table(table_name)` - Delete all rows from cache table
- `drop_cache_table(table_name)` - Remove entire cache table
- `save_to_cache(table_name, data)` - Insert row into cache table
- `load_from_cache(table_name)` - Load all rows from cache table

**Implementation in `SQLiteStorage` (storage_sqlite.py):**
- All methods implemented using SQLite operations
- Data serialization: Uses `zlib.compress(pickle.dumps(data))` for tensor storage
- Thread-safe: Uses context managers for all database operations

### T2_avg Caching

**Cache Table: `t2_avg_cache`**

Schema:
```sql
CREATE TABLE t2_avg_cache (
    experiment_name TEXT PRIMARY KEY,
    t2_tensor BLOB,           -- Compressed pickle of 7DOF tensor
    experiment_index INTEGER,  -- Index for fast lookup
    residual_mm REAL          -- SVD residual for validation
)
```

**Workflow in `dataset.py`:**

1. **Load Phase** (`_compute_t2_per_experiment`):
   - Check if `t2_avg_cache` table exists and has data
   - If yes: Load T2 values from cache (fast)
   - If no: Compute T2 via SVD (slow, ~10-30 seconds)

2. **Save Phase** (after SVD computation):
   - Create cache table if needed
   - Clear old cache data
   - Serialize and compress each experiment's T2 tensor
   - Store with experiment name, index, and residual

3. **Cache Invalidation**:
   - Manual: Use `action_clear_cache.py` to clear cache
   - Automatic: Cache cleared before saving new results
   - When to clear: After adding new CSV data or changing discontinuity filter

### New Methods in `NDIDataset`

**`_load_t2_cache()` -> tuple[dict, torch.Tensor] | None**
- Loads T2 lookup dict and experiment indices from cache
- Returns None if cache doesn't exist or is empty
- Deserializes compressed tensor blobs
- Moves tensors to correct device (CPU/CUDA)

**`_save_t2_cache(t2_lookup, experiment_indices)`**
- Saves T2 lookup dict to cache table
- Compresses tensors for storage efficiency
- Stores experiment indices for reconstruction
- Includes residual for validation

## Cache Management Tool

**`action_clear_cache.py`**

Commands:
```bash
# List all cache tables and row counts
python -m ndi_bias_correction.action_clear_cache --list

# Clear specific cache table
python -m ndi_bias_correction.action_clear_cache t2_avg_cache

# Clear all cache tables
python -m ndi_bias_correction.action_clear_cache --all
```

**Known Cache Tables:**
- `t2_avg_cache` - Per-experiment T2 averages from SVD

## Usage Examples

### First Run (No Cache)
```bash
python -m ndi_bias_correction.action_train
# Output:
# Computing per-experiment T2 using SVD-based rigid registration...
# Computed optimal T2 for 47 experiments using SVD
# Saved T2_avg to cache
```

### Second Run (With Cache)
```bash
python -m ndi_bias_correction.action_train
# Output:
# Loaded T2_avg from cache for 47 experiments
```

### Clear Cache and Recompute
```bash
python -m ndi_bias_correction.action_clear_cache t2_avg_cache
# Output: Cleared cache table 't2_avg_cache' (47 rows deleted)

python -m ndi_bias_correction.action_train
# Output: Computing per-experiment T2 using SVD-based rigid registration...
```

## When to Clear Cache

Clear the cache when:
1. **New CSV data added** - T2 values may change with more measurements
2. **Discontinuity filter changed** - Different samples filtered = different T2
3. **Database schema changed** - Cached data may be incompatible
4. **Debugging T2 computation** - Force recomputation to test changes

## Performance Impact

**Without Cache:**
- T2 computation: ~10-30 seconds (depends on # experiments and samples)
- SVD for each experiment: ~0.2-0.5 seconds

**With Cache:**
- T2 loading: <1 second
- No SVD computation needed
- **Speedup: 10-30x faster dataset loading**

## Data Serialization

**Format:**
1. Tensor converted to NumPy array: `tensor.cpu().numpy()`
2. Serialized with pickle: `pickle.dumps(array)`
3. Compressed with zlib: `zlib.compress(pickled_data)`
4. Stored as BLOB in SQLite

**Advantages:**
- Space efficient (~50% compression ratio)
- Preserves tensor shape and dtype
- Fast serialization/deserialization
- Platform independent (pickle protocol 4+)

## Future Extensions

**Potential Cache Tables:**
- `discontinuity_filter_cache` - Filtered sample indices
- `noise_filter_cache` - Filtered input features (if noise filtering re-enabled)
- `derived_features_cache` - Precomputed segments, angles, etc.

**Design Pattern:**
Each cache table follows:
1. Primary key: Unique identifier (experiment_name, sample_id, etc.)
2. BLOB columns: Compressed serialized tensors/arrays
3. Metadata columns: For validation and debugging
4. Automatic invalidation when base data changes
