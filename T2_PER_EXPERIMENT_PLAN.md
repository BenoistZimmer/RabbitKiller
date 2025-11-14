# T2 Per-Experiment Implementation Plan

## Problem Statement

**Current (WRONG)**:
```python
# Using ALL samples to compute one global T2_avg
t2_avg = all_t2_measurements.mean(dim=0)
```

**Issues**:
1. T2 varies between experiments (different physical setups)
2. "In movement" positions include noise
3. Averaging across experiments averages different physical relationships

## Expert Recommendation

**Compute T2 per-experiment using only static positions**:
- Group by `experiment_name` (from CSV filename)
- Filter `Position != "In movement"` (use only static positions 0-53)
- Use proper `quaternion_average()` for rotation part

## Implementation Status

### ✅ Step 1: Add columns to schema (DONE)

Added to `storage.py` COLUMN_SCHEMA:
```python
ColumnDefinition("Position", in_csv=True, in_database=True, is_network_input=False,
                description="Position indicator: -1 for 'In movement', 0-53 for static positions"),
ColumnDefinition("experiment_name", in_csv=False, in_database=True, is_network_input=False,
                description="Experiment name derived from CSV filename for T2 grouping"),
```

### ✅ Step 2: Update CSV ingestion (DONE)

Modified `csv_inputs.py`:
- Extract `experiment_name` from CSV filename (stem)
- Convert `Position`: "In movement" → -1, otherwise parse as integer 0-53
- Add both columns to each measurement

### ⏳ Step 3: Update database schema (NEEDED)

**Action Required**: Re-create database or add columns to existing schema

```bash
# Option 1: Delete and re-ingest (if acceptable)
rm ~/benoist_rabbit_killer/NDI_bias_correction.sqlite
python -m ndi_bias_correction feed

# Option 2: Migrate existing database (if you have lots of data)
# Would need migration script - ask if needed
```

### ⏳ Step 4: Compute T2 per-experiment in dataset (NEEDED)

Update `dataset.py` to pre-compute T2_avg for each experiment:

```python
# In __init__ after loading data:
def _compute_t2_per_experiment(self):
    """Compute T2_avg for each experiment using only static positions."""
    self.t2_lookup = {}
    
    # Get unique experiments
    experiments = torch.unique(self.experiment_names)
    
    for exp_idx in experiments:
        # Get samples for this experiment
        exp_mask = (self.experiment_names == exp_idx)
        
        # Filter: only static positions (Position >= 0, i.e., not -1)
        static_mask = exp_mask & (self.positions >= 0)
        
        if static_mask.sum() == 0:
            print(f"Warning: No static positions for experiment {exp_idx}")
            # Fallback: use all positions for this experiment
            static_mask = exp_mask
        
        # Get T2 measurements for static positions
        t2_trans_static = self.t2_measured[static_mask, :3]
        t2_quat_static = self.t2_measured[static_mask, 3:7]
        
        # Compute average
        t2_trans_avg = t2_trans_static.mean(dim=0)  # Linear average for translation
        t2_quat_avg = quaternion_average(t2_quat_static)  # Proper quaternion average
        
        # Store
        self.t2_lookup[exp_idx.item()] = torch.cat([t2_trans_avg, t2_quat_avg])
    
    print(f"Computed T2_avg for {len(self.t2_lookup)} experiments")
```

### ⏳ Step 5: Use per-experiment T2 in loss (NEEDED)

Update loss computation to look up T2 by experiment:

```python
# In train_core.py or loss.py:
# For each batch, get T2_avg for each sample's experiment
batch_t2_avg = torch.stack([
    dataset.t2_lookup[exp_idx.item()] 
    for exp_idx in batch_experiment_indices
])

# Use batch_t2_avg instead of global t2_avg in loss computation
```

## GPU Parallelization

✅ **This approach IS GPU-parallelizable!**

**Why**:
1. T2_avg pre-computed once per experiment (not per sample)
2. Lookup is batched: `torch.stack([lookup[idx] for idx in batch])`
3. All subsequent computations are batched tensor operations
4. No data-dependent control flow in forward pass

**Performance**:
- Pre-computation: ~1 second (one-time at dataset init)
- Lookup per batch: ~0.1ms (negligible)
- Loss computation: Same as before (batched operations)

## Testing Plan

### Test 1: Verify columns loaded
```python
# After re-ingesting data
from ndi_bias_correction.storage import create_storage
storage = create_storage()
sample = storage.read_sample(0)
print(sample['Position'])  # Should be -1 (in movement) or 0-53 (static)
print(sample['experiment_name'])  # Should be CSV filename stem
```

### Test 2: Verify T2 computation
```python
# Check that different experiments have different T2_avg
from ndi_bias_correction.dataset import BiasCorrection Dataset
dataset = BiasCorrectionDataset()
print(f"Unique experiments: {len(dataset.t2_lookup)}")
print(f"T2 variance across experiments: {torch.stack(list(dataset.t2_lookup.values())).std(dim=0)}")
# Should see non-zero variance if T2 truly varies
```

### Test 3: Training improvement
```bash
# After full implementation, train and check:
# - Epoch 1 should still be ~0% (same initialization)
# - Final p95 should be BETTER than 0.738mm (more accurate T2)
python -m ndi_bias_correction train
```

## Expected Impact

### Current baseline (wrong T2_avg):
- Using global average across all experiments
- **0.738mm p95** (best from weekend)

### With per-experiment T2_avg:
- Using correct T2 for each sample's experiment
- Only using static positions (cleaner data)
- **Expected: <0.700mm p95** (5-10% additional improvement)

## Rollback Plan

If results are worse:
1. Keep the new columns (Position, experiment_name) for analysis
2. Revert to global T2_avg in loss computation
3. Investigate why per-experiment T2 is worse:
   - Not enough static samples per experiment?
   - Bug in grouping logic?
   - T2 variance is actually measurement noise, not experiment difference?

## Questions for Experts

Before implementing fully, confirm:

1. **How many samples per experiment**?
   - Need enough static positions per experiment for reliable T2_avg
   - If <10 static samples: might be too noisy

2. **How many unique experiments**?
   - If only 1-2: per-experiment won't help
   - If 50+: big potential improvement

3. **Do experiments share same physical setup**?
   - If yes (same NaviTracker+4/5spheres attachment): shouldn't vary much
   - If no (re-attached between experiments): should vary significantly

## Next Steps

1. ⏳ User: Re-ingest CSV data to populate new columns
2. ⏳ Agent: Implement `_compute_t2_per_experiment()` in dataset.py
3. ⏳ Agent: Update loss to use per-experiment T2
4. ⏳ User: Test training, compare to 0.738mm baseline
5. ⏳ Both: Analyze if improvement meets expectations

**Current training can continue** - this is a separate improvement that won't interfere.
