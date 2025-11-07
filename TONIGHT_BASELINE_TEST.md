# Tonight Baseline Test - Lightest Configuration

## Purpose
Validate that lightest config (3 layers, 64 neurons) can run to FULL natural convergence without premature stopping.

## Configuration Changes Made

### ✅ ASHA Scheduler: DISABLED
```python
SCHEDULER_CONFIG = {
    "scheduler": None,  # Was "asha" - now disabled
}
```

### ✅ Early Stopping Patience: DISABLED  
```python
SEARCH_SPACE = {
    "early_stopping_patience": 0,  # Was 20 - now disabled (0 = run forever)
}
```

### ✅ Max Epochs: INCREASED
```python
"max_t": 2000,  # Was 1000 - doubled to accommodate long convergence
```

## Expected Behavior

**Previous premature stopping:**
- Patience=20 stopped at ~22-27 epochs
- Never reached natural convergence

**Tonight (with fixes):**
- Trial will run until validation loss TRULY plateaus
- Expected: ~1300+ epochs (based on your 5+ hour previous run)
- Duration: ~5 hours (1300 epochs × 14s/epoch)
- Final val_loss_p95: Should be MUCH better than 1.062mm from truncated runs

## How to Run

### Option 1: Single trial test (recommended for tonight)
```bash
# Temporarily edit tune_config.py:
SEARCH_SPACE = {
    "num_layers": tune.choice([3]),        # Just one value
    "neurons_per_layer": tune.choice([64]), # Just one value
    "early_stopping_patience": 0,           # Keep this!
}

SEARCH_CONFIG = {
    "num_samples": 1,  # Just one trial
    "search_alg": None,
}

# Then run:
python -m ndi_bias_correction tune
```

### Option 2: Use regular training (simpler)
```bash
# Edit config.py:
num_layers = 3
neurons_per_layer = 64
early_stopping_patience = 0  # ADD THIS LINE (or set to very high value)

# Then run:
python -m ndi_bias_correction train --epochs 2000
```

**Recommendation: Use Option 2** - simpler, same result, easier to monitor.

## What to Monitor

1. **Convergence behavior:**
   - Does val_loss_p95 keep improving past epoch 100? 200? 500?
   - At what epoch does it truly plateau?

2. **Final performance:**
   - What's the final val_loss_p95? (validation runs showed 1.062mm at epoch 22)
   - Is it significantly better with full convergence?

3. **Timing:**
   - How long until true convergence?
   - Use this to estimate weekend run: `num_samples = 48 hours / (convergence_hours × 2 GPUs)`

## Decision Points

### If convergence takes ~1-2 hours (200-500 epochs):
- Weekend can run: 48h / 1.5h = **32 trials** (16 pairs × 2 GPUs)
- Increase num_samples to 30-40 for comprehensive search

### If convergence takes ~3-5 hours (800-1500 epochs):
- Weekend can run: 48h / 4h = **12 trials** (6 pairs × 2 GPUs)
- Keep num_samples at 10-16 for focused search

### If convergence takes >6 hours (1500+ epochs):
- Weekend can run: 48h / 6h = **8 trials** (4 pairs × 2 GPUs)
- Reduce search space or plan longer tuning window

## Next Steps After Tonight

1. ✅ Determine actual convergence time
2. ✅ Calculate realistic num_samples for weekend
3. ✅ Update SEARCH_SPACE with full parameter range
4. ✅ Sync updated tune_config.py to Linux
5. ✅ Launch weekend run Friday evening

## Notes

- ASHA and patience are **valuable tools** once you know convergence baselines
- After this baseline run, you can re-enable them with informed grace periods
- Tonight's data will validate whether different architectures truly converge at different rates
