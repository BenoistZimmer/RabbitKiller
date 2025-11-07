# Early Stopping & Ray Tune Implementation

## Overview

Implemented two-level early stopping strategy for hyperparameter optimization:
1. **Individual Trial Convergence**: Patience-based early stopping in training loop
2. **Cross-Trial Pruning**: ASHA scheduler aggressively stops poor performers

## Early Stopping (action_train.py)

### Configuration (config.py)
```python
early_stopping_patience = 20          # Stop after N epochs without improvement
early_stopping_min_delta = 0.0001    # Minimum improvement to count (mm)
early_stopping_restore_best = True   # Restore best weights on stop
```

### Behavior
- Tracks validation loss every epoch
- Counts epochs without improvement (> min_delta)
- When patience exhausted:
  - Prints summary (best epoch, current epoch, best loss)
  - Restores best model weights (if configured)
  - Exits training loop early
- Max epochs acts as safety limit (default: 1000)

### Benefits
- **Adaptive training duration**: Fast configs converge quickly, slow ones get more time
- **Prevents overfitting**: Stops when validation loss plateaus
- **Saves compute**: No wasted epochs on converged models
- **Automatic**: No manual intervention needed

## ASHA Scheduler (action_tune.py)

### Configuration (tune_config.py)
```python
SCHEDULER_CONFIG = {
    "scheduler": "asha",
    "metric": "val_loss_p95",           # Optimize 95th percentile
    "mode": "min",
    "max_t": 200,                       # Maximum epochs (safety)
    "grace_period": 20,                 # Min epochs before ASHA can stop
    "reduction_factor": 3,              # Prune worst 2/3 at each rung
}
```

### How ASHA Works
1. **Rungs**: Trials compared at exponential intervals (20, 60, 180 epochs)
2. **Pruning**: At each rung, worst 2/3 of trials stopped
3. **Resource allocation**: Stopped trials free up GPUs for new configs
4. **Aggressive**: Only top 1/3 continue past each rung

### Example Timeline
- 20 trials start simultaneously (2 parallel on 2 GPUs)
- After 20 epochs: ASHA compares all, stops worst ~13 trials
- After 60 epochs: ASHA compares remaining ~7, stops worst ~4-5
- After 180 epochs: Only top ~2-3 trials continue to completion
- Individual trials may stop earlier due to patience (before ASHA rung)

## Interaction Between Systems

**Patience Early Stopping** (individual):
- Detects when a specific configuration has converged
- Stops training even if ASHA would allow continuation
- Typical: Stops at 30-80 epochs for good configs, 20-30 for bad ones

**ASHA Scheduler** (cross-trial):
- Compares trials against each other at fixed rungs
- Stops trials that are performing poorly relative to others
- Typical: Stops 2/3 of trials at each rung (20, 60, 180 epochs)

**Combined Effect**:
- Fast convergence (patience) + poor performance (ASHA) = stopped at ~20-30 epochs
- Fast convergence + good performance = stopped at ~40-100 epochs (patience)
- Slow convergence + good performance = continues to max_t (200 epochs)
- Slow convergence + poor performance = stopped by ASHA at first rung (20 epochs)

## Tunable Parameters

All parameters in `tune_config.py` map to `config.py` variables:

### Currently Enabled
- `num_layers`: [3, 4, 5, 6] hidden layers
- `neurons_per_layer`: [512, 1024, 2048, 4096] neurons
- `learning_rate`: loguniform(1e-5, 1e-3)
- `batch_size`: [512, 1024, 2048, 4096]
- `gradient_clip_max_norm`: [0.5, 1.0, 2.0, 5.0]
- `regularization_weight_start`: uniform(0.5, 2.0)
- `regularization_decay_epochs`: [20, 50, 100, 200]
- `percentile_loss_weight`: uniform(0.5, 1.0)
- `percentile_loss_target`: [90, 95, 99]
- `noise_filter_window_size`: [11, 21, 31, 51]

### Commented Out (Optional)
- `early_stopping_patience`: [10, 15, 20, 30] - uncomment to tune

### Easy to Add
Just add any `config.py` parameter to `SEARCH_SPACE` dict with appropriate search space:
```python
"parameter_name": tune.choice([value1, value2]),
"another_param": tune.loguniform(min_val, max_val),
```

## Hardware Monitoring

Added GPU metrics logging to TensorBoard (every epoch):
- Temperature (°C)
- Utilization (%)
- Memory usage (MB)
- Power consumption (W)
- Clock speeds (MHz)

All metrics in "Hardware/" category, per-GPU.

## Usage

### Single Training Run (with early stopping)
```bash
python -m ndi_bias_correction.action_train
```
- Will stop automatically when validation plateaus (patience=20)
- Or at 1000 epochs, whichever comes first

### Hyperparameter Search (with ASHA + early stopping)
```bash
# On Linux machine:
bash setup_ray_linux.sh  # First time only
python -m ndi_bias_correction.action_tune
```
- Runs 20 trials (configurable in `tune_config.py`)
- 2 parallel trials (1 per GPU)
- Each trial stops early via patience or ASHA
- Results in `~/benoist_rabbit_killer/ray_tune/ndi_tune_TIMESTAMP/`

### Quick Test
```bash
# Modify tune_config.py:
SEARCH_CONFIG = {"num_samples": 3}  # Only 3 trials
SCHEDULER_CONFIG = {"max_t": 50, "grace_period": 10}  # Shorter

python -m ndi_bias_correction.action_tune
```

## Expected Performance

### Startup
- Data loading: ~23s (optimized)
- Model init: ~0.2s
- Total: ~23s per trial startup

### Training
- ~14s/epoch with batch_size=2048
- Early stopping typically at 30-80 epochs for good configs
- Total training time per trial: ~7-20 minutes

### Full Search (20 trials)
- 2 parallel trials on 2 GPUs
- ~10 trials run sequentially
- Average 10 min/trial
- **Total: ~100-120 minutes** for full hyperparameter search

## Files Modified

1. **config.py**: Added early stopping parameters
2. **action_train.py**: Implemented patience-based early stopping logic
3. **action_tune.py**: ASHA scheduler already present
4. **tune_config.py**: Updated ASHA config, added optional patience tuning
5. **hardware_monitor.py**: Created (GPU monitoring)
6. **setup_ray_linux.sh**: Updated to install nvidia-ml-py instead of pynvml

## Next Steps

1. **Test locally**: Run `action_train.py` with low patience (e.g., 5) to verify early stopping triggers
2. **Deploy to Linux**: Run `setup_ray_linux.sh` to install Ray + dependencies
3. **Test Ray Tune**: Small search with 3 trials to verify multi-GPU and ASHA working
4. **Full search**: Run 20+ trials to find optimal hyperparameters
5. **Iterate**: Adjust search space based on results, rerun
