# Ray Tune Results Analysis Guide

## Overview
After a Ray Tune hyperparameter search completes, you need to analyze:
1. **Final quality metrics** (val_loss_p95, mean loss)
2. **Convergence speed** (epochs to convergence, stopping reason)
3. **Training trajectory** (improvement over time via TensorBoard)
4. **Parameter impact** (which parameters affect quality vs speed)

**Key insight**: A parameter that barely improves quality but drastically speeds up convergence should be kept (e.g., larger learning rate that converges in 50 epochs vs 200 epochs with similar final quality).

## Directory Structure

After running `python -m ndi_bias_correction tune`, results are saved to:
```
~/benoist_rabbit_killer/ray_tune/ndi_tune_YYYYMMDD_HHMMSS/
├── experiment_state-YYYY-MM-DD_HH-MM-SS.json  # Ray Tune metadata
├── basic-variant-state-YYYY-MM-DD_HH-MM-SS.json
├── params.json  # Overall experiment config
├── params.pkl
├── progress.csv  # ALL trial metrics over time (KEY FILE)
├── trial_00000_xxxxx/  # Individual trial directory
│   ├── events.out.tfevents.*  # TensorBoard log (detailed per-epoch)
│   ├── params.json  # This trial's hyperparameters
│   ├── params.pkl
│   ├── result.json  # Final metrics from last epoch
│   └── progress.csv  # This trial's epoch-by-epoch metrics
├── trial_00001_xxxxx/
├── ...
└── trial_NNNNN_xxxxx/
```

## Key Files for Analysis

### 1. **Master Progress CSV** (`progress.csv` in experiment root)
**What**: All trials, all epochs, all metrics in one file
**Columns**:
- `trial_id`: Unique trial identifier
- `epoch`: Current epoch number
- `val_loss_p95`: 95th percentile validation loss (PRIMARY METRIC)
- `val_loss_mean`: Mean validation loss
- `train_loss`: Training loss
- `regularization_weight`: Current regularization weight
- `learning_rate`: Current learning rate
- `config/num_layers`: Hyperparameter value
- `config/neurons_per_layer`: Hyperparameter value
- `config/learning_rate`: Hyperparameter value (if tuned)
- ... (all tuned hyperparameters)
- `time_total_s`: Cumulative time for this trial
- `training_iteration`: Same as epoch
- `done`: True if trial completed

**Why important**: Shows convergence trajectory for ALL trials, enabling speed vs quality tradeoff analysis.

### 2. **Per-Trial Result JSON** (`trial_NNNNN/result.json`)
**What**: Final metrics from the last epoch of each trial
**Contains**:
```json
{
  "epoch": 156,
  "val_loss_p95": 0.342,
  "val_loss_mean": 0.298,
  "train_loss": 0.285,
  "regularization_weight": 0.05,
  "learning_rate": 0.0005,
  "time_total_s": 2847.3,
  "done": true,
  "stopped": false,
  "should_checkpoint": false
}
```

**Why important**: Quick lookup of final performance without parsing full trajectory.

### 3. **Per-Trial Params JSON** (`trial_NNNNN/params.json`)
**What**: Hyperparameters used for this specific trial
**Contains**:
```json
{
  "num_layers": 5,
  "neurons_per_layer": 1024,
  "learning_rate": 0.0005,
  "batch_size": 2048,
  ...
}
```

**Why important**: Links trial performance to specific hyperparameter choices.

### 4. **TensorBoard Event Files** (`trial_NNNNN/events.out.tfevents.*`)
**What**: Detailed per-epoch metrics including hardware monitoring
**Contains**:
- All metrics from `progress.csv` (loss, learning rate, etc.)
- Hardware metrics: GPU temperature, utilization, memory
- Distribution histograms (if enabled): gradients, weights, corrections

**Why important**: 
- Visual analysis of training curves
- Hardware monitoring (temperature spikes, memory usage)
- Fine-grained convergence analysis (when did improvement plateau?)

## Analysis Workflows

### Workflow 1: Find Best Trial by Final Quality

```python
import pandas as pd
from pathlib import Path

# Load master progress CSV
experiment_dir = Path("~/benoist_rabbit_killer/ray_tune/ndi_tune_20251107_123456").expanduser()
df = pd.read_csv(experiment_dir / "progress.csv")

# Get final epoch for each trial (where done=True or last epoch)
final_results = df.groupby('trial_id').last()

# Sort by val_loss_p95 (lower is better)
best_trials = final_results.sort_values('val_loss_p95').head(10)

print("Top 10 trials by quality:")
print(best_trials[['val_loss_p95', 'val_loss_mean', 'epoch', 
                   'config/num_layers', 'config/neurons_per_layer']])
```

### Workflow 2: Find Fastest Converging Trials

**Goal**: Trials that reached good performance quickly (epochs to convergence).

```python
import pandas as pd
from pathlib import Path

# Load master progress CSV
experiment_dir = Path("~/benoist_rabbit_killer/ray_tune/ndi_tune_20251107_123456").expanduser()
df = pd.read_csv(experiment_dir / "progress.csv")

# Define "good performance" threshold (e.g., within 5% of best val_loss_p95)
best_val_loss = df['val_loss_p95'].min()
threshold = best_val_loss * 1.05  # Within 5% of best

# For each trial, find first epoch where it reached threshold
def epochs_to_threshold(group):
    reaching = group[group['val_loss_p95'] <= threshold]
    if len(reaching) > 0:
        return reaching['epoch'].min()
    else:
        return float('inf')  # Never reached threshold

convergence_speed = df.groupby('trial_id').apply(epochs_to_threshold)
convergence_speed = convergence_speed.sort_values()

print("Fastest converging trials (epochs to reach threshold):")
print(convergence_speed.head(10))

# Get hyperparameters for fastest trial
fastest_trial_id = convergence_speed.index[0]
fastest_params = df[df['trial_id'] == fastest_trial_id].iloc[0]
print(f"\nFastest trial hyperparameters:")
print(fastest_params[[c for c in fastest_params.index if c.startswith('config/')]])
```

### Workflow 3: Quality vs Speed Tradeoff Analysis

**Goal**: Identify parameter settings that give best quality/speed ratio.

```python
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load master progress CSV
experiment_dir = Path("~/benoist_rabbit_killer/ray_tune/ndi_tune_20251107_123456").expanduser()
df = pd.read_csv(experiment_dir / "progress.csv")

# Get final results for each trial
final_results = df.groupby('trial_id').last().reset_index()

# Create scatter plot: epochs (x) vs val_loss_p95 (y)
plt.figure(figsize=(12, 6))
plt.scatter(final_results['epoch'], final_results['val_loss_p95'], alpha=0.6)

# Annotate trials with trial_id
for idx, row in final_results.iterrows():
    plt.annotate(row['trial_id'][-6:], 
                 (row['epoch'], row['val_loss_p95']),
                 fontsize=8, alpha=0.7)

plt.xlabel('Epochs to Convergence')
plt.ylabel('Final val_loss_p95 (mm)')
plt.title('Convergence Speed vs Final Quality')
plt.grid(True, alpha=0.3)

# Highlight Pareto frontier (trials that are best in either dimension)
plt.axhline(final_results['val_loss_p95'].min(), color='r', linestyle='--', 
            label=f"Best quality: {final_results['val_loss_p95'].min():.3f}mm")
plt.axvline(final_results['epoch'].min(), color='g', linestyle='--',
            label=f"Fastest: {final_results['epoch'].min():.0f} epochs")

plt.legend()
plt.savefig('convergence_vs_quality.png', dpi=150)
plt.show()

# Calculate efficiency score: quality / time
# Lower score is better (less loss per epoch)
final_results['efficiency'] = final_results['val_loss_p95'] / final_results['epoch']
best_efficiency = final_results.sort_values('efficiency').head(5)

print("\nBest quality/speed tradeoff (lowest loss per epoch):")
print(best_efficiency[['trial_id', 'val_loss_p95', 'epoch', 'efficiency',
                       'config/num_layers', 'config/neurons_per_layer']])
```

### Workflow 4: Parameter Impact Analysis

**Goal**: Understand which parameters affect quality vs convergence speed.

```python
import pandas as pd
from pathlib import Path

# Load master progress CSV
experiment_dir = Path("~/benoist_rabbit_killer/ray_tune/ndi_tune_20251107_123456").expanduser()
df = pd.read_csv(experiment_dir / "progress.csv")

# Get final results for each trial
final_results = df.groupby('trial_id').last().reset_index()

# Identify hyperparameter columns
param_cols = [c for c in final_results.columns if c.startswith('config/')]

# Analyze impact of each parameter on final quality
print("Parameter impact on final quality (val_loss_p95):")
print("=" * 70)
for param in param_cols:
    grouped = final_results.groupby(param)['val_loss_p95'].agg(['mean', 'std', 'count'])
    print(f"\n{param}:")
    print(grouped.sort_values('mean'))

print("\n" + "=" * 70)
print("Parameter impact on convergence speed (epochs):")
print("=" * 70)
for param in param_cols:
    grouped = final_results.groupby(param)['epoch'].agg(['mean', 'std', 'count'])
    print(f"\n{param}:")
    print(grouped.sort_values('mean'))
```

### Workflow 5: Stopping Reason Analysis

**Goal**: Understand why trials stopped (ASHA pruning, patience early stopping, max epochs).

```python
import pandas as pd
import json
from pathlib import Path

# Load master progress CSV
experiment_dir = Path("~/benoist_rabbit_killer/ray_tune/ndi_tune_20251107_123456").expanduser()
df = pd.read_csv(experiment_dir / "progress.csv")

# Get final results for each trial
final_results = df.groupby('trial_id').last().reset_index()

# Classify stopping reasons based on epoch ranges
# ASHA rungs: 100, 200, 400, 800 epochs
# Patience: ~20 epochs no improvement

def classify_stopping_reason(row):
    epoch = row['epoch']
    if epoch < 100:
        return "ASHA_early_stop"  # Stopped before grace period ended (shouldn't happen)
    elif 100 <= epoch < 120:
        return "ASHA_at_100"  # Pruned at first ASHA rung
    elif 200 <= epoch < 220:
        return "ASHA_at_200"  # Pruned at second ASHA rung
    elif 400 <= epoch < 420:
        return "ASHA_at_400"  # Pruned at third ASHA rung
    elif epoch >= 900:
        return "max_epochs"  # Hit max_t limit (1000)
    else:
        return "patience_early_stop"  # Stopped by patience (20 epochs no improvement)

final_results['stopping_reason'] = final_results.apply(classify_stopping_reason, axis=1)

print("Trial stopping reason distribution:")
print(final_results['stopping_reason'].value_counts())

print("\n\nAverage final quality by stopping reason:")
quality_by_reason = final_results.groupby('stopping_reason')['val_loss_p95'].agg(['mean', 'std', 'count'])
print(quality_by_reason.sort_values('mean'))
```

### Workflow 6: TensorBoard Visual Analysis

**Launch TensorBoard** to visually compare training curves:

```bash
# Compare all trials (scalars only, hardware metrics separate per trial)
tensorboard --logdir ~/benoist_rabbit_killer/ray_tune/ndi_tune_20251107_123456

# Compare specific trials
tensorboard --logdir ~/benoist_rabbit_killer/ray_tune/ndi_tune_20251107_123456/trial_00000,~/benoist_rabbit_killer/ray_tune/ndi_tune_20251107_123456/trial_00003

# Access in browser: http://localhost:6006
```

**What to look for in TensorBoard**:
1. **Scalars Tab**:
   - `val_loss_p95`: Which trials converged lowest?
   - `train_loss` vs `val_loss`: Overfitting patterns?
   - `learning_rate`: Learning rate schedule visualization
   - `regularization_weight`: Regularization decay

2. **Hardware Tab** (if logged):
   - `hardware/gpu0_temperature_C`: Temperature spikes?
   - `hardware/gpu0_utilization_%`: GPU fully utilized?
   - `hardware/gpu0_memory_used_MB`: Memory stable or growing?

3. **Convergence patterns**:
   - Smooth convergence vs noisy training
   - Early rapid improvement vs slow steady improvement
   - Plateaus (where patience early stopping should trigger)

## Recommended Weekend Analysis Workflow

### After overnight validation (tonight):
1. Check process completed successfully
2. Check GPU temperatures stayed reasonable (OVERNIGHT_TEST.md checklist)
3. Review 1-2 trials in TensorBoard to verify logging works

### After weekend full tuning:
1. **Quick wins** (5 minutes):
   ```bash
   cd ~/benoist_rabbit_killer/ray_tune/ndi_tune_TIMESTAMP
   python -c "import pandas as pd; df = pd.read_csv('progress.csv'); \
              print(df.groupby('trial_id').last().sort_values('val_loss_p95')[['val_loss_p95', 'epoch']].head(10))"
   ```

2. **Detailed analysis** (30 minutes):
   - Run Workflow 3 (Quality vs Speed scatter plot)
   - Run Workflow 4 (Parameter impact on quality and speed)
   - Run Workflow 5 (Stopping reason distribution)

3. **Visual validation** (15 minutes):
   - Launch TensorBoard for top 5 trials
   - Check training curves are smooth
   - Verify hardware metrics look normal

4. **Decision making** (10 minutes):
   - Identify parameter settings with best quality/speed tradeoff
   - Check if any parameters had minimal impact (can remove from search space)
   - Check if ASHA was too aggressive or too lenient (adjust grace_period/reduction_factor)

5. **Extract best config for production**:
   ```python
   import pandas as pd
   import json
   from pathlib import Path
   
   experiment_dir = Path("~/benoist_rabbit_killer/ray_tune/ndi_tune_TIMESTAMP").expanduser()
   df = pd.read_csv(experiment_dir / "progress.csv")
   final_results = df.groupby('trial_id').last()
   
   # Get best trial by your chosen metric (quality, speed, or tradeoff)
   best_trial_id = final_results.sort_values('val_loss_p95').index[0]
   
   # Load params
   trial_dir = list(experiment_dir.glob(f"trial_*{best_trial_id[-8:]}"))[0]
   with open(trial_dir / "params.json") as f:
       best_params = json.load(f)
   
   print("Best hyperparameters for production training:")
   print(json.dumps(best_params, indent=2))
   
   # Save to file for easy copy-paste to config.py
   with open("best_params.json", "w") as f:
       json.dump(best_params, f, indent=2)
   ```

## Tips for Next Tuning Round

Based on this weekend's results, you can refine the search:

1. **Narrow parameter ranges**: If learning_rate=1e-4 always wins, focus search around 5e-5 to 5e-4
2. **Remove ineffective parameters**: If batch_size doesn't affect results, remove from search space
3. **Add new parameters**: If you suspect dropout or weight decay might help, add to SEARCH_SPACE
4. **Adjust ASHA settings**:
   - If good trials stopped too early: Increase grace_period or decrease reduction_factor
   - If bad trials ran too long: Decrease grace_period or increase reduction_factor

## Python Analysis Script Template

Save this as `analyze_tune_results.py` for quick analysis:

```python
#!/usr/bin/env python3
"""Quick analysis of Ray Tune results."""

import pandas as pd
import sys
from pathlib import Path

if len(sys.argv) < 2:
    print("Usage: python analyze_tune_results.py <experiment_dir>")
    sys.exit(1)

experiment_dir = Path(sys.argv[1]).expanduser()
progress_csv = experiment_dir / "progress.csv"

if not progress_csv.exists():
    print(f"Error: {progress_csv} not found")
    sys.exit(1)

# Load data
df = pd.read_csv(progress_csv)
final_results = df.groupby('trial_id').last().reset_index()

print("=" * 80)
print(f"Ray Tune Results Analysis: {experiment_dir.name}")
print("=" * 80)

# Summary statistics
print(f"\nTotal trials: {len(final_results)}")
print(f"Total epochs trained: {final_results['epoch'].sum():.0f}")
print(f"Average epochs per trial: {final_results['epoch'].mean():.1f}")
print(f"Total time: {final_results['time_total_s'].sum() / 3600:.1f} hours")

# Best results
print("\n" + "=" * 80)
print("TOP 5 TRIALS BY QUALITY (val_loss_p95)")
print("=" * 80)
top5 = final_results.sort_values('val_loss_p95').head(5)
print(top5[['trial_id', 'val_loss_p95', 'val_loss_mean', 'epoch']].to_string(index=False))

# Fastest results
print("\n" + "=" * 80)
print("TOP 5 FASTEST TRIALS (lowest epochs)")
print("=" * 80)
fastest5 = final_results.sort_values('epoch').head(5)
print(fastest5[['trial_id', 'val_loss_p95', 'val_loss_mean', 'epoch']].to_string(index=False))

# Quality/Speed tradeoff
print("\n" + "=" * 80)
print("TOP 5 EFFICIENCY (best quality per epoch)")
print("=" * 80)
final_results['efficiency'] = final_results['val_loss_p95'] / final_results['epoch']
efficient5 = final_results.sort_values('efficiency').head(5)
print(efficient5[['trial_id', 'val_loss_p95', 'epoch', 'efficiency']].to_string(index=False))

print("\n" + "=" * 80)
```

Make it executable: `chmod +x analyze_tune_results.py`

Usage: `./analyze_tune_results.py ~/benoist_rabbit_killer/ray_tune/ndi_tune_20251107_123456`

---
**Created**: November 6, 2025
**Purpose**: Comprehensive guide for extracting and analyzing Ray Tune hyperparameter search results, focusing on quality vs convergence speed tradeoffs.
