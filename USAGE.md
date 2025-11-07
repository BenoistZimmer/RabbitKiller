# NDI Bias Correction - Usage Guide

## Actions

The module supports three main actions:

### 1. Feed - CSV Ingestion
```bash
python -m ndi_bias_correction feed [options]
```

Ingest CSV files into SQLite database for training.

**Options:**
- `--csv-pattern` - Glob pattern for CSV files (default: `*Plate Test Result*.csv`)
- `--once` - Process files once and exit (default: continuous monitoring)
- `--debounce` - Seconds to wait after file detection (default: 0.5)

**Examples:**
```bash
# Watch for new files continuously
python -m ndi_bias_correction feed

# Process specific pattern once
python -m ndi_bias_correction feed --csv-pattern "test_*.csv" --once
```

---

### 2. Train - Single Training Run
```bash
python -m ndi_bias_correction train [options]
```

Train neural network with TensorBoard logging, early stopping, and hardware monitoring.

**Options:**
- `--epochs` - Number of training epochs (default: from config, 1000)
- `--batch-size` - Batch size (default: from config, 2048)
- `--learning-rate` - Learning rate (default: from config, 0.0001)
- `--validation-split` - Validation fraction (default: from config, 0.2)
- `--save-every` - Checkpoint every N epochs (default: 10)
- `--model-name` - Model name (default: timestamped)

**Examples:**
```bash
# Train with defaults
python -m ndi_bias_correction train

# Train with custom parameters
python -m ndi_bias_correction train --epochs 500 --batch-size 4096 --learning-rate 0.0005

# Train with specific model name
python -m ndi_bias_correction train --model-name my_model_v1
```

**Features:**
- ✅ TensorBoard logging (losses, metrics, hardware)
- ✅ Early stopping (patience-based)
- ✅ Hardware monitoring (GPU temp, utilization, memory)
- ✅ Automatic checkpointing (best, periodic, final)
- ✅ Resume training from checkpoint

---

### 3. Tune - Hyperparameter Optimization
```bash
python -m ndi_bias_correction tune [options]
```

Run Ray Tune hyperparameter search with ASHA scheduler and multi-GPU support.

**Options:**
- `--num-samples` - Number of trials (default: from tune_config, 20)
- `--max-epochs` - Max epochs per trial (default: from tune_config, 200)
- `--grace-period` - ASHA grace period (default: from tune_config, 20)

**Examples:**
```bash
# Full hyperparameter search (default: 20 trials)
python -m ndi_bias_correction tune

# Quick test with 3 trials
python -m ndi_bias_correction tune --num-samples 3 --max-epochs 50

# Aggressive search with more trials
python -m ndi_bias_correction tune --num-samples 50
```

**Features:**
- ✅ Multi-GPU parallel trials (1 per GPU)
- ✅ ASHA scheduler (early stopping of poor configs)
- ✅ Patience-based early stopping (within each trial)
- ✅ Automatic best config selection
- ✅ Results saved with summary table

**Search Space** (edit `tune_config.py` to customize):
- Architecture: num_layers, neurons_per_layer
- Optimization: learning_rate, batch_size, gradient_clip_max_norm
- Regularization: weight_start, decay_epochs
- Loss: percentile_loss_weight, percentile_loss_target
- Preprocessing: noise_filter_window_size

---

## Workflows

### Initial Setup
```bash
# 1. Ingest data (one-time or continuous)
python -m ndi_bias_correction feed --once

# 2. Train baseline model
python -m ndi_bias_correction train --epochs 100 --model-name baseline

# 3. View training in TensorBoard
tensorboard --logdir ~/benoist_rabbit_killer/runs
```

### Hyperparameter Optimization
```bash
# 1. Quick test (3 trials)
python -m ndi_bias_correction tune --num-samples 3 --max-epochs 50

# 2. Full search (20+ trials)
python -m ndi_bias_correction tune

# 3. Results in ~/benoist_rabbit_killer/ray_tune/ndi_tune_TIMESTAMP/
```

### Production Training
```bash
# Use best hyperparameters from tune
python -m ndi_bias_correction train \
  --learning-rate 0.000234 \
  --batch-size 2048 \
  --epochs 1000 \
  --model-name production_v1
```

---

## Configuration

### Base Config (`config.py`)
- Database paths, model settings, training params
- Early stopping: `early_stopping_patience=20`, `early_stopping_min_delta=0.0001`

### Tune Config (`tune_config.py`)
- Hyperparameter search space
- ASHA scheduler settings
- Resource allocation (CPU/GPU per trial)

---

## Output Locations

**Models:** `~/benoist_rabbit_killer/models/`
- `{model_name}_best.pth` - Best validation loss
- `{model_name}_final.pth` - Final epoch weights
- `{model_name}_epoch{N}.pth` - Periodic checkpoints

**TensorBoard:** `~/benoist_rabbit_killer/runs/{model_name}/`
- Training/validation losses
- Percentile metrics (p50, p95, p99)
- Hardware metrics (GPU temp, utilization, etc.)

**Ray Tune:** `~/benoist_rabbit_killer/ray_tune/ndi_tune_TIMESTAMP/`
- Trial results (CSV)
- Best hyperparameters
- Summary table

---

## Tips

### Early Stopping
- Default patience: 20 epochs
- To disable: Set `early_stopping_patience=0` in config.py
- To test quickly: Use `early_stopping_patience=5` for debugging

### GPU Utilization
- Train: Uses 1 GPU, ~8GB VRAM
- Tune: 2 trials in parallel (1 per GPU) with 2 GPUs
- For fractional GPU: Edit `tune_config.py` → `RESOURCES_PER_TRIAL = {"gpu": 0.5}`

### Search Space Customization
Edit `tune_config.py`:
```python
SEARCH_SPACE = {
    "learning_rate": tune.loguniform(1e-5, 1e-3),
    "batch_size": tune.choice([1024, 2048, 4096]),
    # Add/remove parameters as needed
}
```

### Performance
- Startup: ~23s (data loading)
- Training: ~14s/epoch (batch_size=2048)
- Full tune (20 trials): ~100-120 minutes
