# ReduceLROnPlateau Implementation - Test Configuration

## What Was Implemented

**Learning Rate Scheduler:** ReduceLROnPlateau automatically reduces the learning rate when validation loss stops improving.

### How It Works

1. **Monitor validation loss** after each epoch
2. **Count epochs without improvement** (improvement < threshold)
3. **When patience epochs pass without improvement:**
   - Reduce LR: `new_lr = current_lr × factor`
   - Print notification: "Reducing learning rate to X.XXXXX"
4. **Continue until LR reaches minimum** (lr_scheduler_min_lr)

### Benefits

- **Faster initial convergence**: High LR (0.001) learns quickly early
- **Fine-tuning at end**: Low LR (→0.00001) for final precision
- **Automatic adaptation**: No manual LR tuning needed
- **Expected speedup**: 1300 epochs → 400-600 epochs (2-3x faster!)

## Configuration Added to config.py

```python
# Learning rate scheduler (ReduceLROnPlateau)
use_lr_scheduler=True,  # Enable/disable learning rate scheduler
lr_scheduler_type="plateau",  # Type: "plateau", "step", "cosine", or None
lr_scheduler_factor=0.5,  # Multiply LR by this when plateau detected (0.5 = halve LR)
lr_scheduler_patience=10,  # Epochs without improvement before reducing LR
lr_scheduler_min_lr=1e-6,  # Minimum learning rate (0.000001)
lr_scheduler_threshold=0.0001,  # Min improvement to count as "progress" (mm)
```

### Key Parameters

**lr_scheduler_patience=10:**
- Wait 10 epochs without improvement before reducing LR
- Smaller than early_stopping_patience (20) so LR reduces before stopping
- This gives the model a "second chance" with lower LR

**lr_scheduler_factor=0.5:**
- Each reduction halves the learning rate
- Progression: 0.001 → 0.0005 → 0.00025 → 0.000125 → 0.0000625 → ...
- Typical training might reduce 3-5 times before converging

**lr_scheduler_threshold=0.0001:**
- Same as early_stopping_min_delta
- Consistent definition of "improvement"

## Test Run Configuration

### Lightest Network (Fastest Convergence)

Edit `config.py`:
```python
# Lightest architecture
num_layers=3
neurons_per_layer=64

# Extended epochs for full convergence test
num_epochs=2000  # Safety limit (likely stops much earlier via patience)

# LR scheduler enabled (already set above)
use_lr_scheduler=True

# Early stopping - let it run longer to see LR scheduler in action
early_stopping_patience=100  # Increased from 20
early_stopping_min_delta=0.00001  # 10x more sensitive (was 0.0001)
```

### Expected Behavior

**Phase 1: Initial rapid learning (LR=0.001)**
- Epochs 1-100: Fast convergence
- val_loss_p95: 1.50 → 1.10mm

**Phase 2: First plateau (LR reduction #1)**
- Epoch ~110: "Reducing learning rate to 0.0005"
- Epochs 110-200: Continued improvement with lower LR
- val_loss_p95: 1.10 → 1.07mm

**Phase 3: Second plateau (LR reduction #2)**
- Epoch ~210: "Reducing learning rate to 0.00025"
- Epochs 210-300: Fine-tuning
- val_loss_p95: 1.07 → 1.065mm

**Phase 4: Final convergence**
- Epoch ~310-400: Possibly 1-2 more LR reductions
- val_loss_p95: 1.065 → 1.062mm (minimal improvement)
- Epoch ~400-500: Early stopping triggers (100 epochs without >0.00001mm improvement)

**Total time estimate:**
- 400-600 epochs × 14s/epoch = **~1.5-2.5 hours**
- Compare to previous: 1300+ epochs × 14s = **~5+ hours**
- **Speedup: 2-3x faster convergence!**

## How to Run Test

```bash
# On Linux machine
cd /home/usipadmin/benoist_rabbit_killer/NDI_bias_correction

# Edit config.py (parameters above)
nano ndi_bias_correction/config.py

# Run training
python -m ndi_bias_correction train --epochs 2000

# Monitor in another terminal
watch -n 1 nvidia-smi  # Watch GPU usage
tail -f logs/training.log  # Watch for "Reducing learning rate" messages
```

## What to Watch For

### Console Output
Look for lines like:
```
Epoch 110: LR=0.001000 → 0.000500 (Reducing learning rate of group 0 to 5.0000e-04)
Epoch 210: LR=0.000500 → 0.000250
Epoch 310: LR=0.000250 → 0.000125
...
```

### TensorBoard
```bash
tensorboard --logdir ~/benoist_rabbit_killer/models/runs
```

Look at:
- **Hyperparameters/learning_rate**: Should show step-down pattern
- **Validation/val_loss_p95**: Should show continued improvement after each LR reduction
- **Training/train_loss**: Might show small "jumps" when LR reduces (normal)

## Interpreting Results

### Success Indicators
✅ **LR reduces 3-5 times** before stopping
✅ **Each reduction brings new improvement** in val_loss
✅ **Total epochs: 400-600** (much less than 1300)
✅ **Final val_loss_p95: ~1.060-1.065mm** (comparable to validation run)

### Potential Issues
❌ **LR reduces immediately** (epoch 10-20):
   - Initial LR too high → reduce learning_rate to 0.0005
❌ **LR never reduces**:
   - Patience too high → reduce lr_scheduler_patience to 5
❌ **Stops too early** (epoch 100-200):
   - early_stopping_patience too low → increase to 150-200

## Next Steps After Test

1. **If convergence < 2 hours (< 500 epochs):**
   - Weekend run can do **48h / 1.5h / 2 GPUs = ~32 trials**
   - Update tune_config.py: num_samples = 30

2. **If convergence ~ 2-3 hours (500-800 epochs):**
   - Weekend run can do **48h / 2.5h / 2 GPUs = ~20 trials**
   - Update tune_config.py: num_samples = 20

3. **If convergence still > 4 hours (1000+ epochs):**
   - LR scheduler didn't help much
   - Weekend run: num_samples = 12-16
   - Consider tuning initial learning_rate itself

## Summary

- ✅ **ReduceLROnPlateau implemented** in train_core.py
- ✅ **Configuration added** to config.py (enabled by default)
- ✅ **Works with existing early stopping** (patience_scheduler < patience_early_stop)
- ✅ **Ready to test** with lightest config (3 layers, 64 neurons)
- ✅ **Expected: 2-3x speedup** in convergence time

Run the test tonight and tomorrow we'll analyze:
1. How many LR reductions occurred
2. Final convergence time
3. Whether to tune initial LR or keep scheduler settings
