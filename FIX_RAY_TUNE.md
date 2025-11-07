# Manual Fix for Ray Tune on Linux

## Problems
1. `DeprecationWarning: The 'local_dir' argument is deprecated`
2. `TypeError: BiasCorrectionNetwork.__init__() got an unexpected keyword argument 'num_layers'`

## Solution Options

### Option 1: Re-sync Code from Windows (EASIEST - RECOMMENDED)
The Windows code already has all fixes. Just sync it to Linux:

```bash
# On Linux machine, pull latest code
cd /home/usipadmin/benoist_rabbit_killer/NDI_bias_correction
git pull  # if using git
# OR copy files from Windows
```

### Option 2: Manual Edit
Edit `/home/usipadmin/benoist_rabbit_killer/NDI_bias_correction/ndi_bias_correction/action_tune.py`

**Fix 1: Line ~270** (in the `tune.run()` call):
```python
# BEFORE:
        local_dir=str(tune_dir),

# AFTER:
        storage_path=str(tune_dir),  # Updated from deprecated local_dir
```

**Fix 2: Line ~15** (after imports, before `from ray import tune`):
```python
# ADD THESE LINES:
import warnings
# Suppress FutureWarning from PyTorch about pynvml (harmless)
warnings.filterwarnings("ignore", message=".*pynvml package is deprecated.*", category=FutureWarning)
```

**Fix 3: Line ~105** (model creation - **CRITICAL FIX**):
```python
# BEFORE:
    model = BiasCorrectionNetwork(
        input_size=input_size,
        output_size=output_size,
        num_layers=trial_config.num_layers,
        neurons_per_layer=trial_config.neurons_per_layer,
    )
    model = model.to(device)

# AFTER:
    # Temporarily override the config module to use trial-specific values
    # (BiasCorrectionNetwork reads from config.config)
    import ndi_bias_correction.config as config_module
    old_config = config_module.config
    config_module.config = trial_config
    
    try:
        model = BiasCorrectionNetwork(
            input_size=input_size,
            output_size=output_size,
        )
    finally:
        # Restore original config
        config_module.config = old_config
    
    model = model.to(device)
```

**Fix 4: Line ~61** (tune.report() - **CRITICAL FIX**):
```python
# BEFORE:
        tune.report(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            val_loss_p95=val_loss_p95,
            val_loss_mean=val_loss_mean,
            regularization_weight=reg_weight,
            learning_rate=learning_rate,
        )

# AFTER:
        # In newer Ray versions, tune.report() takes metrics as a dict
        tune.report({
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_loss_p95": val_loss_p95,
            "val_loss_mean": val_loss_mean,
            "regularization_weight": reg_weight,
            "learning_rate": learning_rate,
            "training_iteration": epoch,  # ASHA uses this for scheduling
        })
```

### Option 3: Re-sync Code from Windows
If you have Git or rsync setup:

**Using Git:**
```bash
cd /home/usipadmin/benoist_rabbit_killer/NDI_bias_correction
git pull origin main
```

**Using rsync from Windows PowerShell:**
```powershell
# From Windows machine
rsync -avz d:\_Sources\NDI_bias_correction\ usipadmin@linux-machine:/home/usipadmin/benoist_rabbit_killer/NDI_bias_correction/
```

## After Fix

Run the tuning again:
```bash
conda activate RabbitKiller
cd /home/usipadmin/benoist_rabbit_killer/NDI_bias_correction
python -m ndi_bias_correction tune
```

The deprecation warning should be gone and Ray Tune should start successfully.

## What Was Changed

1. **storage_path instead of local_dir**: Ray Tune updated their API in newer versions
2. **Warning filter**: Suppresses harmless FutureWarning from PyTorch about pynvml package name

Both changes are backward compatible and will work with both old and new Ray versions.
