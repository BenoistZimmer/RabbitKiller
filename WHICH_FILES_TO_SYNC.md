# Which Files Must Match Between Windows and Linux

## Critical File: action_tune.py

**Location**: `ndi_bias_correction/action_tune.py`

This is the **ONLY** file that needs to be identical between Windows and Linux for Ray Tune to work.

### How to Verify on Linux:

```bash
cd /home/usipadmin/benoist_rabbit_killer/NDI_bias_correction
bash verify_ray_tune_fixes.sh
```

This will check if all 4 fixes are present.

---

## About the pynvml Deprecation Warning

**The warning you see**:
```
FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead.
```

**Important**: This warning comes from **PyTorch itself** (in `torch/cuda/__init__.py`), NOT from your code!

### Why it appears:
- PyTorch imports `pynvml` directly for GPU monitoring
- The `pynvml` package was renamed to `nvidia-ml-py`
- PyTorch hasn't updated their code yet
- The package `nvidia-ml-py` provides backward compatibility by exposing `pynvml`

### Is it a problem?
**NO!** This is completely harmless:
- ✅ Your code will work perfectly
- ✅ GPU monitoring works correctly
- ✅ It's just a future warning about PyTorch's internal code

### Can you suppress it?
**Yes**, the warning filter in `action_tune.py` (Fix #2) suppresses it:
```python
import warnings
warnings.filterwarnings("ignore", message=".*pynvml package is deprecated.*", category=FutureWarning)
```

But even if this filter is missing, it's just a cosmetic issue - everything will still work.

---

## The 4 Fixes in action_tune.py

### Fix 1: storage_path (CRITICAL)
**Line ~273**: `local_dir=str(tune_dir)` → `storage_path=str(tune_dir)`

### Fix 2: Warning filter (OPTIONAL - cosmetic)
**Line ~22**: Add warning filter after imports

### Fix 3: Model initialization (CRITICAL)
**Line ~105**: Override `config_module.config` before creating model

### Fix 4: tune.report() format (CRITICAL)
**Line ~62**: Use dictionary format `tune.report({...})` instead of keyword args

---

## Quick Check Commands

On **Linux**, run these to verify:

```bash
# Check Fix #1 (storage_path)
grep -n "storage_path" /home/usipadmin/benoist_rabbit_killer/NDI_bias_correction/ndi_bias_correction/action_tune.py

# Check Fix #3 (config override)
grep -n "config_module.config = trial_config" /home/usipadmin/benoist_rabbit_killer/NDI_bias_correction/ndi_bias_correction/action_tune.py

# Check Fix #4 (tune.report dict)
grep -n "tune.report({" /home/usipadmin/benoist_rabbit_killer/NDI_bias_correction/ndi_bias_correction/action_tune.py
```

Each command should return **exactly one line** with a line number.

If any command returns nothing, that fix is missing!

---

## How to Sync from Windows to Linux

### Option 1: SCP (Recommended)
From Windows PowerShell:
```powershell
scp d:\_Sources\NDI_bias_correction\ndi_bias_correction\action_tune.py usipadmin@<linux-ip>:/home/usipadmin/benoist_rabbit_killer/NDI_bias_correction/ndi_bias_correction/
```

### Option 2: Git
If you're using Git:
```bash
# On Linux
cd /home/usipadmin/benoist_rabbit_killer/NDI_bias_correction
git pull
```

### Option 3: Compare File Sizes
Quick sanity check:

**Windows**:
```powershell
(Get-Item d:\_Sources\NDI_bias_correction\ndi_bias_correction\action_tune.py).Length
```

**Linux**:
```bash
wc -c /home/usipadmin/benoist_rabbit_killer/NDI_bias_correction/ndi_bias_correction/action_tune.py
```

Should be around **10,500-11,000 bytes** (with all fixes).

---

## Other Files (Don't Need to Match Exactly)

These files should be similar but minor differences are OK:

- `tune_config.py` - Only needs correct SEARCH_SPACE and SEARCH_CONFIG
- `config.py` - Base config, not critical for Ray Tune
- `model.py` - No changes needed
- `train_core.py` - Shared training logic, should match
- `hardware_monitor.py` - Optional, for GPU monitoring

---

## TL;DR - What to Do Now

1. **Run verification on Linux**:
   ```bash
   cd /home/usipadmin/benoist_rabbit_killer/NDI_bias_correction
   bash verify_ray_tune_fixes.sh
   ```

2. **If it says "All critical fixes present"**:
   - ✅ You're good! The pynvml warning is from PyTorch and is harmless.
   - Just run: `python -m ndi_bias_correction tune`

3. **If it says "Missing critical fixes"**:
   - Copy `action_tune.py` from Windows to Linux (use SCP or manual copy)
   - Run verification again

4. **Ignore the pynvml warning** - it's cosmetic and doesn't affect functionality.

---

**Created**: November 6, 2025  
**Purpose**: Clarify which files need to match and explain the harmless pynvml warning
