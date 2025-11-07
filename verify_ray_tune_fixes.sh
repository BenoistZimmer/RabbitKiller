#!/bin/bash
# Verification script to check if Ray Tune files are properly updated on Linux
# Run this on Linux: bash verify_ray_tune_fixes.sh

echo "=========================================="
echo "Ray Tune Files Verification"
echo "=========================================="
echo ""

ACTION_TUNE="/home/usipadmin/benoist_rabbit_killer/NDI_bias_correction/ndi_bias_correction/action_tune.py"

if [ ! -f "$ACTION_TUNE" ]; then
    echo "❌ ERROR: $ACTION_TUNE not found!"
    exit 1
fi

echo "Checking $ACTION_TUNE for required fixes..."
echo ""

# Check 1: storage_path (not local_dir)
echo "1. Checking for storage_path (not local_dir)..."
if grep -q "storage_path=str(tune_dir)" "$ACTION_TUNE"; then
    echo "   ✅ PASS: Found storage_path"
else
    if grep -q "local_dir=str(tune_dir)" "$ACTION_TUNE"; then
        echo "   ❌ FAIL: Still using deprecated local_dir"
        echo "   FIX: Change 'local_dir=str(tune_dir)' to 'storage_path=str(tune_dir)'"
    else
        echo "   ⚠️  WARNING: Neither storage_path nor local_dir found"
    fi
fi
echo ""

# Check 2: Warning filter for pynvml
echo "2. Checking for pynvml warning filter..."
if grep -q "warnings.filterwarnings.*pynvml" "$ACTION_TUNE"; then
    echo "   ✅ PASS: Found pynvml warning filter"
else
    echo "   ⚠️  OPTIONAL: No pynvml warning filter (harmless warning will appear)"
    echo "   FIX: Add after imports: warnings.filterwarnings('ignore', message='.*pynvml.*', category=FutureWarning)"
fi
echo ""

# Check 3: Model initialization (config override)
echo "3. Checking for proper model initialization..."
if grep -q "config_module.config = trial_config" "$ACTION_TUNE"; then
    echo "   ✅ PASS: Found config override for model initialization"
else
    echo "   ❌ FAIL: Missing config override - model will fail!"
    echo "   FIX: Replace BiasCorrectionNetwork call with config override pattern"
    echo "   See FIX_RAY_TUNE.md Fix #3"
fi
echo ""

# Check 4: tune.report() using dict
echo "4. Checking for tune.report() dictionary format..."
if grep -q 'tune.report({' "$ACTION_TUNE"; then
    echo "   ✅ PASS: Found tune.report() with dictionary"
else
    if grep -q 'tune.report(' "$ACTION_TUNE"; then
        echo "   ❌ FAIL: tune.report() not using dictionary format"
        echo "   FIX: Change tune.report(epoch=...) to tune.report({'train_loss': ...})"
        echo "   See FIX_RAY_TUNE.md Fix #4"
    else
        echo "   ⚠️  WARNING: No tune.report() found"
    fi
fi
echo ""

echo "=========================================="
echo "Summary"
echo "=========================================="

# Count passes
passes=0
if grep -q "storage_path=str(tune_dir)" "$ACTION_TUNE"; then ((passes++)); fi
if grep -q "config_module.config = trial_config" "$ACTION_TUNE"; then ((passes++)); fi
if grep -q 'tune.report({' "$ACTION_TUNE"; then ((passes++)); fi

echo "Critical fixes: $passes / 3"
echo ""

if [ $passes -eq 3 ]; then
    echo "✅ All critical fixes present! Ray Tune should work."
    echo ""
    echo "Note: The pynvml deprecation warning is from PyTorch itself,"
    echo "not from our code. It's harmless and can be ignored or"
    echo "suppressed with the warning filter (optional)."
else
    echo "❌ Missing critical fixes! Ray Tune will fail."
    echo ""
    echo "SOLUTION: Copy the updated action_tune.py from Windows:"
    echo "  scp d:\\_Sources\\NDI_bias_correction\\ndi_bias_correction\\action_tune.py \\"
    echo "      usipadmin@linux-machine:/home/usipadmin/benoist_rabbit_killer/NDI_bias_correction/ndi_bias_correction/"
    echo ""
    echo "OR follow manual fixes in FIX_RAY_TUNE.md"
fi

echo ""
echo "=========================================="
