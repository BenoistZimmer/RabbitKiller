#!/bin/bash
# Quick fix for Ray Tune on Linux machine
# Fixes: 1) storage_path deprecation, 2) model initialization error
# Apply this patch or re-sync your code from Windows

echo "Fixing Ray Tune issues..."

ACTION_TUNE_FILE="/home/usipadmin/benoist_rabbit_killer/NDI_bias_correction/ndi_bias_correction/action_tune.py"

if [ ! -f "$ACTION_TUNE_FILE" ]; then
    echo "Error: $ACTION_TUNE_FILE not found"
    exit 1
fi

# Backup original
cp "$ACTION_TUNE_FILE" "${ACTION_TUNE_FILE}.backup_$(date +%Y%m%d_%H%M%S)"

echo "1. Fixing storage_path deprecation..."
# Replace local_dir with storage_path
sed -i 's/local_dir=str(tune_dir),/storage_path=str(tune_dir),  # Updated from deprecated local_dir/' "$ACTION_TUNE_FILE"

echo "2. Adding warning filter..."
# Add warning filter after imports (check if not already present)
if ! grep -q "warnings.filterwarnings.*pynvml" "$ACTION_TUNE_FILE"; then
    sed -i '/from torch.utils.data import DataLoader/a\\nimport warnings\n# Suppress FutureWarning from PyTorch about pynvml (harmless)\nwarnings.filterwarnings("ignore", message=".*pynvml package is deprecated.*", category=FutureWarning)' "$ACTION_TUNE_FILE"
fi

echo "3. Fixing model initialization (BiasCorrectionNetwork parameters)..."
# This is the critical fix - replace the model creation block
# Find the block starting with "model = BiasCorrectionNetwork(" and replace it

# Create a temporary Python script to do the replacement
cat > /tmp/fix_model_init.py << 'EOFPYTHON'
import sys
import re

with open(sys.argv[1], 'r') as f:
    content = f.read()

# Find and replace the model initialization block
old_pattern = r'''    model = BiasCorrectionNetwork\(
        input_size=input_size,
        output_size=output_size,
        num_layers=trial_config\.num_layers,
        neurons_per_layer=trial_config\.neurons_per_layer,
    \)'''

new_code = '''    # Temporarily override the config module to use trial-specific values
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
        config_module.config = old_config'''

# Use re.DOTALL to match across multiple lines
content = re.sub(old_pattern, new_code, content, flags=re.DOTALL)

with open(sys.argv[1], 'w') as f:
    f.write(content)

print("✓ Model initialization fixed")
EOFPYTHON

python3 /tmp/fix_model_init.py "$ACTION_TUNE_FILE"
rm /tmp/fix_model_init.py

echo ""
echo "✅ All fixes applied!"
echo "✓ Backup saved to ${ACTION_TUNE_FILE}.backup_*"
echo ""
echo "Now run again: python -m ndi_bias_correction tune"
