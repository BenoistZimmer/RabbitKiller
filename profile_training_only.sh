#!/bin/bash
# Profile ONLY the training loop, excluding data loading
# 
# Usage:
#   1. Run: bash profile_training_only.sh
#   2. Wait for "Press ENTER when py-spy is attached" message
#   3. In another terminal, run the py-spy command shown
#   4. Press ENTER in the first terminal to start training
#   5. When training completes, Ctrl+C in py-spy terminal
#   6. View profile_training_only.speedscope at speedscope.app

echo "Installing py-spy if not available..."
pip install py-spy --quiet

echo ""
echo "Starting profiling script..."
echo "Follow the on-screen instructions to attach py-spy"
echo ""

python profile_training_only.py
