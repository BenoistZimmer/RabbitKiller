#!/bin/bash
# Setup script for Ray Tune on Linux machine
# Run this on your Linux machine with: bash setup_ray_linux.sh

set -e  # Exit on error

echo "=================================="
echo "Ray Tune Setup for NDI Bias Correction"
echo "=================================="
echo ""

# Activate conda environment
echo "Activating conda environment: RabbitKiller"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate RabbitKiller

if [ "$CONDA_DEFAULT_ENV" != "RabbitKiller" ]; then
    echo "❌ Error: Failed to activate RabbitKiller environment."
    echo "   Please ensure the environment exists: conda env list"
    exit 1
fi

echo "✓ Activated conda environment: $CONDA_DEFAULT_ENV"
echo "✓ Using Python: $(python --version)"
echo ""

# Install Ray from conda-forge
echo "Installing Ray and dependencies from conda-forge..."
echo "  - ray-tune: Hyperparameter optimization framework"
echo "  - tensorboard: Training visualization (if not already installed)"
echo ""

conda install -y -c conda-forge ray-tune tensorboard

# Install optuna from conda-forge
echo ""
echo "Installing optuna from conda-forge..."
echo "  - optuna: Bayesian optimization for Ray Tune (smart hyperparameter search)"
conda install -y -c conda-forge optuna

# Install nvidia-ml-py via pip (not available in conda)
echo ""
echo "Installing nvidia-ml-py via pip..."
echo "  - nvidia-ml-py: GPU hardware monitoring"
pip install nvidia-ml-py

echo ""
echo "=================================="
echo "✅ Ray Tune Setup Complete!"
echo "=================================="
echo ""
echo "Installed packages:"
echo "  - ray[tune]: Hyperparameter optimization framework"
echo "  - tensorboard: Training visualization (ensured latest version)"
echo "  - optuna: Bayesian optimization for intelligent hyperparameter search"
echo "  - nvidia-ml-py: GPU hardware monitoring (temperature, utilization, etc.)"
echo "  - optuna: Bayesian optimization (intelligent hyperparameter search)"
echo ""
echo "Next steps:"
echo "  1. Verify installation: python -c 'import ray; print(ray.__version__)'"
echo "  2. Run hyperparameter search: python -m ndi_bias_correction.action_tune"
echo ""
echo "Multi-GPU usage:"
echo "  Ray will automatically detect and use both GPUs"
echo "  Check GPU allocation during run with: nvidia-smi"
echo ""
