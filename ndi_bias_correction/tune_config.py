"""
Hyperparameter search space configuration for Ray Tune.

This module provides a clean, maintainable way to define which config parameters
to optimize and their search spaces. Simply comment/uncomment parameters or modify
search ranges to customize the hyperparameter search.

Each parameter maps directly to a config.py variable and uses Ray Tune's search
space API (tune.choice, tune.loguniform, tune.uniform, etc.).
"""

from ray import tune


# ==============================================================================
# HYPERPARAMETER SEARCH SPACE
# ==============================================================================
# Define which parameters to optimize and their possible values.
# Comment out any parameter you don't want to tune (it will use config.py default).

SEARCH_SPACE = {
    # -------------------------------------------------------------------------
    # NEURAL NETWORK ARCHITECTURE
    # -------------------------------------------------------------------------
    # Network depth: How many hidden layers?
    "num_layers": tune.choice([3, 4, 5]),
    
    # Network width: How many neurons per layer?
    "neurons_per_layer": tune.choice([64,  2048]),
    
    # -------------------------------------------------------------------------
    # OPTIMIZATION HYPERPARAMETERS
    # -------------------------------------------------------------------------
    # Learning rate: Most impactful parameter for convergence
    # Testing 0.001 (conservative, stable) vs 0.01 (moderate, faster convergence)
    "learning_rate": tune.choice([0.001, 0.01]),
    
    # Batch size: Powers of 2 for GPU efficiency
    #"batch_size": tune.choice([512, 1024, 2048, 4096]),
    
    # Gradient clipping: Prevent exploding gradients
    #"gradient_clip_max_norm": tune.choice([0.5, 1.0, 2.0, 5.0]),
    
    # -------------------------------------------------------------------------
    # REGULARIZATION SCHEDULE
    # -------------------------------------------------------------------------
    # Initial regularization weight (1.0 = strong constraint on T2)
    #"regularization_weight_start": tune.uniform(0.5, 2.0),
    
    # Decay schedule: How many epochs to reach final regularization weight?
    #"regularization_decay_epochs": tune.choice([20, 50, 100, 200]),
    
    # -------------------------------------------------------------------------
    # LOSS FUNCTION TUNING
    # -------------------------------------------------------------------------
    # Percentile loss weight: Balance mean vs worst-case performance
    # 0.0 = pure mean loss, 1.0 = pure percentile loss
    #"percentile_loss_weight": tune.uniform(0.5, 1.0),
    
    # Which percentile to target in loss (90th, 95th, or 99th)
    #"percentile_loss_target": tune.choice([90, 95, 99]),
    
    # -------------------------------------------------------------------------
    # DATA PREPROCESSING
    # -------------------------------------------------------------------------
    # Noise filter window size (must be odd)
    #"noise_filter_window_size": tune.choice([11, 21, 31, 51]),
    
    # -------------------------------------------------------------------------
    # EARLY STOPPING - TUNED FOR WEEKEND RUN
    # -------------------------------------------------------------------------
    # Patience: How many epochs without improvement before stopping?
    # Min delta: Minimum improvement to count as "progress"
    # 
    # UPDATED FOR WEEKEND RUN: Very conservative to ensure thorough exploration
    #   - patience: 200 (allow very slow final convergence)
    #   - min_delta: 0.000001mm (1 micrometer - extremely sensitive)
    # 
    # This ensures trials will run for a LONG time and only stop when truly
    # plateaued. Better to take the full weekend on fewer trials with high
    # quality results than rush through many trials that stop prematurely.
    "early_stopping_patience": 200,      # Very patient - allow extremely slow convergence
    "early_stopping_min_delta": 0.000001, # Extremely sensitive - 1 micrometer
}


# ==============================================================================
# EXAMPLE: MINIMAL SEARCH SPACE
# ==============================================================================
# Uncomment this and comment SEARCH_SPACE above for quick testing

# SEARCH_SPACE = {
#     "learning_rate": tune.choice([1e-4, 5e-4, 1e-3]),
#     "batch_size": tune.choice([1024, 2048]),
# }


# ==============================================================================
# RAY TUNE RESOURCE ALLOCATION
# ==============================================================================

# Resources per trial - adjust based on your hardware
# 
# UPDATED: Fractional GPU allocation for better utilization with light models
# When testing small networks (3-4 layers, 64-128 neurons), they only use ~10% GPU
# With optimized architecture (3 layers × 64 neurons), we can pack even more trials!
#
# GPU allocation: 0.25 GPU per trial × 8 trials = 2 GPUs (full utilization)
# CPU allocation: 3 cores per trial × 8 trials = 24 cores
# Leaves 8 cores free for DataLoader workers (num_workers=4 × 8 trials could use up to 32, but workers are mostly idle)
#
# This maximizes throughput for small models while keeping GPU memory comfortable

RESOURCES_PER_TRIAL = {
    "cpu": 3,      # CPU cores per trial (3 × 8 trials = 24 cores, leaves 8 free for DataLoader)
    "gpu": 0.25,   # 0.25 GPU per trial = 8 parallel trials with 2 GPUs
}

# Alternative: Moderate allocation (4 parallel trials, good balance)
# RESOURCES_PER_TRIAL = {
#     "cpu": 7,      # CPU cores per trial (7 × 4 trials = 28 cores, leaves 4 free)
#     "gpu": 0.5,    # 0.5 GPU per trial = 4 parallel trials with 2 GPUs
# }

# Alternative: Conservative allocation (only 2 parallel trials for heavy models)
# Use this if you see OOM errors or want to ensure heavy models run fast
# RESOURCES_PER_TRIAL = {
#     "cpu": 16,     # CPU cores per trial (16 × 2 trials = 32 cores total)
#     "gpu": 1,      # 1 GPU per trial = 2 parallel trials with 2 GPUs
# }


# ==============================================================================
# SCHEDULER CONFIGURATION
# ==============================================================================

# ASHA (Async Successive Halving Algorithm) - Early stopping for bad trials
# Stops poor performers to focus resources on promising configs
#
# PROBLEM IDENTIFIED: grace_period=100 was too low for slow convergence problem
# (trials need ~1300 epochs to fully converge, not 100).
#
# SOLUTION: Keep ASHA enabled (it's useful!) but with much higher grace period
# to let trials show their true potential before pruning.

SCHEDULER_CONFIG = {
    "scheduler": "asha",  # KEEP ENABLED - stops genuinely bad trials
    "metric": "val_loss_p95",  # Optimize 95th percentile validation loss
    "mode": "min",  # Minimize the metric
    
    # ASHA-specific settings (tuned for slow convergence)
    "max_t": 2000,  # Maximum training epochs per trial
    "grace_period": 500,  # Let trials run 500 epochs before comparing (up from 100)
                          # This is ~40% of expected convergence, enough to differentiate
    "reduction_factor": 3,  # Prune worst 2/3 at each rung (standard value)
    
    # ASHA rungs with these settings: 500, 1500 epochs
    # Only trials still performing poorly at epoch 500 will be stopped.
    # Most trials should converge naturally before 1500 via patience.
}


# ==============================================================================
# SEARCH ALGORITHM
# ==============================================================================

# Search algorithm configuration
# Ray Tune supports intelligent search algorithms that learn from previous trials
# to focus on promising regions of the hyperparameter space.
#
# Options:
#   - None (default): Random sampling - simple, no dependencies
#   - "optuna": Bayesian optimization - learns from trials, converges faster
#   - "hyperopt": Tree-structured Parzen Estimator - similar to Optuna
#   - "bayesopt": Gaussian Process - smooth parameter spaces
#
# Random vs Bayesian (20 trials example):
#   - Random: Tests 20 random points (0.05% coverage)
#   - Bayesian: Tests ~5 random, then focuses on promising regions
#               Effective coverage: 2-3x random search
#
# Recommendation: Start with None (random), add Optuna if results unsatisfactory

SEARCH_CONFIG = {
    # CORRECTED TIMING ESTIMATES (with patience=0, ASHA disabled):
    # 
    # Previous validation showed trials need ~1300+ epochs to converge naturally.
    # At 14s/epoch with 2 parallel GPUs:
    #   - Full convergence: 1300 epochs × 14s = ~5 hours per trial
    #   - With 2 GPUs parallel: ~5 hours wall time per pair
    # 
    # Weekend estimates (48 hours available):
    #   - 10 samples: ~25 hours (5 pairs × 5 hours)
    #   - 16 samples: ~40 hours (8 pairs × 5 hours) - RECOMMENDED for weekend
    #   - 20 samples: ~50 hours (10 pairs × 5 hours) - needs full weekend
    # 
    # WEEKEND CONFIGURATION: With very conservative patience (200), trials will
    # run MUCH longer. But Ray Tune parallelizes with 4 trials simultaneously:
    #   - Expected: 8-12 hours per trial (with very patient early stopping)
    #   - 4 parallel trials (0.5 GPU each): 4 trials simultaneously
    #   - Full weekend (~60 hours Fri evening to Mon morning): ~6-8 batches
    #   - Total capacity: 24-32 trials minimum
    # 
    # SEARCH SPACE COVERAGE:
    #   - 20 unique configs (4 depths × 5 widths)
    #   - Classical random search: 2-5x combinations = 40-100 trials
    #   - 50 trials = 2.5x coverage (good statistics, multiple tests per config)
    # 
    # REALISTIC FOR FULL WEEKEND: 50 samples
    #   - ASHA will stop bad trials early (grace_period=500), freeing resources
    #   - Mix of fast (3-5h) and slow (10-15h) trials
    #   - Search space: 40 unique configs (4 depths × 5 widths × 2 LRs)
    #   - 50 trials = 1.25x coverage per config (optimal for Bayesian learning)
    #   - Bayesian optimization focuses on promising configs after ~12 random trials
    #   - Comprehensive exploration of architecture and learning rate interaction
    "num_samples": 50,  # WEEKEND: Bayesian optimization with 4-parallel execution
    
    # Bayesian optimization (Optuna) - learns from trials and focuses on best regions
    # After ~10 random trials, starts exploiting knowledge to test promising configs
    # More efficient than pure random search for same number of trials
    "search_alg": "optuna",
    
    # Option 2: Random sampling (no learning, pure exploration)
    # Use this if you want completely unbiased sampling
    #"search_alg": None,
    
    # Option 2: Bayesian optimization (install: pip install optuna)
    # Re-enable after getting baseline convergence data
    #"search_alg": "optuna",
    
    # Option 3: HyperOpt TPE (install: pip install hyperopt)
    # "search_alg": "hyperopt",
}


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def get_search_space():
    """Get the hyperparameter search space for Ray Tune."""
    return SEARCH_SPACE


def get_resources_per_trial():
    """Get resource allocation for each trial."""
    return RESOURCES_PER_TRIAL


def get_scheduler_config():
    """Get scheduler configuration."""
    return SCHEDULER_CONFIG


def get_search_config():
    """Get search algorithm configuration."""
    return SEARCH_CONFIG


def validate_search_space():
    """Validate that all search space keys correspond to config parameters.
    
    This helps catch typos early - raises ValueError if unknown parameter.
    """
    from . import config
    
    valid_params = {k for k in dir(config.config) if not k.startswith('_')}
    search_params = set(SEARCH_SPACE.keys())
    
    invalid = search_params - valid_params
    if invalid:
        raise ValueError(
            f"Unknown config parameters in search space: {invalid}\n"
            f"Valid parameters: {sorted(valid_params)}"
        )
    
    print(f"✓ Search space validated: {len(search_params)} parameters")
    return True
