"""
Hyperparameter Search Space Analysis

This script calculates the order of magnitude of the hyperparameter search.
"""

# Current SEARCH_SPACE in tune_config.py
search_space = {
    "num_layers": [3, 4, 5, 6],  # 4 choices
    "neurons_per_layer": [64, 128, 512, 1024, 2048],  # 5 choices
    # "learning_rate": "continuous",  # COMMENTED OUT (using default)
    "batch_size": [512, 1024, 2048, 4096],  # 4 choices
    "gradient_clip_max_norm": [0.5, 1.0, 2.0, 5.0],  # 4 choices
    "regularization_weight_start": "continuous [0.5-2.0]",  # continuous
    "regularization_decay_epochs": [20, 50, 100, 200],  # 4 choices
    "percentile_loss_weight": "continuous [0.5-1.0]",  # continuous
    "percentile_loss_target": [90, 95, 99],  # 3 choices
    "noise_filter_window_size": [11, 21, 31, 51],  # 4 choices
}

# Calculate discrete combinations (ignoring continuous parameters)
discrete_combinations = 4 * 5 * 4 * 4 * 4 * 3 * 4
print("=" * 70)
print("HYPERPARAMETER SEARCH SPACE ANALYSIS")
print("=" * 70)
print()

print("📊 Discrete Parameters:")
print(f"  • num_layers: 4 choices")
print(f"  • neurons_per_layer: 5 choices")
print(f"  • batch_size: 4 choices")
print(f"  • gradient_clip_max_norm: 4 choices")
print(f"  • regularization_decay_epochs: 4 choices")
print(f"  • percentile_loss_target: 3 choices")
print(f"  • noise_filter_window_size: 4 choices")
print()

print("📈 Continuous Parameters:")
print(f"  • regularization_weight_start: [0.5, 2.0]")
print(f"  • percentile_loss_weight: [0.5, 1.0]")
print(f"  • learning_rate: COMMENTED OUT (using default)")
print()

print("🔢 Total Discrete Combinations:")
print(f"  4 × 5 × 4 × 4 × 4 × 3 × 4 = {discrete_combinations:,}")
print()
print("  With continuous parameters: INFINITE possible combinations")
print("  → Random/intelligent sampling required (not grid search)")
print()

print("=" * 70)
print("RESOURCE REQUIREMENTS")
print("=" * 70)
print()

# Time estimates
startup_time = 23  # seconds
epoch_time = 14  # seconds
avg_epochs_with_early_stopping = 50  # typical with patience=20

training_time_per_trial = startup_time + (avg_epochs_with_early_stopping * epoch_time)
training_time_minutes = training_time_per_trial / 60

print("⏱️  Time per Trial (with early stopping):")
print(f"  • Startup: {startup_time}s")
print(f"  • Average epochs: ~{avg_epochs_with_early_stopping} (early stop)")
print(f"  • Training: {avg_epochs_with_early_stopping} × {epoch_time}s = {avg_epochs_with_early_stopping * epoch_time}s")
print(f"  • TOTAL per trial: ~{training_time_per_trial}s (~{training_time_minutes:.1f} min)")
print()

# Scenarios
scenarios = [
    ("Quick test", 3, 2),
    ("Small search", 10, 2),
    ("Default search", 20, 2),
    ("Medium search", 50, 2),
    ("Large search", 100, 2),
    ("Exhaustive (1% of space)", 384, 2),  # 1% of 38,400
]

print("📋 Search Scenarios:")
print()
for name, trials, parallel in scenarios:
    sequential_batches = trials / parallel
    total_time_minutes = sequential_batches * training_time_minutes
    total_time_hours = total_time_minutes / 60
    
    print(f"{name}:")
    print(f"  • Trials: {trials}")
    print(f"  • Parallel: {parallel} (2 GPUs)")
    print(f"  • Sequential batches: {sequential_batches:.0f}")
    if total_time_hours < 1:
        print(f"  • Total time: ~{total_time_minutes:.0f} minutes")
    else:
        print(f"  • Total time: ~{total_time_hours:.1f} hours")
    
    # Coverage estimate
    coverage_pct = (trials / discrete_combinations) * 100
    print(f"  • Search space coverage: {coverage_pct:.2f}%")
    print()

print("=" * 70)
print("RECOMMENDATIONS")
print("=" * 70)
print()

print("🎯 For this massive search space (38,400 discrete combinations):")
print()
print("1. START SMALL (3-10 trials)")
print("   • Quick validation that system works")
print("   • ~30-100 minutes total")
print("   • Coverage: 0.01-0.03%")
print()

print("2. DEFAULT SEARCH (20 trials)")
print("   • Good balance of exploration vs time")
print("   • ~2 hours total")
print("   • Coverage: 0.05%")
print("   • ASHA stops bad trials early → effective coverage higher")
print()

print("3. REDUCE SEARCH SPACE (Recommended!)")
print("   • Comment out less important parameters")
print("   • Focus on high-impact parameters:")
print("     - neurons_per_layer (most impact on model capacity)")
print("     - regularization_weight_start (controls T2 constraint)")
print("     - percentile_loss_weight (mean vs worst-case tradeoff)")
print()

print("4. ITERATIVE REFINEMENT")
print("   • Round 1: Broad search, 20 trials")
print("   • Round 2: Narrow ranges around best params, 20 trials")
print("   • Round 3: Fine-tune top 3 configs, 10 trials")
print()

print("5. INTELLIGENT SAMPLING")
print("   • Ray Tune uses intelligent sampling (not random)")
print("   • ASHA stops poor performers early")
print("   • Effective coverage >> naive coverage")
print("   • 20 trials with ASHA ≈ 50-100 random trials")
print()

print("=" * 70)
print("PRACTICAL STRATEGY")
print("=" * 70)
print()

print("Recommended workflow:")
print()
print("Step 1: Quick validation (30 min)")
print("  python -m ndi_bias_correction tune --num-samples 3 --max-epochs 50")
print()
print("Step 2: Reduced search space (2 hours)")
print("  Edit tune_config.py: Keep only 3-4 most important parameters")
print("  python -m ndi_bias_correction tune --num-samples 20")
print()
print("Step 3: Refined search (2 hours)")
print("  Edit tune_config.py: Narrow ranges around best params")
print("  python -m ndi_bias_correction tune --num-samples 20")
print()
print("Step 4: Production training")
print("  python -m ndi_bias_correction train --learning-rate 0.000X ...")
print()

print("=" * 70)
