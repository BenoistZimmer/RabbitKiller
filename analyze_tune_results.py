#!/usr/bin/env python3
"""
Quick analysis of Ray Tune results after weekend hyperparameter search.

Usage:
    python analyze_tune_results.py <experiment_dir>
    
Example:
    python analyze_tune_results.py ~/benoist_rabbit_killer/ray_tune/ndi_tune_20251109_180000

Outputs:
    1. Summary statistics (total trials, total time, etc.)
    2. Top 5 trials by final quality
    3. Top 5 fastest converging trials
    4. Top 5 best quality/speed tradeoff
    5. Stopping reason analysis (ASHA vs patience vs max_epochs)
    6. Parameter impact on quality and convergence speed
    7. Best hyperparameters saved to best_params.json
"""

import pandas as pd
import json
import sys
from pathlib import Path
from typing import Dict, Any


def classify_stopping_reason(row: pd.Series) -> str:
    """Classify why a trial stopped based on its final epoch count."""
    epoch = row['epoch']
    if epoch < 100:
        return "ASHA_early"  # Shouldn't happen with grace_period=100
    elif 100 <= epoch < 120:
        return "ASHA_100"  # Pruned at first ASHA rung
    elif 200 <= epoch < 220:
        return "ASHA_200"  # Pruned at second ASHA rung
    elif 400 <= epoch < 420:
        return "ASHA_400"  # Pruned at third ASHA rung
    elif 800 <= epoch < 820:
        return "ASHA_800"  # Pruned at fourth ASHA rung
    elif epoch >= 950:
        return "max_epochs"  # Hit max_t limit (1000)
    else:
        return "patience"  # Stopped by patience early stopping


def analyze_parameter_impact(final_results: pd.DataFrame, param_cols: list) -> None:
    """Analyze impact of each hyperparameter on quality and convergence speed."""
    print("\n" + "=" * 80)
    print("PARAMETER IMPACT ANALYSIS")
    print("=" * 80)
    
    for param in param_cols:
        param_name = param.replace('config/', '')
        unique_values = final_results[param].unique()
        
        if len(unique_values) <= 1:
            continue  # Skip parameters with only one value
        
        print(f"\n{param_name}:")
        print("-" * 80)
        
        # Impact on quality (val_loss_p95)
        quality_impact = final_results.groupby(param)['val_loss_p95'].agg(['mean', 'std', 'min', 'count'])
        quality_impact = quality_impact.sort_values('mean')
        quality_range = quality_impact['mean'].max() - quality_impact['mean'].min()
        
        print(f"  Impact on QUALITY (val_loss_p95):")
        print(f"    Range: {quality_range:.4f} mm")
        for idx, row in quality_impact.iterrows():
            print(f"    {idx:>20}: {row['mean']:.4f} ± {row['std']:.4f} mm  "
                  f"(best: {row['min']:.4f}, n={row['count']:.0f})")
        
        # Impact on convergence speed (epochs)
        speed_impact = final_results.groupby(param)['epoch'].agg(['mean', 'std', 'min', 'count'])
        speed_impact = speed_impact.sort_values('mean')
        speed_range = speed_impact['mean'].max() - speed_impact['mean'].min()
        
        print(f"  Impact on CONVERGENCE SPEED (epochs):")
        print(f"    Range: {speed_range:.0f} epochs")
        for idx, row in speed_impact.iterrows():
            print(f"    {idx:>20}: {row['mean']:.0f} ± {row['std']:.0f} epochs  "
                  f"(fastest: {row['min']:.0f}, n={row['count']:.0f})")
        
        # Recommendation
        best_quality_value = quality_impact.index[0]
        best_speed_value = speed_impact.index[0]
        
        if quality_range < 0.01:  # Less than 0.01mm difference
            print(f"  → MINIMAL IMPACT on quality (~{quality_range*1000:.1f}µm) - "
                  f"CHOOSE FOR SPEED: {best_speed_value}")
        elif best_quality_value == best_speed_value:
            print(f"  → CLEAR WINNER (both quality and speed): {best_quality_value}")
        else:
            print(f"  → TRADEOFF: {best_quality_value} (best quality) vs "
                  f"{best_speed_value} (fastest convergence)")


def main():
    if len(sys.argv) < 2:
        print("Usage: python analyze_tune_results.py <experiment_dir>")
        print("\nExample:")
        print("  python analyze_tune_results.py ~/benoist_rabbit_killer/ray_tune/ndi_tune_20251109_180000")
        sys.exit(1)
    
    experiment_dir = Path(sys.argv[1]).expanduser().resolve()
    progress_csv = experiment_dir / "progress.csv"
    
    if not progress_csv.exists():
        print(f"Error: {progress_csv} not found")
        print(f"Directory: {experiment_dir}")
        sys.exit(1)
    
    # Load data
    print(f"Loading results from: {experiment_dir.name}")
    df = pd.read_csv(progress_csv)
    final_results = df.groupby('trial_id').last().reset_index()
    
    # Summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    print(f"Total trials: {len(final_results)}")
    print(f"Total epochs trained: {final_results['epoch'].sum():.0f}")
    print(f"Average epochs per trial: {final_results['epoch'].mean():.1f} (±{final_results['epoch'].std():.1f})")
    print(f"Median epochs per trial: {final_results['epoch'].median():.0f}")
    print(f"Total training time: {final_results['time_total_s'].sum() / 3600:.1f} hours")
    print(f"Average time per trial: {final_results['time_total_s'].mean() / 60:.1f} minutes")
    
    # Quality statistics
    print(f"\nQuality (val_loss_p95):")
    print(f"  Best: {final_results['val_loss_p95'].min():.4f} mm")
    print(f"  Worst: {final_results['val_loss_p95'].max():.4f} mm")
    print(f"  Mean: {final_results['val_loss_p95'].mean():.4f} mm (±{final_results['val_loss_p95'].std():.4f})")
    print(f"  Median: {final_results['val_loss_p95'].median():.4f} mm")
    
    # Top 5 by quality
    print("\n" + "=" * 80)
    print("TOP 5 TRIALS BY QUALITY (val_loss_p95)")
    print("=" * 80)
    top5_quality = final_results.sort_values('val_loss_p95').head(5)
    print(f"{'Trial ID':<15} {'val_p95 (mm)':<15} {'val_mean (mm)':<15} {'Epochs':<10}")
    print("-" * 80)
    for _, row in top5_quality.iterrows():
        trial_id = row['trial_id'][-12:]
        print(f"{trial_id:<15} {row['val_loss_p95']:<15.4f} {row['val_loss_mean']:<15.4f} {row['epoch']:<10.0f}")
    
    # Top 5 fastest
    print("\n" + "=" * 80)
    print("TOP 5 FASTEST CONVERGING TRIALS")
    print("=" * 80)
    top5_fast = final_results.sort_values('epoch').head(5)
    print(f"{'Trial ID':<15} {'Epochs':<10} {'val_p95 (mm)':<15} {'val_mean (mm)':<15}")
    print("-" * 80)
    for _, row in top5_fast.iterrows():
        trial_id = row['trial_id'][-12:]
        print(f"{trial_id:<15} {row['epoch']:<10.0f} {row['val_loss_p95']:<15.4f} {row['val_loss_mean']:<15.4f}")
    
    # Top 5 efficiency (quality per epoch)
    print("\n" + "=" * 80)
    print("TOP 5 BEST QUALITY/SPEED TRADEOFF")
    print("=" * 80)
    final_results['efficiency'] = final_results['val_loss_p95'] / final_results['epoch']
    top5_efficient = final_results.sort_values('efficiency').head(5)
    print(f"{'Trial ID':<15} {'Efficiency':<15} {'val_p95 (mm)':<15} {'Epochs':<10}")
    print("-" * 80)
    for _, row in top5_efficient.iterrows():
        trial_id = row['trial_id'][-12:]
        print(f"{trial_id:<15} {row['efficiency']:<15.6f} {row['val_loss_p95']:<15.4f} {row['epoch']:<10.0f}")
    
    # Stopping reason analysis
    print("\n" + "=" * 80)
    print("STOPPING REASON ANALYSIS")
    print("=" * 80)
    final_results['stopping_reason'] = final_results.apply(classify_stopping_reason, axis=1)
    reason_counts = final_results['stopping_reason'].value_counts()
    
    print(f"{'Stopping Reason':<20} {'Count':<10} {'Avg Quality (mm)':<20}")
    print("-" * 80)
    for reason in ['patience', 'ASHA_100', 'ASHA_200', 'ASHA_400', 'ASHA_800', 'max_epochs', 'ASHA_early']:
        if reason in reason_counts.index:
            count = reason_counts[reason]
            avg_quality = final_results[final_results['stopping_reason'] == reason]['val_loss_p95'].mean()
            print(f"{reason:<20} {count:<10} {avg_quality:<20.4f}")
    
    print("\nInterpretation:")
    if 'patience' in reason_counts.index and reason_counts['patience'] > len(final_results) * 0.5:
        print("  ✓ Most trials stopped via patience early stopping (convergence detected)")
    if 'ASHA_100' in reason_counts.index and reason_counts['ASHA_100'] > len(final_results) * 0.3:
        print("  ⚠ Many trials pruned at 100 epochs - ASHA may be too aggressive")
    if 'max_epochs' in reason_counts.index and reason_counts['max_epochs'] > 0:
        print("  ⚠ Some trials hit max_epochs (1000) - may need longer training")
    
    # Parameter impact analysis
    param_cols = [c for c in final_results.columns if c.startswith('config/')]
    if param_cols:
        analyze_parameter_impact(final_results, param_cols)
    
    # Extract and save best hyperparameters
    print("\n" + "=" * 80)
    print("BEST HYPERPARAMETERS FOR PRODUCTION")
    print("=" * 80)
    
    best_trial_id = final_results.sort_values('val_loss_p95').iloc[0]['trial_id']
    trial_dirs = list(experiment_dir.glob(f"trial_*{best_trial_id[-8:]}*"))
    
    if trial_dirs:
        trial_dir = trial_dirs[0]
        params_file = trial_dir / "params.json"
        
        if params_file.exists():
            with open(params_file) as f:
                best_params = json.load(f)
            
            print("\nBest trial hyperparameters:")
            for key, value in sorted(best_params.items()):
                print(f"  {key}: {value}")
            
            # Save to output file
            output_file = Path("best_params.json")
            with open(output_file, "w") as f:
                json.dump(best_params, f, indent=2)
            
            print(f"\n✓ Best hyperparameters saved to: {output_file.absolute()}")
            print("\nTo use in production training:")
            print("  1. Review best_params.json")
            print("  2. Update config.py with these values")
            print("  3. Run: python -m ndi_bias_correction train --epochs 1000")
        else:
            print(f"\nWarning: params.json not found in {trial_dir}")
    else:
        print(f"\nWarning: Trial directory not found for {best_trial_id}")
    
    print("\n" + "=" * 80)
    print("NEXT STEPS")
    print("=" * 80)
    print("1. Review parameter impact analysis above")
    print("2. Launch TensorBoard to visualize training curves:")
    print(f"     tensorboard --logdir {experiment_dir}")
    print("3. Check hardware metrics in TensorBoard (hardware/gpu*_temperature_C)")
    print("4. Update config.py with best hyperparameters from best_params.json")
    print("5. Run production training: python -m ndi_bias_correction train --epochs 1000")
    print("\nFor detailed analysis workflows, see: RAY_TUNE_ANALYSIS.md")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
