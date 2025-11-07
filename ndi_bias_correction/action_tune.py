"""
Ray Tune hyperparameter optimization for NDI bias correction.

This module uses the refactored train_core module with Ray Tune callbacks
for automated hyperparameter search. Supports multi-GPU parallel trials
and ASHA early stopping.

Usage:
    python -m ndi_bias_correction.action_tune
"""

import types
import warnings
from pathlib import Path
from datetime import datetime
import torch
from torch import optim
from torch.utils.data import DataLoader

# Suppress FutureWarning from PyTorch about pynvml (it's harmless)
warnings.filterwarnings("ignore", message=".*pynvml package is deprecated.*", category=FutureWarning)

from ray import tune
from ray.tune.schedulers import ASHAScheduler

from ndi_bias_correction.config import config as base_config
from ndi_bias_correction.dataset import NDIDataset
from ndi_bias_correction.model import BiasCorrectionNetwork
from ndi_bias_correction.loss import RigidTransformConsistencyLoss
from ndi_bias_correction.geometrics import quaternion_average
from ndi_bias_correction import tune_config
from ndi_bias_correction.train_core import TrainingCallbacks, train_model


def create_trial_config(tune_params: dict) -> types.SimpleNamespace:
    """Create a trial-specific config by merging tune params with base config."""
    trial_config = types.SimpleNamespace(**vars(base_config))
    
    for key, value in tune_params.items():
        if hasattr(trial_config, key):
            setattr(trial_config, key, value)
        else:
            raise ValueError(f"Unknown config parameter: {key}")
    
    return trial_config


class RayTuneCallback(TrainingCallbacks):
    """Callback for Ray Tune metric reporting."""
    
    def __init__(self):
        self._stop_requested = False
    
    def on_epoch_end(self, epoch, train_loss, val_loss, val_metrics, reg_weight, learning_rate):
        """Report metrics to Ray Tune for ASHA scheduler."""
        # Extract key metrics
        val_loss_p95 = val_metrics.get('geo_p95', val_loss)
        val_loss_mean = val_metrics.get('geometric_loss_mean', val_loss)
        
        # Report to Ray Tune (enables ASHA early stopping)
        # Note: In newer Ray versions, tune.report() takes metrics as a dict
        tune.report({
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_loss_p95": val_loss_p95,
            "val_loss_mean": val_loss_mean,
            "regularization_weight": reg_weight,
            "learning_rate": learning_rate,
            "training_iteration": epoch,  # ASHA uses this for scheduling
        })
    
    def on_early_stop(self, epoch, best_epoch, best_val_loss):
        """Request stop when patience early stopping triggers."""
        self._stop_requested = True
    
    def should_stop_early(self) -> bool:
        """Return True if training should stop."""
        return self._stop_requested


def train_trial(tune_params: dict):
    """Training function for a single Ray Tune trial."""
    # Create trial-specific config
    trial_config = create_trial_config(tune_params)
    
    # Get device (Ray Tune auto-assigns GPU)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load dataset
    dataset = NDIDataset(device=device)  # CPU preprocessing
    train_dataset, val_dataset = dataset.split_train_validation(trial_config.validation_split)
    
    # Move to GPU
    if device == "cuda":
        train_dataset.to_device(device)
        val_dataset.to_device(device)
    
    # Create model
    # Note: BiasCorrectionNetwork reads num_layers and neurons_per_layer from
    # the config module, which was already updated by create_trial_config()
    input_size = train_dataset.inputs.shape[1]
    output_size = 7
    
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
    
    # Compute average T2
    all_t2 = torch.cat([train_dataset.t2_measured, val_dataset.t2_measured], dim=0)
    avg_t2_trans = all_t2[:, :3].mean(dim=0)
    avg_t2_quat = quaternion_average(all_t2[:, 3:7])
    
    # Setup loss and optimizer
    criterion = RigidTransformConsistencyLoss(
        avg_t2_trans=avg_t2_trans,
        avg_t2_quat=avg_t2_quat,
    )
    optimizer = optim.Adam(model.parameters(), lr=trial_config.learning_rate)
    scaler = torch.amp.GradScaler('cuda', enabled=trial_config.use_mixed_precision)
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset, batch_size=trial_config.batch_size,
        shuffle=True, num_workers=0, pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=trial_config.batch_size,
        shuffle=False, num_workers=0, pin_memory=False
    )
    
    # Get correction scale
    correction_scale = train_dataset.correction_scale.to(device)
    
    # Create Ray Tune callback
    callbacks = RayTuneCallback()
    
    # Train using core training loop
    max_epochs = tune_config.SCHEDULER_CONFIG["max_t"]
    
    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        scaler=scaler,
        correction_scale=correction_scale,
        config=trial_config,
        callbacks=callbacks,
        start_epoch=1,
        max_epochs=max_epochs,
    )


def action_tune(
    num_samples: int = None,
    max_epochs: int = None,
    grace_period: int = None,
):
    """Run hyperparameter optimization with Ray Tune.
    
    Args:
        num_samples: Number of trials to run (default: from tune_config)
        max_epochs: Maximum epochs per trial (default: from tune_config)
        grace_period: Grace period before ASHA stops trials (default: from tune_config)
    """
    print("\n" + "=" * 70)
    print("🔍 NDI Bias Correction - Hyperparameter Optimization (Ray Tune)")
    print("=" * 70)
    
    # Get search space and configuration
    search_space = tune_config.get_search_space()
    
    print(f"\n📋 Hyperparameter search space:")
    for param_name, search_spec in search_space.items():
        print(f"  • {param_name}: {search_spec}")
    
    resources = tune_config.get_resources_per_trial()
    print(f"\n🖥️  Resources per trial:")
    print(f"  • CPU cores: {resources['cpu']}")
    print(f"  • GPUs: {resources['gpu']}")
    
    num_gpus = torch.cuda.device_count()
    parallel_trials = int(num_gpus / resources['gpu']) if resources['gpu'] > 0 else 4
    print(f"\n🚀 Parallelism:")
    print(f"  • Available GPUs: {num_gpus}")
    print(f"  • Parallel trials: ~{parallel_trials}")
    
    # Get config with optional overrides
    scheduler_cfg = tune_config.get_scheduler_config()
    search_cfg = tune_config.get_search_config()
    
    # Override with command-line arguments if provided
    if max_epochs is not None:
        scheduler_cfg['max_t'] = max_epochs
    if grace_period is not None:
        scheduler_cfg['grace_period'] = grace_period
    if num_samples is not None:
        search_cfg['num_samples'] = num_samples
    print(f"\n⏱️  Scheduler: {scheduler_cfg['scheduler'].upper()}")
    print(f"  • Max epochs per trial: {scheduler_cfg['max_t']}")
    print(f"  • Grace period: {scheduler_cfg['grace_period']} epochs")
    print(f"  • Total trials: {search_cfg['num_samples']}")
    print(f"  • Metric: {scheduler_cfg['metric']} ({scheduler_cfg['mode']}imize)")
    
    # Create output directory
    tune_dir = Path(base_config.model_save_path).parent / "ray_tune"
    tune_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = f"ndi_tune_{timestamp}"
    
    print(f"\n💾 Results directory: {tune_dir / experiment_name}")
    print("\n" + "=" * 70)
    print("Starting hyperparameter search...")
    print("=" * 70 + "\n")
    
    # Setup ASHA scheduler
    scheduler = ASHAScheduler(
        time_attr='epoch',
        metric=scheduler_cfg['metric'],
        mode=scheduler_cfg['mode'],
        max_t=scheduler_cfg['max_t'],
        grace_period=scheduler_cfg['grace_period'],
        reduction_factor=scheduler_cfg['reduction_factor'],
    )
    
    # Setup search algorithm (optional Bayesian optimization)
    search_alg = None
    if search_cfg.get('search_alg') == 'optuna':
        try:
            from ray.tune.search.optuna import OptunaSearch
            search_alg = OptunaSearch(metric=scheduler_cfg['metric'], mode=scheduler_cfg['mode'])
            print("✓ Using Optuna (Bayesian optimization)")
        except ImportError:
            print("⚠️  Optuna not available, falling back to random search")
            print("   Install: pip install optuna")
    elif search_cfg.get('search_alg') == 'hyperopt':
        try:
            from ray.tune.search.hyperopt import HyperOptSearch
            search_alg = HyperOptSearch(metric=scheduler_cfg['metric'], mode=scheduler_cfg['mode'])
            print("✓ Using HyperOpt (Tree-structured Parzen Estimator)")
        except ImportError:
            print("⚠️  HyperOpt not available, falling back to random search")
            print("   Install: pip install hyperopt")
    else:
        print("✓ Using random search (no search algorithm)")
    
    print()
    
    # Run hyperparameter search
    analysis = tune.run(
        train_trial,
        name=experiment_name,
        config=search_space,
        resources_per_trial=resources,
        search_alg=search_alg,
        num_samples=search_cfg['num_samples'],
        scheduler=scheduler,
        storage_path=str(tune_dir),  # Updated from deprecated local_dir
        verbose=1,
        checkpoint_freq=0,  # No checkpoints (saves space)
        keep_checkpoints_num=1,
        checkpoint_score_attr=f'min-{scheduler_cfg["metric"]}',
    )
    
    print("\n" + "=" * 70)
    print("✅ Hyperparameter search completed!")
    print("=" * 70)
    
    # Display best result
    best_trial = analysis.get_best_trial(
        metric=scheduler_cfg['metric'],
        mode=scheduler_cfg['mode'],
        scope='all',
    )
    
    print(f"\n🏆 Best trial: {best_trial.trial_id}")
    print(f"\n📊 Best hyperparameters:")
    for param_name, param_value in best_trial.config.items():
        print(f"  • {param_name}: {param_value}")
    
    print(f"\n📈 Best metrics:")
    best_result = best_trial.last_result
    print(f"  • {scheduler_cfg['metric']}: {best_result.get(scheduler_cfg['metric'], 'N/A'):.3f}mm")
    print(f"  • val_loss_mean: {best_result.get('val_loss_mean', 'N/A'):.3f}mm")
    print(f"  • Epochs trained: {best_result.get('epoch', 'N/A')}")
    
    print(f"\n💾 Full results saved to: {tune_dir / experiment_name}")
    print("\n" + "=" * 70)
    
    # Print summary table
    print("\n📋 Top 5 trials:")
    df = analysis.dataframe()
    df_sorted = df.sort_values(by=scheduler_cfg['metric'], ascending=(scheduler_cfg['mode'] == 'min'))
    
    print(f"\n{'Trial ID':<12} {scheduler_cfg['metric']:<12} {'val_loss_mean':<15} {'learning_rate':<15} {'batch_size':<12}")
    print("-" * 70)
    for idx, row in df_sorted.head(5).iterrows():
        trial_id = row.get('trial_id', 'N/A')[-8:]
        metric_val = row.get(scheduler_cfg['metric'], float('nan'))
        mean_val = row.get('val_loss_mean', float('nan'))
        lr = row.get('config/learning_rate', float('nan'))
        bs = row.get('config/batch_size', float('nan'))
        print(f"{trial_id:<12} {metric_val:<12.3f} {mean_val:<15.3f} {lr:<15.6f} {bs:<12.0f}")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    action_tune()
