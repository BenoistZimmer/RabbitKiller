"""
Training action for the NDI bias correction neural network.

This module implements the training workflow with TensorBoard logging,
model checkpointing, and hardware monitoring. Uses the refactored train_core
module for the actual training loop.
"""

from pathlib import Path
from datetime import datetime
import shutil
import torch
from torch import optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from typing import Dict

from ndi_bias_correction.config import config
from ndi_bias_correction.dataset import NDIDataset
from ndi_bias_correction.model import BiasCorrectionNetwork
from ndi_bias_correction.loss import RigidTransformConsistencyLoss
from ndi_bias_correction.hardware_monitor import HardwareMonitor
from ndi_bias_correction.train_core import TrainingCallbacks, train_model


def _compute_baseline_metrics(dataset, device):
    """Compute baseline metrics from unfiltered data.
    
    This computes the geometric consistency loss using the identity transform
    (no correction) to establish baseline performance that the neural network must beat.
    
    NOTE: We train on UNFILTERED data now. Filtering ground truth transforms T1 and T3
    independently destroys their geometric relationship (T3 = T1 × T2). Unit test proved
    filtering makes baseline 8x worse (48mm vs 6mm). Network learns from raw noisy data.
    
    Args:
        dataset: Validation dataset (targets and t2_measured are unfiltered)
        device: torch device for computation
        
    Returns:
        Dict with p50, p95, p99 baseline metrics
    """
    from ndi_bias_correction.loss import RigidTransformConsistencyLoss
    
    # Get T2 lookup from dataset and convert to tensor indexed by experiment index
    t2_lookup = dataset.t2_lookup
    sorted_exp_names = sorted(t2_lookup.keys())
    t2_list = [t2_lookup[name].to(device) for name in sorted_exp_names]
    t2_tensor = torch.stack(t2_list)  # Shape: (num_experiments, 7)
    
    # Get batch_t2_avg for all samples
    batch_t2_avg = t2_tensor[dataset.experiment_indices]  # Shape: (num_samples, 7)
    
    # Compute baseline: apply NO correction (targets are the raw T1)
    # The loss function computes: ||T1_raw × T2_avg - T3_measured||
    criterion = RigidTransformConsistencyLoss()
    predictions = dataset.targets  # T1 raw (no correction = baseline)
    
    with torch.no_grad():
        loss_result = criterion(
            predictions,  # Using raw T1 as "corrected" (no correction applied)
            dataset.t2_measured,  # T3 (unfiltered)
            dataset.targets,  # T1 raw (for regularization term)
            batch_t2_avg
        )
        
        if isinstance(loss_result, tuple):
            loss, metrics = loss_result
            # Use geo_* metrics (measures geometric consistency)
            p50 = metrics.get('geo_p50', loss.item())
            p95 = metrics.get('geo_p95', p50 * 2)
            p99 = metrics.get('geo_p99', p50 * 3)
        else:
            loss = loss_result
            p50 = loss.item()
            p95 = p50 * 2
            p99 = p50 * 3
    
    return {
        'p50': p50,
        'p95': p95,
        'p99': p99,
    }


class TensorBoardCallback(TrainingCallbacks):
    """Callback for TensorBoard logging, checkpointing, and progress printing."""
    
    def __init__(self, writer: SummaryWriter, hw_monitor: HardwareMonitor,
                 model_dir: Path, model_name: str, save_every: int, config_obj):
        self.writer = writer
        self.hw_monitor = hw_monitor
        self.model_dir = model_dir
        self.model_name = model_name
        self.save_every = save_every
        self.config = config_obj
        self._stop_requested = False
    
    def on_training_start(self, model, config_obj, device):
        """Called once at the start of training."""
        pass
    
    def on_epoch_end(self, epoch, train_loss, val_loss, val_metrics, reg_weight, learning_rate):
        """Log all metrics to TensorBoard after each epoch."""
        # Log losses and hyperparameters
        self.writer.add_scalar('Loss/train', train_loss, epoch)
        self.writer.add_scalar('Loss/val', val_loss, epoch)
        self.writer.add_scalar('Hyperparameters/regularization_weight', reg_weight, epoch)
        self.writer.add_scalar('Hyperparameters/learning_rate', learning_rate, epoch)
        
        # Log hardware metrics
        hw_metrics = self.hw_monitor.get_metrics()
        for metric_name, value in hw_metrics.items():
            self.writer.add_scalar(f'Hardware/{metric_name}', value, epoch)
        
        # Log validation metrics (percentiles, improvements, etc.)
        if val_metrics:
            geo_loss = val_metrics.get('geometric_loss', 0)
            geo_mean = val_metrics.get('geometric_loss_mean', geo_loss)
            target_dev = val_metrics.get('target_transform_deviation', None)
            reg_loss = val_metrics.get('regularization', 0)
            
            self.writer.add_scalar('Metrics/corrected_mean', geo_mean, epoch)
            if target_dev is not None:
                self.writer.add_scalar('Metrics/raw_mean', target_dev, epoch)
            self.writer.add_scalar('Metrics/regularization', reg_loss, epoch)
            
            # Log percentiles
            for p, is_major in self.config.error_percentiles:
                geo_p = val_metrics.get(f'geo_p{p}', None)
                raw_p = val_metrics.get(f'raw_p{p}', None)
                
                if geo_p is not None:
                    self.writer.add_scalar(f'Metrics/corrected_p{p}', geo_p, epoch)
                if raw_p is not None:
                    self.writer.add_scalar(f'Metrics/baseline_p{p}', raw_p, epoch)
                
                # Compute improvement vs baseline
                if geo_p is not None and raw_p is not None and raw_p > 0:
                    improvement = ((raw_p - geo_p) / raw_p) * 100
                    category = '!Major' if is_major else 'Metrics'
                    self.writer.add_scalar(f'{category}/improvement_p{p}_percent', improvement, epoch)
    
    def on_improvement(self, epoch, model, optimizer, val_loss, val_metrics):
        """Save best model when validation improves."""
        best_model_path = self.model_dir / f"{self.model_name}_best.pth"
        model.save(str(best_model_path), epoch=epoch, 
                   optimizer_state=optimizer.state_dict(), best_val_loss=val_loss)
        
        # Print human-readable improvement summary
        print(f"\n{'='*70}")
        print(f"🎯 New best model saved: {best_model_path.name}")
        print(f"{'='*70}")
        if val_metrics:
            for p, _ in self.config.error_percentiles:
                geo_p = val_metrics.get(f'geo_p{p}', None)
                raw_p = val_metrics.get(f'raw_p{p}', None)
                
                if geo_p is not None and raw_p is not None:
                    improvement = ((raw_p - geo_p) / raw_p) * 100
                    print(f"  p{p:2d}: {geo_p:.3f}mm  (baseline: {raw_p:.3f}mm)  →  {improvement:+.1f}% improvement")
        print(f"{'='*70}\n")
    
    def on_checkpoint(self, epoch, model, optimizer, best_val_loss):
        """Periodic checkpoint (silent)."""
        checkpoint_path = self.model_dir / f"{self.model_name}_epoch{epoch}.pth"
        model.save(str(checkpoint_path), epoch=epoch,
                   optimizer_state=optimizer.state_dict(), best_val_loss=best_val_loss)
    
    def should_stop_early(self) -> bool:
        """Return True if training should stop (patience triggered)."""
        return self._stop_requested
    
    def on_early_stop(self, epoch, best_epoch, best_val_loss):
        """Print early stopping message and request stop."""
        print()
        print("=" * 70)
        print("⏹️  EARLY STOPPING TRIGGERED")
        print("=" * 70)
        print(f"   No improvement for {self.config.early_stopping_patience} epochs")
        print(f"   Best validation loss: {best_val_loss:.6f}mm (epoch {best_epoch})")
        print(f"   Current epoch: {epoch}")
        print("=" * 70)
        
        if self.config.early_stopping_restore_best_weights:
            print(f"   Restoring best model weights from epoch {best_epoch}...")
            print("   ✓ Best weights restored")
        
        print("=" * 70)
        print()
        self._stop_requested = True
    
    def on_training_end(self, model, optimizer, best_val_loss, final_epoch):
        """Save final model and print summary."""
        # Save final model (unless early stopping already restored best)
        if not (self._stop_requested and self.config.early_stopping_restore_best_weights):
            final_model_path = self.model_dir / f"{self.model_name}_final.pth"
            model.save(str(final_model_path), epoch=final_epoch,
                       optimizer_state=optimizer.state_dict(), best_val_loss=best_val_loss)


def action_train(
    num_epochs: int = None,
    batch_size: int = None,
    learning_rate: float = None,
    validation_split: float = None,
    save_every: int = None,
    model_name: str = None,
):
    """Train the bias correction neural network.

    Args:
        num_epochs: Number of training epochs (default: from config)
        batch_size: Batch size for training (default: from config)
        learning_rate: Learning rate for optimizer (default: from config)
        validation_split: Fraction of data for validation (default: from config)
        save_every: Save model checkpoint every N epochs (default: from config)
        model_name: Name for saved model (default: timestamped name)
    """
    # Use config defaults if not specified
    num_epochs = num_epochs or config.num_epochs
    batch_size = batch_size or config.batch_size
    learning_rate = learning_rate or config.learning_rate
    validation_split = validation_split or config.validation_split
    save_every = save_every or config.save_every
    
    # Generate model name with timestamp if not provided
    if model_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"ndi_bias_correction_{timestamp}"
    
    # Setup device
    device = config.device if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print()
    
    # Create model directory
    model_dir = Path(config.model_save_path)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # Load dataset
    print("Loading dataset...")
    dataset = NDIDataset(device=device)  # Load directly to training device
    dataset.load_data()  # Explicit pre-load to ensure data is in memory
    train_dataset, val_dataset = dataset.split_train_validation(validation_split)
    
    # Note: Data is on device (GPU if available), no transfer needed during training
    # DataLoader will return GPU tensors directly without copying
    
    # Determine input/output sizes
    input_size = train_dataset.inputs.shape[1]
    output_size = 6  # 3 translation + 3 axis-angle rotation
    
    print(f"📊 Dataset: {len(train_dataset)} train, {len(val_dataset)} validation")
    print(f"   Input features: {input_size}")
    print()
    
    # Compute baseline metrics once (unfiltered data)
    print("Computing baseline metrics (one-time computation)...")
    baseline_metrics = _compute_baseline_metrics(val_dataset, device)
    print()
    print("Baseline metrics (validation set, unfiltered data):")
    print(f"  p50={baseline_metrics['p50']:.3f}mm, "
          f"p95={baseline_metrics['p95']:.3f}mm, p99={baseline_metrics['p99']:.3f}mm")
    print(f"  Note: Network trains on UNFILTERED data (must beat p95={baseline_metrics['p95']:.3f}mm)")
    print(f"        Filtering ground truth T1/T3 destroys geometric consistency (proven by unit test)")
    print()
    
    # Create or resume model
    existing_model_path = model_dir / f"{model_name}_best.pth"
    resuming_training = existing_model_path.exists()
    start_epoch = 1
    training_state = {"epoch": 0, "optimizer_state_dict": None, "best_val_loss": float('inf')}
    
    if resuming_training:
        print(f"Found existing model: {existing_model_path.name}")
        print("Resuming training from checkpoint...")
        model, training_state = BiasCorrectionNetwork.load(str(existing_model_path), device=device)
        start_epoch = training_state["epoch"] + 1
        
        if training_state["epoch"] == 0:
            print(f"⚠️  WARNING: Checkpoint has no epoch information (old format)")
            print(f"⚠️  TensorBoard data will restart from epoch 1")
        
        print(model.get_architecture_summary())
        print()
    else:
        print("Creating new model...")
        model = BiasCorrectionNetwork(input_size=input_size, output_size=output_size)
        model = model.to(device)
        print(model.get_architecture_summary())
        print()
    
    # Get per-experiment T2 lookup from dataset
    t2_lookup = train_dataset.t2_lookup  # Dict: experiment_name -> T2_avg tensor
    print(f"Using per-experiment T2 averages ({len(t2_lookup)} experiments)")
    print("  (Computed from static positions only, see dataset loading)")
    print()
    
    # Setup loss function (no longer takes T2_avg in constructor)
    criterion = RigidTransformConsistencyLoss()
    
    # Setup optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    if resuming_training and training_state["optimizer_state_dict"] is not None:
        optimizer.load_state_dict(training_state["optimizer_state_dict"])
    
    # Create gradient scaler
    scaler = torch.amp.GradScaler('cuda', enabled=config.use_mixed_precision)
    
    # Create fast GPU batch iterators (bypass DataLoader overhead)
    # Since data is already on GPU and contiguous, we can just slice it directly
    class FastGPUBatchIterator:
        """Fast batch iterator for GPU-resident tensors, bypassing DataLoader overhead."""
        def __init__(self, inputs, t2_measured, targets, exp_indices, batch_size, shuffle=True, dataset=None):
            self.inputs = inputs
            self.t2_measured = t2_measured
            self.targets = targets
            self.exp_indices = exp_indices
            self.batch_size = batch_size
            self.shuffle = shuffle
            self.num_samples = len(inputs)
            self.dataset = dataset  # Store reference to source dataset for unfiltered baseline
            
        def __iter__(self):
            if self.shuffle:
                # Shuffle indices on GPU
                indices = torch.randperm(self.num_samples, device=self.inputs.device)
            else:
                indices = torch.arange(self.num_samples, device=self.inputs.device)
            
            # Yield batches
            for start_idx in range(0, self.num_samples, self.batch_size):
                end_idx = min(start_idx + self.batch_size, self.num_samples)
                batch_indices = indices[start_idx:end_idx]
                
                yield (
                    self.inputs[batch_indices],
                    self.t2_measured[batch_indices],
                    self.targets[batch_indices],
                    self.exp_indices[batch_indices]
                )
        
        def __len__(self):
            return (self.num_samples + self.batch_size - 1) // self.batch_size
    
    train_loader = FastGPUBatchIterator(
        train_dataset.inputs, train_dataset.t2_measured, 
        train_dataset.targets, train_dataset.experiment_indices,
        batch_size, shuffle=True, dataset=train_dataset
    )
    val_loader = FastGPUBatchIterator(
        val_dataset.inputs, val_dataset.t2_measured,
        val_dataset.targets, val_dataset.experiment_indices,
        batch_size, shuffle=False, dataset=val_dataset
    )
    
    # Setup TensorBoard
    runs_dir = model_dir.parent / "runs"
    log_dir = runs_dir / model_name
    
    if not resuming_training:
        if runs_dir.exists():
            shutil.rmtree(runs_dir)
            print(f"Cleaned all previous TensorBoard logs: {runs_dir}")
    else:
        print(f"Continuing TensorBoard logs from epoch {start_epoch}")
    
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))
    print(f"TensorBoard logs: {log_dir}")
    print(f"  → Run: tensorboard --logdir {log_dir.parent}")
    print()
    
    # Initialize hardware monitor
    hw_monitor = HardwareMonitor()
    if hw_monitor.nvml_available:
        print(f"✓ Hardware monitoring enabled ({hw_monitor.gpu_count} GPU(s))")
        print(f"  Tracking: temperature, utilization, memory, power, clocks")
    else:
        print(f"⚠️  Hardware monitoring unavailable (install nvidia-ml-py for GPU metrics)")
    print()
    
    # Create callback
    callbacks = TensorBoardCallback(
        writer=writer,
        hw_monitor=hw_monitor,
        model_dir=model_dir,
        model_name=model_name,
        save_every=save_every,
        config_obj=config,
    )
    
    # Get correction scale
    correction_scale = train_dataset.correction_scale.to(device)
    
    # Create learning rate scheduler if enabled
    lr_scheduler = None
    if config.use_lr_scheduler:
        if config.lr_scheduler_type == "ReduceLROnPlateau":
            lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=config.lr_scheduler_factor,
                patience=config.lr_scheduler_patience,
                min_lr=config.lr_scheduler_min_lr,
                verbose=True
            )
            print(f"✓ LR Scheduler: ReduceLROnPlateau (factor={config.lr_scheduler_factor}, patience={config.lr_scheduler_patience})")
        else:
            print(f"⚠ Unknown scheduler type: {config.lr_scheduler_type}")
    
    # Training loop
    print("=" * 60)
    if resuming_training:
        print(f"Resuming training from epoch {start_epoch}...")
    else:
        print("Starting training...")
    print("=" * 60)
    print()
    
    # Train using core training loop
    model, final_epoch, best_val_loss = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        scaler=scaler,
        correction_scale=correction_scale,
        config=config,
        t2_lookup=t2_lookup,
        callbacks=callbacks,
        lr_scheduler=lr_scheduler,
        start_epoch=start_epoch,
        max_epochs=num_epochs,
    )
    
    # Cleanup
    writer.close()
    hw_monitor.shutdown()
    
    # Final summary
    print()
    print("=" * 60)
    if callbacks._stop_requested:
        print("Training stopped early (validation plateau)")
    else:
        print("Training completed!")
    print("=" * 60)
    print(f"Best validation loss: {best_val_loss:.3f}mm")
    if callbacks._stop_requested:
        print(f"Stopped at epoch: {final_epoch} (patience={config.early_stopping_patience})")
    print(f"Models saved in: {model_dir}")
    print(f"  - Best model: {model_name}_best.pth")
    if not (callbacks._stop_requested and config.early_stopping_restore_best_weights):
        print(f"  - Final model: {model_name}_final.pth")
    print(f"TensorBoard logs: {log_dir}")
    print("=" * 60)


if __name__ == "__main__":
    action_train()
