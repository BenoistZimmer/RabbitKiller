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
from ndi_bias_correction.geometrics import quaternion_average
from ndi_bias_correction.hardware_monitor import HardwareMonitor
from ndi_bias_correction.train_core import TrainingCallbacks, train_model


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
                    self.writer.add_scalar(f'Metrics/raw_p{p}', raw_p, epoch)
                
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
                    print(f"  p{p:2d}: {geo_p:.3f}mm  (raw: {raw_p:.3f}mm)  →  {improvement:+.1f}% improvement")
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
        
        if self.config.early_stopping_restore_best:
            print(f"   Restoring best model weights from epoch {best_epoch}...")
            print("   ✓ Best weights restored")
        
        print("=" * 70)
        print()
        self._stop_requested = True
    
    def on_training_end(self, model, optimizer, best_val_loss, final_epoch):
        """Save final model and print summary."""
        # Save final model (unless early stopping already restored best)
        if not (self._stop_requested and self.config.early_stopping_restore_best):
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
    dataset = NDIDataset(device=device)  # Loads to CPU
    train_dataset, val_dataset = dataset.split_train_validation(validation_split)
    
    # Move data to GPU after preprocessing
    if device == "cuda":
        train_dataset.to_device(device)
        val_dataset.to_device(device)
    
    # Determine input/output sizes
    input_size = train_dataset.inputs.shape[1]
    output_size = 7  # 3 translation + 4 quaternion
    
    print(f"📊 Dataset: {len(train_dataset)} train, {len(val_dataset)} validation")
    print(f"   Input features: {input_size}")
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
    
    # Compute average T2
    print("Computing average T2 (rigid transform: 5-spheres in size3 frame)...")
    all_t2 = torch.cat([train_dataset.t2_measured, val_dataset.t2_measured], dim=0)
    avg_t2_trans = all_t2[:, :3].mean(dim=0)
    avg_t2_quat = quaternion_average(all_t2[:, 3:7])
    
    print(f"  Average T2 translation: [{avg_t2_trans[0]:.2f}, {avg_t2_trans[1]:.2f}, {avg_t2_trans[2]:.2f}] mm")
    print(f"  Average T2 quaternion: [{avg_t2_quat[0]:.4f}, {avg_t2_quat[1]:.4f}, {avg_t2_quat[2]:.4f}, {avg_t2_quat[3]:.4f}]")
    print()
    
    # Setup loss function
    criterion = RigidTransformConsistencyLoss(
        avg_t2_trans=avg_t2_trans,
        avg_t2_quat=avg_t2_quat,
    )
    
    # Setup optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    if resuming_training and training_state["optimizer_state_dict"] is not None:
        optimizer.load_state_dict(training_state["optimizer_state_dict"])
    
    # Setup learning rate scheduler
    lr_scheduler = None
    if config.use_lr_scheduler and config.lr_scheduler_type == "plateau":
        lr_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',  # Minimize validation loss
            factor=config.lr_scheduler_factor,  # Reduce LR by this factor
            patience=config.lr_scheduler_patience,  # Wait this many epochs before reducing
            threshold=config.lr_scheduler_threshold,  # Min improvement to count as progress
            min_lr=config.lr_scheduler_min_lr,  # Don't reduce below this
            verbose=True,  # Print when LR is reduced
        )
        print(f"✓ Learning rate scheduler: ReduceLROnPlateau")
        print(f"  Initial LR: {learning_rate}")
        print(f"  Reduction factor: {config.lr_scheduler_factor}x every {config.lr_scheduler_patience} epochs without improvement")
        print(f"  Minimum LR: {config.lr_scheduler_min_lr}")
        print()
    
    # Create gradient scaler
    scaler = torch.amp.GradScaler('cuda', enabled=config.use_mixed_precision)
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=False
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
        callbacks=callbacks,
        start_epoch=start_epoch,
        max_epochs=num_epochs,
        lr_scheduler=lr_scheduler,  # Pass the LR scheduler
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
    if not (callbacks._stop_requested and config.early_stopping_restore_best):
        print(f"  - Final model: {model_name}_final.pth")
    print(f"TensorBoard logs: {log_dir}")
    print("=" * 60)


if __name__ == "__main__":
    action_train()
