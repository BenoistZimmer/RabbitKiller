"""
Profile only the training loop, skipping data loading overhead.

This script loads data first, then runs training in a way that
py-spy can attach to just the training portion.
"""

import sys
import torch
from pathlib import Path
from datetime import datetime
from torch import optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from ndi_bias_correction.config import config
from ndi_bias_correction.dataset import NDIDataset
from ndi_bias_correction.model import BiasCorrectionNetwork
from ndi_bias_correction.loss import RigidTransformConsistencyLoss
from ndi_bias_correction.train_core import train_model, TrainingCallbacks

# Dummy callback for profiling
class DummyCallback(TrainingCallbacks):
    def on_training_start(self, model, config_obj, device):
        pass
    
    def on_epoch_end(self, epoch, train_loss, val_loss, val_metrics, reg_weight, learning_rate):
        print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")
    
    def should_save_checkpoint(self, epoch):
        return False
    
    def should_stop_early(self, val_loss=None):
        return False

def main():
    print("=" * 60)
    print("PROFILING MODE: Training loop only (data loading excluded)")
    print("=" * 60)
    
    # Setup
    device = config.device if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device}")
    
    # Load dataset (NOT profiled)
    print("\nLoading dataset (not profiled)...")
    dataset = NDIDataset(device=device)
    dataset.load_data()
    train_dataset, val_dataset = dataset.split_train_validation(0.2)
    
    print(f"Dataset loaded: {len(train_dataset)} train, {len(val_dataset)} validation")
    
    # Create model
    input_size = train_dataset.inputs.shape[1]
    output_size = 6
    model = BiasCorrectionNetwork(input_size=input_size, output_size=output_size)
    model = model.to(device)
    
    # Setup training components
    criterion = RigidTransformConsistencyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    scaler = torch.amp.GradScaler('cuda', enabled=config.use_mixed_precision)
    
    # Create fast GPU batch iterators (bypass DataLoader overhead)
    class FastGPUBatchIterator:
        """Fast batch iterator for GPU-resident tensors."""
        def __init__(self, inputs, t2_measured, targets, exp_indices, batch_size, shuffle=True):
            self.inputs = inputs
            self.t2_measured = t2_measured
            self.targets = targets
            self.exp_indices = exp_indices
            self.batch_size = batch_size
            self.shuffle = shuffle
            self.num_samples = len(inputs)
            
        def __iter__(self):
            if self.shuffle:
                indices = torch.randperm(self.num_samples, device=self.inputs.device)
            else:
                indices = torch.arange(self.num_samples, device=self.inputs.device)
            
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
        config.batch_size, shuffle=True
    )
    val_loader = FastGPUBatchIterator(
        val_dataset.inputs, val_dataset.t2_measured,
        val_dataset.targets, val_dataset.experiment_indices,
        config.batch_size, shuffle=False
    )
    
    # Get t2_lookup and correction_scale
    t2_lookup = train_dataset.t2_lookup
    correction_scale = train_dataset.correction_scale.to(device)  # Move to device!
    
    print("\n" + "=" * 60)
    print("DATA LOADING COMPLETE - STARTING PROFILED TRAINING")
    print("=" * 60)
    
    # Get py-spy path
    import subprocess
    try:
        pyspy_path = subprocess.check_output(['which', 'py-spy'], text=True).strip()
    except:
        pyspy_path = "py-spy"  # Fallback if which fails
    
    print("\nNOW ATTACH PY-SPY TO THIS PROCESS!")
    print(f"Process PID: {__import__('os').getpid()}")
    print("\nRun in another terminal:")
    print(f"  {pyspy_path} record --pid {__import__('os').getpid()} --rate 100 --format speedscope --output profile_training_only.speedscope")
    print("\nPress ENTER when py-spy is attached and recording...")
    input()
    
    print("\nStarting training loop (this is what gets profiled)...")
    
    # Train (THIS is what gets profiled)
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
        callbacks=DummyCallback(),
        lr_scheduler=None,
        start_epoch=1,
        max_epochs=10,
    )
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print("\nStop py-spy recording (Ctrl+C in py-spy terminal)")
    print("Then view profile_training_only.speedscope at https://www.speedscope.app/")

if __name__ == "__main__":
    main()
