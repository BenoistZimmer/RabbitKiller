"""
Core training functionality shared between regular training and Ray Tune.

This module extracts the common training logic to eliminate duplication between
action_train.py and action_tune.py. It uses a callback system to allow different
reporting mechanisms (TensorBoard, Ray Tune, etc.).

KNOWN ISSUES:
=============
1. ✅ FIXED (2025-11-10): Quaternion correction now uses multiplication
   - Was: Addition + renormalization (mathematically incorrect)
   - Now: Proper quaternion multiplication via quaternion_multiply()
   - Expected: Better convergence and baseline starting at 0% instead of -0.7%
   
2. ⚠️ OPEN: Baseline metric may be incorrect due to T2_avg computation
   - Using simple average of T2 measurements as "ground truth"
   - May need more robust T2 reference (median, filtering, etc.)
"""

import math
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any

from ndi_bias_correction.geometrics import quaternion_average


class TrainingCallbacks:
    """Base class for training callbacks. Override methods to customize behavior."""
    
    def on_training_start(self, model: nn.Module, config: Any, device: str):
        """Called once at the start of training."""
        pass
    
    def on_epoch_start(self, epoch: int):
        """Called at the start of each epoch."""
        pass
    
    def on_epoch_end(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        val_metrics: Dict[str, float],
        reg_weight: float,
        learning_rate: float,
    ):
        """Called at the end of each epoch with all metrics."""
        pass
    
    def on_improvement(
        self,
        epoch: int,
        model: nn.Module,
        optimizer: optim.Optimizer,
        val_loss: float,
        val_metrics: Dict[str, float],
    ):
        """Called when validation loss improves (new best model)."""
        pass
    
    def on_checkpoint(self, epoch: int, model: nn.Module, optimizer: optim.Optimizer, best_val_loss: float):
        """Called periodically to save checkpoints."""
        pass
    
    def should_stop_early(self) -> bool:
        """Return True if training should stop early."""
        return False
    
    def on_early_stop(self, epoch: int, best_epoch: int, best_val_loss: float):
        """Called when early stopping is triggered."""
        pass
    
    def on_training_end(self, model: nn.Module, optimizer: optim.Optimizer, best_val_loss: float, final_epoch: int):
        """Called once at the end of training."""
        pass


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler,
    correction_scale: torch.Tensor,
    gradient_clip_max_norm: float,
    t2_lookup: dict,
) -> tuple[float, dict]:
    """Train the model for one epoch.

    Args:
        model: Neural network model
        train_loader: DataLoader for training data
        optimizer: Optimizer for training
        criterion: Loss function
        scaler: Gradient scaler for mixed precision
        correction_scale: Scale factors for correction normalization
        gradient_clip_max_norm: Maximum gradient norm for clipping
        t2_lookup: Dict mapping experiment names to average T2 tensors

    Returns:
        Tuple of (average_loss, aggregated_metrics_dict)
    """
    model.train()
    total_loss_tensor = torch.tensor(0.0, device=next(model.parameters()).device)
    num_batches = 0
    
    # Get target device from model
    device = next(model.parameters()).device
    
    # Convert t2_lookup to list indexed by experiment indices
    # Sort by experiment name for consistent ordering
    sorted_exp_names = sorted(t2_lookup.keys())
    t2_list = [t2_lookup[name].to(device) for name in sorted_exp_names]
    t2_tensor = torch.stack(t2_list)  # Shape: (num_experiments, 7) on model device

    for inputs, t2_measured, targets, exp_indices in train_loader:
        # Move batch to device (no-op if already on correct device)
        inputs = inputs.to(device, non_blocking=True)
        t2_measured = t2_measured.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        exp_indices = exp_indices.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        # Lookup T2_avg for each sample in batch
        batch_t2_avg = t2_tensor[exp_indices]  # Shape: (batch_size, 7)

        # Forward pass with mixed precision
        with torch.amp.autocast(device_type='cuda', enabled=scaler.is_enabled()):
            # Network outputs correction deltas: [Tx, Ty, Tz, Rx, Ry, Rz]
            # where Tx/Ty/Tz are translation corrections (mm)
            # and Rx/Ry/Rz are rotation corrections in axis-angle (radians)
            correction = model(inputs)
            correction_physical = correction * correction_scale
            
            # Apply correction to pose
            # Split into translation and rotation parts
            target_trans = targets[:, :3]
            target_quat = targets[:, 3:7]
            correction_trans = correction_physical[:, :3]
            correction_axis_angle = correction_physical[:, 3:6]
            
            # Translation: simple addition (linear space)
            corrected_trans = target_trans + correction_trans
            
            # Rotation: convert axis-angle to quaternion, then multiply
            from ndi_bias_correction.geometrics import axis_angle_to_quaternion, quaternion_multiply
            correction_quat = axis_angle_to_quaternion(correction_axis_angle)
            corrected_quat = quaternion_multiply(target_quat, correction_quat)
            
            # Combine corrected translation and rotation
            corrected_pose = torch.cat([corrected_trans, corrected_quat], dim=1)
            
        with torch.amp.autocast(device_type='cuda', enabled=scaler.is_enabled()):
            # Geometric consistency loss with per-experiment T2_avg
            loss_result = criterion(corrected_pose, t2_measured, targets, batch_t2_avg)
            if isinstance(loss_result, tuple):
                loss, metrics = loss_result
            else:
                loss = loss_result

        # Backward pass with gradient scaling
        scaler.scale(loss).backward()
        
        # Gradient clipping (on unscaled gradients)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_max_norm)
        
        # Optimizer step with scaling
        scaler.step(optimizer)
        scaler.update()

        total_loss_tensor += loss.detach()
        num_batches += 1

    avg_loss = (total_loss_tensor / num_batches).item()
    return avg_loss, {}


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    correction_scale: torch.Tensor,
    t2_lookup: dict,
) -> tuple[float, dict]:
    """Validate the model.

    Args:
        model: Neural network model
        val_loader: DataLoader for validation data
        criterion: Loss function
        correction_scale: Scale factors for correction normalization
        t2_lookup: Dict mapping experiment names to average T2 tensors

    Returns:
        Tuple of (average_loss, aggregated_metrics_dict)
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    # Get target device from model
    device = next(model.parameters()).device
    
    # Convert t2_lookup to tensor indexed by experiment indices
    sorted_exp_names = sorted(t2_lookup.keys())
    t2_list = [t2_lookup[name].to(device) for name in sorted_exp_names]
    t2_tensor = torch.stack(t2_list)  # Move to model device
    
    # Get target device from model
    device = next(model.parameters()).device
    
    # Accumulate scalar metrics (means, etc.) and distance tensors for percentiles
    accumulated_scalar_metrics = {}
    all_geo_distances = []
    all_raw_distances = []  # Baseline with filtered data (what network trains on)
    all_raw_unfiltered_distances = []  # Baseline with unfiltered data (for experts)

    with torch.no_grad():
        for inputs, t2_measured, targets, exp_indices in val_loader:
            # Move batch to device
            inputs = inputs.to(device, non_blocking=True)
            t2_measured = t2_measured.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            exp_indices = exp_indices.to(device, non_blocking=True)
            
            # Lookup T2_avg for each sample in batch
            batch_t2_avg = t2_tensor[exp_indices]
            
            # Network outputs correction deltas: [Tx, Ty, Tz, Rx, Ry, Rz]
            correction = model(inputs)
            correction_physical = correction * correction_scale
            
            # Apply correction to pose
            target_trans = targets[:, :3]
            target_quat = targets[:, 3:7]
            correction_trans = correction_physical[:, :3]
            correction_axis_angle = correction_physical[:, 3:6]
            
            # Translation: simple addition
            corrected_trans = target_trans + correction_trans
            
            # Rotation: convert axis-angle to quaternion, then multiply
            from ndi_bias_correction.geometrics import axis_angle_to_quaternion, quaternion_multiply
            correction_quat = axis_angle_to_quaternion(correction_axis_angle)
            corrected_quat = quaternion_multiply(target_quat, correction_quat)
            
            # Combine corrected translation and rotation
            corrected_pose = torch.cat([corrected_trans, corrected_quat], dim=1)

            # Geometric consistency loss with metrics and per-experiment T2_avg
            loss_result = criterion(corrected_pose, t2_measured, targets, batch_t2_avg)
            if isinstance(loss_result, tuple):
                loss, metrics = loss_result
                
                # Accumulate scalar metrics (everything except percentiles)
                for key, value in metrics.items():
                    if not key.startswith('geo_p') and not key.startswith('raw_p'):
                        if key not in accumulated_scalar_metrics:
                            accumulated_scalar_metrics[key] = 0.0
                        accumulated_scalar_metrics[key] += value
                
                # Store distance tensors for percentile computation (need the actual tensors, not per-batch percentiles)
                # We'll recompute distances here since loss function only returns scalars
                # This is slightly redundant but ensures correct percentile calculation
                from ndi_bias_correction.geometrics import transform_point_quat
                
                # Extract components
                t1_corr_trans, t1_corr_quat = corrected_pose[:, :3], corrected_pose[:, 3:]
                t2_meas_trans, t2_meas_quat = t2_measured[:, :3], t2_measured[:, 3:]
                t1_raw_trans, t1_raw_quat = targets[:, :3], targets[:, 3:]
                
                # Compute witness positions using batch_t2_avg (already computed above)
                batch_size = corrected_pose.shape[0]
                witness_local = torch.tensor([[0.0, 0.0, 0.0]], device=corrected_pose.device).expand(batch_size, -1)
                t2_avg_trans = batch_t2_avg[:, :3]
                t2_avg_quat = batch_t2_avg[:, 3:]
                
                # Corrected path: p1 = T1_corrected × T2_avg × p_local
                p_after_t2_avg = transform_point_quat(witness_local, t2_avg_trans, t2_avg_quat)
                p1 = transform_point_quat(p_after_t2_avg, t1_corr_trans, t1_corr_quat)
                
                # Ground truth: p2 = T3_measured × p_local (T3 is absolute, precomputed)
                p2 = transform_point_quat(witness_local, t2_meas_trans, t2_meas_quat)
                
                # Distances
                geo_distances = torch.norm(p1 - p2, dim=1)
                
                # Raw baseline distances (FILTERED data): p_raw = T1_raw × T2_avg × p_local
                p_raw_avg = transform_point_quat(p_after_t2_avg, t1_raw_trans, t1_raw_quat)
                raw_distances = torch.norm(p_raw_avg - p2, dim=1)
                
                all_geo_distances.append(geo_distances.cpu())
                all_raw_distances.append(raw_distances.cpu())
                
                # Unfiltered baseline distances (for experts): Use unfiltered targets/t2_measured if available
                # Access dataset directly through val_loader to get unfiltered data
                if hasattr(val_loader.dataset, 'targets_unfiltered') and hasattr(val_loader.dataset, 't2_measured_unfiltered'):
                    # Get the indices of this batch in the full dataset
                    # Since we're iterating through val_loader, we need to track batch index
                    # For now, we'll compute this on all validation data at the end
                    pass  # Will compute separately after loop
                
            else:
                loss = loss_result

            total_loss += loss.item()
            num_batches += 1

    avg_loss = total_loss / num_batches
    
    # Average scalar metrics
    for key in accumulated_scalar_metrics:
        accumulated_scalar_metrics[key] /= num_batches
    
    # Compute percentiles across ALL validation samples (not per-batch average)
    if all_geo_distances and all_raw_distances:
        all_geo_distances = torch.cat(all_geo_distances)
        all_raw_distances = torch.cat(all_raw_distances)
        
        # NOTE: Unfiltered baseline is NOT computed here - it should be computed ONCE
        # at the start of training and cached, since it never changes.
        # TODO: Move baseline computation to training initialization
        raw_unfiltered_distances = None  # Placeholder for now
        
        # Get percentile values from config
        from ndi_bias_correction import config
        percentile_values = [p for p, _ in config.config.error_percentiles]
        
        # Compute percentiles
        geo_percentiles = torch.quantile(all_geo_distances, 
                                         torch.tensor([p/100.0 for p in percentile_values]))
        raw_percentiles = torch.quantile(all_raw_distances,
                                         torch.tensor([p/100.0 for p in percentile_values]))
        
        # Add to metrics
        for i, (percentile, _) in enumerate(config.config.error_percentiles):
            accumulated_scalar_metrics[f"geo_p{percentile}"] = geo_percentiles[i].item()
            accumulated_scalar_metrics[f"raw_p{percentile}"] = raw_percentiles[i].item()
    
    return avg_loss, accumulated_scalar_metrics


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler,
    correction_scale: torch.Tensor,
    config: Any,
    t2_lookup: dict,
    callbacks: Optional[TrainingCallbacks] = None,
    lr_scheduler: Optional[Any] = None,
    start_epoch: int = 1,
    max_epochs: Optional[int] = None,
) -> tuple[nn.Module, int, float]:
    """
    Core training loop with callback support.
    
    Args:
        model: Neural network model to train
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        optimizer: Optimizer for training
        criterion: Loss function (must have set_regularization_weight method)
        scaler: Gradient scaler for mixed precision
        correction_scale: Scale factors for correction normalization
        config: Configuration object with training parameters
        t2_lookup: Dict mapping experiment names to average T2 tensors
        callbacks: Optional callbacks for reporting/checkpointing
        start_epoch: Starting epoch number (for resuming training)
        max_epochs: Maximum epochs to train (defaults to config.num_epochs)
        
    Returns:
        Tuple of (trained_model, final_epoch, best_val_loss)
    """
    if callbacks is None:
        callbacks = TrainingCallbacks()
    
    if max_epochs is None:
        max_epochs = config.num_epochs
    
    device = next(model.parameters()).device
    
    # Notify callback of training start
    callbacks.on_training_start(model, config, str(device))
    
    # Early stopping state
    best_val_loss = math.inf
    best_epoch = start_epoch - 1
    patience_counter = 0
    best_model_state = None
    
    # Training loop
    for epoch in range(start_epoch, start_epoch + max_epochs):
        callbacks.on_epoch_start(epoch)
        
        # GPU thermal protection - check before starting epoch
        if hasattr(callbacks, 'hw_monitor') and callbacks.hw_monitor.nvml_available:
            metrics = callbacks.hw_monitor.get_metrics()
            gpu_temps = [metrics.get(f"gpu{i}_temperature_C", 0) 
                        for i in range(callbacks.hw_monitor.gpu_count)]
            max_gpu_temp = max(gpu_temps) if gpu_temps else 0
            
            if max_gpu_temp >= config.gpu_temp_pause_threshold:
                print(f"\n⚠ GPU THERMAL PROTECTION ACTIVATED!")
                print(f"  Max GPU temp: {max_gpu_temp}°C (threshold: {config.gpu_temp_pause_threshold}°C)")
                print(f"  Pausing training until temp drops below {config.gpu_temp_resume_threshold}°C...")
                
                import time
                while True:
                    time.sleep(10)  # Check every 10 seconds
                    metrics = callbacks.hw_monitor.get_metrics()
                    gpu_temps = [metrics.get(f"gpu{i}_temperature_C", 0) 
                                for i in range(callbacks.hw_monitor.gpu_count)]
                    max_gpu_temp = max(gpu_temps) if gpu_temps else 0
                    print(f"  Current max GPU temp: {max_gpu_temp}°C", end='\r')
                    
                    if max_gpu_temp < config.gpu_temp_resume_threshold:
                        print(f"\n✓ GPU cooled to {max_gpu_temp}°C - resuming training...")
                        break
        
        # Update regularization weight schedule
        if epoch <= config.regularization_decay_epochs:
            progress = (epoch - 1) / config.regularization_decay_epochs
            reg_weight = (
                config.regularization_weight_start * (1 - progress) +
                config.regularization_weight_end * progress
            )
        else:
            reg_weight = config.regularization_weight_end
        
        criterion.set_regularization_weight(reg_weight)
        
        # Train for one epoch
        train_loss, _ = train_epoch(
            model, train_loader, optimizer, criterion, scaler,
            correction_scale, config.gradient_clip_max_norm, t2_lookup
        )
        
        # Validate
        val_loss, val_metrics = validate(model, val_loader, criterion, correction_scale, t2_lookup)
        
        # Get current learning rate
        learning_rate = optimizer.param_groups[0]['lr']
        
        # Report metrics via callback
        callbacks.on_epoch_end(
            epoch, train_loss, val_loss, val_metrics, reg_weight, learning_rate
        )
        
        # Check for improvement
        improvement = best_val_loss - val_loss
        if improvement > config.early_stopping_min_delta:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            
            # Save best model state for potential restoration
            if config.early_stopping_patience > 0 and config.early_stopping_restore_best_weights:
                best_model_state = {
                    'model': model.state_dict().copy(),
                    'optimizer': optimizer.state_dict().copy(),
                    'epoch': epoch,
                }
            
            # Notify callback of improvement
            callbacks.on_improvement(epoch, model, optimizer, val_loss, val_metrics)
        else:
            # No improvement
            patience_counter += 1
        
        # Step learning rate scheduler if provided
        if lr_scheduler is not None:
            lr_scheduler.step(val_loss)
            
            # Check early stopping
            if config.early_stopping_patience > 0 and patience_counter >= config.early_stopping_patience:
                callbacks.on_early_stop(epoch, best_epoch, best_val_loss)
                
                # Restore best weights if configured
                if config.early_stopping_restore_best_weights and best_model_state is not None:
                    model.load_state_dict(best_model_state['model'])
                    optimizer.load_state_dict(best_model_state['optimizer'])
                
                # Stop early via callback
                if callbacks.should_stop_early():
                    break
        
        # Periodic checkpoint
        if hasattr(config, 'save_every') and epoch % config.save_every == 0:
            callbacks.on_checkpoint(epoch, model, optimizer, best_val_loss)
        
        # Allow callback to request early stop (e.g., Ray Tune trial termination)
        if callbacks.should_stop_early():
            break
    
    # Training complete
    final_epoch = epoch
    callbacks.on_training_end(model, optimizer, best_val_loss, final_epoch)
    
    return model, final_epoch, best_val_loss
