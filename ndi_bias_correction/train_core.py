"""
Core training functionality shared between regular training and Ray Tune.

This module extracts the common training logic to eliminate duplication between
action_train.py and action_tune.py. It uses a callback system to allow different
reporting mechanisms (TensorBoard, Ray Tune, etc.).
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

    Returns:
        Tuple of (average_loss, aggregated_metrics_dict)
    """
    model.train()
    total_loss_tensor = torch.tensor(0.0, device=next(model.parameters()).device)
    num_batches = 0

    for inputs, t2_measured, targets in train_loader:
        optimizer.zero_grad()

        # Forward pass with mixed precision
        with torch.amp.autocast(device_type='cuda', enabled=scaler.is_enabled()):
            correction = model(inputs)
            correction_physical = correction * correction_scale
            corrected_pose = targets + correction_physical
            
            # Renormalize quaternion
            trans_part = corrected_pose[:, :3]
            quat_part = corrected_pose[:, 3:7]
            quat_norm = torch.norm(quat_part, dim=1, keepdim=True)
            quat_normalized = quat_part / quat_norm
            corrected_pose = torch.cat([trans_part, quat_normalized], dim=1)

            # Geometric consistency loss
            loss_result = criterion(corrected_pose, t2_measured, targets)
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
) -> tuple[float, dict]:
    """Validate the model.

    Args:
        model: Neural network model
        val_loader: DataLoader for validation data
        criterion: Loss function
        correction_scale: Scale factors for correction normalization

    Returns:
        Tuple of (average_loss, aggregated_metrics_dict)
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    accumulated_metrics = {}

    with torch.no_grad():
        for inputs, t2_measured, targets in val_loader:
            correction = model(inputs)
            correction_physical = correction * correction_scale
            corrected_pose = targets + correction_physical
            
            # Renormalize quaternion
            trans_part = corrected_pose[:, :3]
            quat_part = corrected_pose[:, 3:7]
            quat_norm = torch.norm(quat_part, dim=1, keepdim=True)
            quat_normalized = quat_part / quat_norm
            corrected_pose = torch.cat([trans_part, quat_normalized], dim=1)

            # Geometric consistency loss with metrics
            loss_result = criterion(corrected_pose, t2_measured, targets)
            if isinstance(loss_result, tuple):
                loss, metrics = loss_result
                # Accumulate metrics
                for key, value in metrics.items():
                    if key not in accumulated_metrics:
                        accumulated_metrics[key] = 0.0
                    accumulated_metrics[key] += value
            else:
                loss = loss_result

            total_loss += loss.item()
            num_batches += 1

    avg_loss = total_loss / num_batches
    
    # Average accumulated metrics
    for key in accumulated_metrics:
        accumulated_metrics[key] /= num_batches
    
    return avg_loss, accumulated_metrics


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler,
    correction_scale: torch.Tensor,
    config: Any,
    callbacks: Optional[TrainingCallbacks] = None,
    start_epoch: int = 1,
    max_epochs: Optional[int] = None,
    lr_scheduler: Optional[Any] = None,  # LR scheduler (e.g., ReduceLROnPlateau)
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
        callbacks: Optional callbacks for reporting/checkpointing
        start_epoch: Starting epoch number (for resuming training)
        max_epochs: Maximum epochs to train (defaults to config.num_epochs)
        lr_scheduler: Optional learning rate scheduler (e.g., ReduceLROnPlateau)
        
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
            correction_scale, config.gradient_clip_max_norm
        )
        
        # Validate
        val_loss, val_metrics = validate(model, val_loader, criterion, correction_scale)
        
        # Step LR scheduler if provided (after validation)
        if lr_scheduler is not None:
            # ReduceLROnPlateau needs the metric value
            if isinstance(lr_scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                lr_scheduler.step(val_loss)
            else:
                # Other schedulers (StepLR, CosineAnnealing, etc.)
                lr_scheduler.step()
        
        # Get current learning rate (after scheduler step)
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
            if config.early_stopping_patience > 0 and config.early_stopping_restore_best:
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
            
            # Check early stopping
            if config.early_stopping_patience > 0 and patience_counter >= config.early_stopping_patience:
                callbacks.on_early_stop(epoch, best_epoch, best_val_loss)
                
                # Restore best weights if configured
                if config.early_stopping_restore_best and best_model_state is not None:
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
