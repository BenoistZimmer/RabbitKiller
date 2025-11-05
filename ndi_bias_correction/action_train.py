"""
Training action for the NDI bias correction neural network.

This module implements the training loop, including data loading,
model training, validation, and model checkpointing.
"""

from pathlib import Path
from datetime import datetime
import math
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from ndi_bias_correction.config import config
from ndi_bias_correction.dataset import NDIDataset
from ndi_bias_correction.model import BiasCorrectionNetwork
from ndi_bias_correction.loss import RigidTransformConsistencyLoss
from ndi_bias_correction.geometrics import quaternion_average


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler,
    correction_scale: torch.Tensor,
) -> tuple[float, dict]:
    """Train the model for one epoch.

    Args:
        model: Neural network model
        train_loader: DataLoader for training data (handles batching and shuffling)
        optimizer: Optimizer for training
        criterion: Loss function (may return tuple of (loss, metrics))
        scaler: Gradient scaler for mixed precision training
        correction_scale: Scale factors for correction normalization [mm, mm, mm, rad, rad, rad, rad]

    Returns:
        Tuple of (average_loss, aggregated_metrics_dict)
    """
    model.train()
    total_loss_tensor = torch.tensor(0.0, device=next(model.parameters()).device)
    num_batches = 0

    for inputs, t2_measured, targets in train_loader:
        # Data is already tensors on the correct device

        # Zero gradients
        optimizer.zero_grad()

        # Forward pass (with optional mixed precision)
        with torch.amp.autocast(device_type='cuda', enabled=config.use_mixed_precision):
            # Network outputs CORRECTION in normalized space (zero = no correction)
            # Normalized space: ±1.0 = correction_scale in physical units
            correction = model(inputs)
            
            # Scale correction to physical units and apply to targets
            # targets already in physical units (mm and unit quaternions)
            correction_physical = correction * correction_scale
            corrected_pose = targets + correction_physical
            
            # Renormalize quaternion to unit length (correction may drift from manifold)
            # IMPORTANT: Don't use in-place operation (breaks autograd), create new tensor
            trans_part = corrected_pose[:, :3]
            quat_part = corrected_pose[:, 3:7]
            quat_norm = torch.norm(quat_part, dim=1, keepdim=True)
            quat_normalized = quat_part / quat_norm
            corrected_pose = torch.cat([trans_part, quat_normalized], dim=1)

            # Geometric consistency loss: compares corrected witness point with raw witness point
            loss_result = criterion(corrected_pose, t2_measured, targets)  # targets = raw T1 for reference
            if isinstance(loss_result, tuple):
                loss, _ = loss_result  # Ignore metrics during training
            else:
                loss = loss_result

        # Backward pass and optimization with gradient scaling
        scaler.scale(loss).backward()
        
        # Gradient clipping to prevent exploding gradients
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.gradient_clip_max_norm)
        
        scaler.step(optimizer)
        scaler.update()

        total_loss_tensor += loss.detach()  # Accumulate on GPU, no sync
        num_batches += 1

    # Single GPU->CPU sync at end of epoch
    avg_loss = (total_loss_tensor / num_batches).item() if num_batches > 0 else 0.0
    avg_metrics = {}  # No metrics during training

    return avg_loss, avg_metrics


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    correction_scale: torch.Tensor,
) -> tuple[float, dict]:
    """Validate the model.

    Args:
        model: Neural network model
        val_loader: DataLoader for validation data (handles batching)
        criterion: Loss function (may return tuple of (loss, metrics))
        correction_scale: Scale factors for correction normalization [mm, mm, mm, rad, rad, rad, rad]

    Returns:
        Tuple of (average_loss, aggregated_metrics_dict)
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    accumulated_metrics = {}

    with torch.no_grad():
        for inputs, t2_measured, targets in val_loader:
            # Data is already tensors on the correct device

            # Forward pass - network outputs CORRECTION in normalized space
            # Normalized space: ±1.0 = correction_scale in physical units
            correction = model(inputs)
            
            # Scale correction to physical units and apply to targets
            correction_physical = correction * correction_scale
            corrected_pose = targets + correction_physical
            
            # Renormalize quaternion to unit length (correction may drift from manifold)
            # Create new tensor (don't modify in-place)
            trans_part = corrected_pose[:, :3]
            quat_part = corrected_pose[:, 3:7]
            quat_norm = torch.norm(quat_part, dim=1, keepdim=True)
            quat_normalized = quat_part / quat_norm
            corrected_pose = torch.cat([trans_part, quat_normalized], dim=1)

            # Geometric consistency loss with metrics
            loss_result = criterion(corrected_pose, t2_measured, targets)  # Include targets for metrics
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

    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0

    # Average accumulated metrics
    avg_metrics = (
        {key: value / num_batches for key, value in accumulated_metrics.items()}
        if num_batches > 0
        else {}
    )

    return avg_loss, avg_metrics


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
    device = config.device

    print("=" * 60)
    print("NDI Bias Correction - Training")
    print("=" * 60)
    print("Configuration:")
    print(f"  Epochs: {num_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Validation split: {validation_split}")
    print(f"  Save every: {save_every} epochs")
    print(f"  Device: {device}")
    print(f"  Batch size: {config.batch_size}")
    print()

    # Check if CUDA is available if requested
    if device == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available. Using CPU instead.")
        device = "cpu"

    # Load data
    print("Loading data from database...")
    dataset = NDIDataset(device=device)
    train_dataset, val_dataset = dataset.split_train_validation(validation_split)
    
    # Dataset size diagnostics
    print(f"Dataset size:")
    print(f"  Training samples: {len(train_dataset):,}")
    print(f"  Validation samples: {len(val_dataset):,}")
    print(f"  Batches per epoch: {len(train_dataset) // batch_size}")
    print()

    # Determine input/output sizes from the dataset
    input_size = train_dataset.inputs.shape[1]
    output_size = 7  # 3 translation + 4 quaternion (Tx, Ty, Tz, Qw, Qx, Qy, Qz)
    print(
        f"Network architecture: {input_size} inputs -> {output_size} outputs (3 trans + 4 quat)"
    )

    # Create model
    print("Creating model...")
    model = BiasCorrectionNetwork(
        input_size=input_size,
        output_size=output_size,
    )
    model = model.to(device)
    print(model.get_architecture_summary())
    print()

    # Compute average T2 (spheres in size3 frame) from entire dataset
    print("Computing average T2 (rigid transform: 5-spheres in size3 frame)...")

    # T2 is the witness transform: 5spheres-ForS3-05Feb25_witness_inSIZE_Tx/Ty/Tz/Qw/Qx/Qy/Qz
    # This represents the rigid relationship between NaviTracker and 5-spheres reference
    all_t2 = torch.cat(
        [train_dataset.t2_measured, val_dataset.t2_measured], dim=0
    )

    # Average translation (simple mean)
    avg_t2_trans = all_t2[:, :3].mean(dim=0)

    # Average rotation (quaternion averaging using eigenvalue method)
    all_t2_quats = all_t2[:, 3:7]  # Quaternions [Qw, Qx, Qy, Qz]
    assert all_t2_quats.shape[1] == 4, "Quaternions must have 4 components"
    avg_t2_quat = quaternion_average(all_t2_quats)

    print(
        f"  Average T2 translation: [{avg_t2_trans[0]:.2f}, {avg_t2_trans[1]:.2f}, {avg_t2_trans[2]:.2f}] mm"
    )
    print(
        f"  Average T2 quaternion: [{avg_t2_quat[0]:.4f}, {avg_t2_quat[1]:.4f}, {avg_t2_quat[2]:.4f}, {avg_t2_quat[3]:.4f}]"
    )
    print()

    # Setup loss function and optimizer
    print("Loss function: RigidTransformConsistencyLoss")
    criterion = RigidTransformConsistencyLoss(
        avg_t2_trans=avg_t2_trans, avg_t2_quat=avg_t2_quat
    )
    print(f"  Regularization schedule: {config.regularization_weight_start:.2f} → {config.regularization_weight_end:.2f} over {config.regularization_decay_epochs} epochs")
    if config.percentile_loss_weight > 0:
        mean_weight = 1.0 - config.percentile_loss_weight
        print(f"  Geometric loss: {mean_weight:.1%} mean + {config.percentile_loss_weight:.1%} p{config.percentile_loss_target} (robust to outliers)")
    else:
        print(f"  Geometric loss: 100% mean (standard average)")

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Create gradient scaler for mixed precision training (even if disabled, scaler is no-op)
    scaler = torch.amp.GradScaler('cuda', enabled=config.use_mixed_precision)
    if config.use_mixed_precision:
        print("Using automatic mixed precision (FP16) for forward pass (FP32 gradients/weights)")
    else:
        print("Using full precision (FP32) training")
    print()

    # Create DataLoaders
    # Note: num_workers must be 0 when data is on GPU (CUDA doesn't support multiprocessing)
    # Data is already on GPU from dataset, so no pin_memory needed
    print("Creating DataLoaders...")
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    print()

    # Setup model saving directory
    model_dir = Path(config.model_save_path)
    model_dir.mkdir(parents=True, exist_ok=True)

    # Generate model name if not provided
    if model_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"bias_correction_{timestamp}"

    # Setup TensorBoard writer
    log_dir = Path(config.model_save_path).parent / "runs" / model_name
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))
    print(f"TensorBoard logs: {log_dir}")
    print(f"  → Run: tensorboard --logdir {log_dir.parent}")
    print()

    # Training loop
    print("=" * 60)
    print("Starting training...")
    print("=" * 60)

    best_val_loss = math.inf

    # Get correction scale from training dataset
    correction_scale = train_dataset.correction_scale.to(device)

    for epoch in range(1, num_epochs + 1):
        # Update regularization weight schedule (linearly decay from start to end)
        if epoch <= config.regularization_decay_epochs:
            # Linear decay from start_weight to end_weight
            progress = (epoch - 1) / config.regularization_decay_epochs
            reg_weight = (
                config.regularization_weight_start * (1 - progress) +
                config.regularization_weight_end * progress
            )
        else:
            # After decay period, use end weight
            reg_weight = config.regularization_weight_end
        
        criterion.set_regularization_weight(reg_weight)
        
        # Train for one epoch
        train_loss, _ = train_epoch(
            model, train_loader, optimizer, criterion, scaler, correction_scale
        )

        # Validate
        val_loss, val_metrics = validate(model, val_loader, criterion, correction_scale)

        # Log to TensorBoard
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Hyperparameters/regularization_weight', reg_weight, epoch)
        writer.add_scalar('Hyperparameters/learning_rate', optimizer.param_groups[0]['lr'], epoch)

        # Print progress (all losses are in mm)
        print(
            f"Epoch {epoch:3d}/{num_epochs} | "
            f"Train Loss: {train_loss:.3f}mm | "
            f"Val Loss: {val_loss:.3f}mm"
        )

        # Print detailed metrics if available
        if val_metrics:
            geo_loss = val_metrics.get('geometric_loss', 0)  # Blended loss (what network optimizes)
            geo_mean = val_metrics.get('geometric_loss_mean', geo_loss)  # Pure mean
            target_dev = val_metrics.get('target_transform_deviation', None)
            reg_loss = val_metrics.get('regularization', 0)
            
            # Print mean errors (show blend if percentile weighting is used)
            if config.percentile_loss_weight > 0:
                print(f"  Mean: {geo_mean:.3f}mm (Loss: {geo_loss:.3f}mm)", end="")
            else:
                print(f"  Mean: {geo_mean:.3f}mm", end="")
            if target_dev is not None:
                print(f" (Raw: {target_dev:.3f}mm)", end="")
            print(f" | Reg: {reg_loss:.3f} (weight: {reg_weight:.3f})")
            
            # Log and print percentiles (worst-case guarantees)
            percentile_strs = []
            for p in config.error_percentiles:
                geo_p = val_metrics.get(f'geo_p{p}', None)
                raw_p = val_metrics.get(f'raw_p{p}', None)
                if geo_p is not None and raw_p is not None:
                    # Log to TensorBoard
                    writer.add_scalar(f'Metrics/corrected_p{p}', geo_p, epoch)
                    writer.add_scalar(f'Metrics/raw_p{p}', raw_p, epoch)
                    percentile_strs.append(f"p{p}: {geo_p:.3f}mm (Raw: {raw_p:.3f}mm)")
            if percentile_strs:
                print(f"  {' | '.join(percentile_strs)}")
            
            # Log mean errors to TensorBoard
            writer.add_scalar('Metrics/corrected_mean', geo_mean, epoch)
            if target_dev is not None:
                writer.add_scalar('Metrics/raw_mean', target_dev, epoch)
            writer.add_scalar('Metrics/regularization', reg_loss, epoch)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = model_dir / f"{model_name}_best.pth"
            model.save(str(best_model_path))
            print(f"  → Saved best model (val_loss: {val_loss:.3f}mm)")

        # Save checkpoint periodically
        if epoch % save_every == 0:
            checkpoint_path = model_dir / f"{model_name}_epoch{epoch}.pth"
            model.save(str(checkpoint_path))
            print(f"  → Saved checkpoint at epoch {epoch}")

    # Save final model
    final_model_path = model_dir / f"{model_name}_final.pth"
    model.save(str(final_model_path))

    # Close TensorBoard writer
    writer.close()

    print()
    print("=" * 60)
    print("Training completed!")
    print("=" * 60)
    print(f"Best validation loss: {best_val_loss:.3f}mm")
    print(f"Models saved in: {model_dir}")
    print(f"  - Best model: {model_name}_best.pth")
    print(f"TensorBoard logs: {log_dir}")
    print(f"  - Final model: {model_name}_final.pth")
    print("=" * 60)
