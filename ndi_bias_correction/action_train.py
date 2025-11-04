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
) -> tuple[float, dict]:
    """Train the model for one epoch.

    Args:
        model: Neural network model
        train_loader: DataLoader for training data (handles batching and shuffling)
        optimizer: Optimizer for training
        criterion: Loss function (may return tuple of (loss, metrics))
        scaler: Gradient scaler for mixed precision training

    Returns:
        Tuple of (average_loss, aggregated_metrics_dict)
    """
    model.train()
    total_loss_tensor = torch.tensor(0.0, device=next(model.parameters()).device)
    num_batches = 0

    for inputs, targets in train_loader:
        # Data is already tensors on the correct device

        # Zero gradients
        optimizer.zero_grad()

        # Forward pass with automatic mixed precision (FP16)
        with torch.amp.autocast(device_type='cuda'):
            outputs = model(inputs)

            # TODO: Update dataset to provide T2 (5spheres in size3 frame) alongside inputs/targets
            # For now, using targets as placeholder for T2
            # Expected signature: criterion(predictions, t2_measured, targets_optional)
            t2_measured = targets  # PLACEHOLDER: Should be actual T2 from database

            # Compute loss (skip metrics during training to avoid GPU sync)
            loss_result = criterion(outputs, t2_measured, None)  # Pass None for targets to skip metrics
            if isinstance(loss_result, tuple):
                loss, _ = loss_result  # Ignore metrics during training
            else:
                loss = loss_result

        # Backward pass and optimization with gradient scaling
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss_tensor += loss.detach()  # Accumulate on GPU, no sync
        num_batches += 1

    # Single GPU->CPU sync at end of epoch
    avg_loss = (total_loss_tensor / num_batches).item() if num_batches > 0 else 0.0
    avg_metrics = {}  # No metrics during training

    return avg_loss, avg_metrics


def validate(
    model: nn.Module, val_loader: DataLoader, criterion: nn.Module
) -> tuple[float, dict]:
    """Validate the model.

    Args:
        model: Neural network model
        val_loader: DataLoader for validation data (handles batching)
        criterion: Loss function (may return tuple of (loss, metrics))

    Returns:
        Tuple of (average_loss, aggregated_metrics_dict)
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    accumulated_metrics = {}

    with torch.no_grad():
        for inputs, targets in val_loader:
            # Data is already tensors on the correct device

            # Forward pass
            outputs = model(inputs)

            # TODO: Update dataset to provide T2 (5spheres in size3 frame) alongside inputs/targets
            # For now, using targets as placeholder for T2
            t2_measured = targets  # PLACEHOLDER: Should be actual T2 from database

            # Loss function may return (loss, metrics) or just loss
            loss_result = criterion(outputs, t2_measured, targets)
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

    # TODO: Need to update dataset to include T2 columns (5spheres transform in size3 frame)
    # Expected columns in database: 5spheres-ForS3-05Feb25_witness_inSIZE_Tx/Ty/Tz/Qw/Qx/Qy/Qz

    # PLACEHOLDER: This assumes targets contain T2 data [Tx, Ty, Tz, Qw, Qx, Qy, Qz]
    # In reality, need to load T2 separately from database
    all_t2 = torch.cat(
        [train_dataset.targets, val_dataset.targets], dim=0
    )  # TODO: Load actual T2 data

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

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Create gradient scaler for mixed precision training
    scaler = torch.amp.GradScaler('cuda')
    print("Using automatic mixed precision (FP16) training for better GPU utilization")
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

    # Training loop
    print("=" * 60)
    print("Starting training...")
    print("=" * 60)

    best_val_loss = math.inf

    for epoch in range(1, num_epochs + 1):
        # Train for one epoch
        train_loss, _ = train_epoch(
            model, train_loader, optimizer, criterion, scaler
        )

        # Validate
        val_loss, val_metrics = validate(model, val_loader, criterion)

        # Print progress
        print(
            f"Epoch {epoch:3d}/{num_epochs} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}"
        )

        # Print detailed metrics if available
        if val_metrics:
            print(
                f"  Transform Deviation: {val_metrics['transform_deviation']:.3f}mm | "
                f"Target Transform Deviation: {val_metrics['target_transform_deviation']:.3f}mm"
            )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = model_dir / f"{model_name}_best.pth"
            model.save(str(best_model_path))
            print(f"  → Saved best model (val_loss: {val_loss:.6f})")

        # Save checkpoint periodically
        if epoch % save_every == 0:
            checkpoint_path = model_dir / f"{model_name}_epoch{epoch}.pth"
            model.save(str(checkpoint_path))
            print(f"  → Saved checkpoint at epoch {epoch}")

    # Save final model
    final_model_path = model_dir / f"{model_name}_final.pth"
    model.save(str(final_model_path))

    print()
    print("=" * 60)
    print("Training completed!")
    print("=" * 60)
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Models saved in: {model_dir}")
    print(f"  - Best model: {model_name}_best.pth")
    print(f"  - Final model: {model_name}_final.pth")
    print("=" * 60)
