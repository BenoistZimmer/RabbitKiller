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

from ndi_bias_correction.config import config
from ndi_bias_correction.dataset import NDIDataset, create_batch_generator
from ndi_bias_correction.model import BiasCorrectionNetwork, save_model


def train_epoch(
    model: nn.Module,
    train_dataset: NDIDataset,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    batch_size: int,
) -> float:
    """Train the model for one epoch.

    Args:
        model: Neural network model
        train_dataset: Training dataset (data already on correct device)
        optimizer: Optimizer for training
        criterion: Loss function
        batch_size: Batch size for training

    Returns:
        Average training loss for the epoch
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for inputs, targets in create_batch_generator(
        train_dataset, batch_size, shuffle=True
    ):
        # Data is already tensors on the correct device

        # Zero gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        # Backward pass and optimization
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    return avg_loss


def validate(
    model: nn.Module, val_dataset: NDIDataset, criterion: nn.Module, batch_size: int
) -> float:
    """Validate the model.

    Args:
        model: Neural network model
        val_dataset: Validation dataset (data already on correct device)
        criterion: Loss function
        batch_size: Batch size for validation

    Returns:
        Average validation loss
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for inputs, targets in create_batch_generator(
            val_dataset, batch_size, shuffle=False
        ):
            # Data is already tensors on the correct device

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            total_loss += loss.item()
            num_batches += 1

    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    return avg_loss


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
    print()

    # Check if CUDA is available if requested
    if device == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available. Using CPU instead.")
        device = "cpu"

    # Load data
    print("Loading data from database...")
    dataset = NDIDataset(device=device)
    train_dataset, val_dataset = dataset.split_train_validation(validation_split)
    print()

    # Determine input/output sizes from the dataset
    input_size = train_dataset.inputs.shape[1]
    output_size = train_dataset.targets.shape[1]
    print(f"Network architecture: {input_size} inputs -> {output_size} outputs")

    # Create model
    print("Creating model...")
    model = BiasCorrectionNetwork(
        num_layers=config.num_layers,
        neurons_per_layer=config.neurons_per_layer,
        input_size=input_size,
        output_size=output_size,
    )
    model = model.to(device)
    print(model.get_architecture_summary())
    print()

    # Setup loss function and optimizer
    criterion = nn.MSELoss()  # Mean Squared Error for regression
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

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
        train_loss = train_epoch(model, train_dataset, optimizer, criterion, batch_size)

        # Validate
        val_loss = validate(model, val_dataset, criterion, batch_size)

        # Print progress
        print(
            f"Epoch {epoch:3d}/{num_epochs} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}"
        )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = model_dir / f"{model_name}_best.pth"
            save_model(model, str(best_model_path))
            print(f"  → Saved best model (val_loss: {val_loss:.6f})")

        # Save checkpoint periodically
        if epoch % save_every == 0:
            checkpoint_path = model_dir / f"{model_name}_epoch{epoch}.pth"
            save_model(model, str(checkpoint_path))
            print(f"  → Saved checkpoint at epoch {epoch}")

    # Save final model
    final_model_path = model_dir / f"{model_name}_final.pth"
    save_model(model, str(final_model_path))

    print()
    print("=" * 60)
    print("Training completed!")
    print("=" * 60)
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Models saved in: {model_dir}")
    print(f"  - Best model: {model_name}_best.pth")
    print(f"  - Final model: {model_name}_final.pth")
    print("=" * 60)
