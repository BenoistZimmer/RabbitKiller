"""
Neural network model for NDI sensor bias correction.

Implements a fully connected feedforward network with configurable
number of layers and neurons per layer.
"""

import torch
from torch import nn

from ndi_bias_correction.config import config


class BiasCorrectionNetwork(nn.Module):
    """Fully connected neural network for correcting NDI sensor bias.

    Architecture:
    - Input layer: All measurement features from database (raw position/rotation, markers, etc.)
    - Hidden layers: configurable number of layers with same number of neurons
    - Output layer: 6 targets (witness transform: Tx, Ty, Tz, Rz, Ry, Rx)
    - Activation: ReLU between hidden layers

    TODO: Input/output sizes need to match the actual column selection in dataset.py
    """

    def __init__(
        self,
        num_layers: int = None,
        neurons_per_layer: int = None,
        input_size: int = None,
        output_size: int = 6,
    ):
        """Initialize the network.

        Args:
            num_layers: Number of hidden layers (default: from config)
            neurons_per_layer: Number of neurons in each hidden layer (default: from config)
            input_size: Number of input features (determined from data if None)
            output_size: Number of output targets (default: 6 for witness transform)
        """
        super().__init__()

        self.num_layers = num_layers or config.num_layers
        self.neurons_per_layer = neurons_per_layer or config.neurons_per_layer
        self.input_size = input_size  # Will be set dynamically from dataset
        self.output_size = output_size

        # Build the network layers
        layers = []

        # Input layer
        layers.append(nn.Linear(input_size, self.neurons_per_layer))
        layers.append(nn.ReLU())

        # Hidden layers
        for _ in range(self.num_layers - 1):
            layers.append(nn.Linear(self.neurons_per_layer, self.neurons_per_layer))
            layers.append(nn.ReLU())

        # Output layer (no activation - regression task)
        layers.append(nn.Linear(self.neurons_per_layer, output_size))

        # Combine into sequential model
        self.network = nn.Sequential(*layers)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.

        Args:
            x: Input tensor of shape (batch_size, 6)

        Returns:
            Output tensor of shape (batch_size, 6)
        """
        return self.network(x)

    def get_architecture_summary(self) -> str:
        """Get a string summary of the network architecture.

        Returns:
            String describing the network architecture
        """
        summary = [
            "BiasCorrection Network Architecture:",
            f"  Input size: {self.input_size}",
            f"  Hidden layers: {self.num_layers}",
            f"  Neurons per layer: {self.neurons_per_layer}",
            f"  Output size: {self.output_size}",
            f"  Total parameters: {self.count_parameters():,}",
        ]
        return "\n".join(summary)

    def count_parameters(self) -> int:
        """Count the total number of trainable parameters.

        Returns:
            Number of trainable parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(
    num_layers: int = None, neurons_per_layer: int = None, device: str = None
) -> BiasCorrectionNetwork:
    """Create and initialize a BiasCorrectionNetwork model.

    Args:
        num_layers: Number of hidden layers (default: from config)
        neurons_per_layer: Number of neurons per layer (default: from config)
        device: Device to place model on - 'cpu' or 'cuda' (default: from config)

    Returns:
        Initialized BiasCorrectionNetwork model
    """
    device = device or config.device
    model = BiasCorrectionNetwork(num_layers, neurons_per_layer)
    model = model.to(device)

    print(model.get_architecture_summary())

    return model


def save_model(model: BiasCorrectionNetwork, filepath: str):
    """Save model weights to file.

    Args:
        model: Model to save
        filepath: Path to save the model
    """
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_layers": model.num_layers,
            "neurons_per_layer": model.neurons_per_layer,
            "input_size": model.input_size,
            "output_size": model.output_size,
        },
        filepath,
    )
    print(f"Model saved to {filepath}")


def load_model(filepath: str, device: str = None) -> BiasCorrectionNetwork:
    """Load model weights from file.

    Args:
        filepath: Path to the saved model
        device: Device to load model on - 'cpu' or 'cuda' (default: from config)

    Returns:
        Loaded BiasCorrectionNetwork model
    """
    device = device or config.device
    checkpoint = torch.load(filepath, map_location=device)

    model = BiasCorrectionNetwork(
        num_layers=checkpoint["num_layers"],
        neurons_per_layer=checkpoint["neurons_per_layer"],
        input_size=checkpoint["input_size"],
        output_size=checkpoint["output_size"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print(f"Model loaded from {filepath}")
    return model
