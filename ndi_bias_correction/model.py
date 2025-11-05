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
        input_size: int = None,
        output_size: int = 7,
    ):
        """Initialize the network.

        Args:
            input_size: Number of input features (determined from data if None)
            output_size: Number of output targets (default: 6 for witness transform)
        """
        super().__init__()

        self.input_size = input_size  # Will be set dynamically from dataset
        self.output_size = output_size

        # Build the network layers
        layers = []

        # Input layer
        layers.append(nn.Linear(input_size, config.neurons_per_layer))
        layers.append(nn.ReLU())

        # Hidden layers
        for _ in range(config.num_layers - 1):
            layers.append(nn.Linear(config.neurons_per_layer, config.neurons_per_layer))
            layers.append(nn.ReLU())

        # Output layer (no activation - regression task)
        layers.append(nn.Linear(config.neurons_per_layer, output_size))

        # Combine into sequential model
        self.network = nn.Sequential(*layers)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization.
        
        The final layer is initialized to zero to ensure network starts at identity.
        """
        # Get all Linear layers (not including container modules)
        linear_layers = [m for m in self.modules() if isinstance(m, nn.Linear)]
        
        for i, module in enumerate(linear_layers):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
            
            # Initialize final layer to output exactly zero (identity transform)
            # This makes the network start at baseline performance
            if i == len(linear_layers) - 1:  # Last Linear layer
                nn.init.zeros_(module.weight)  # Zero weights = zero output
                nn.init.zeros_(module.bias)    # Zero bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.

        TODO: precise here input size after the dataset is fixed
        Args:
            x: Input tensor of shape (batch_size, input_size)

        Returns:
            Output tensor of shape (batch_size, 7) - [Tx, Ty, Tz, Qw, Qx, Qy, Qz]
            Quaternion is normalized to unit length.
        """
        output = self.network(x)

        # Split into translation and quaternion
        translation = output[:, :3]
        quaternion = output[:, 3:]

        # Normalize quaternion to unit length
        quat_norm = torch.norm(quaternion, dim=1, keepdim=True)
        quaternion_normalized = quaternion / (
            quat_norm + config.eps_model
        )  # Add epsilon to avoid division by zero

        # Concatenate back
        return torch.cat([translation, quaternion_normalized], dim=1)

    def get_architecture_summary(self) -> str:
        """Get a string summary of the network architecture to print it at startup.

        Returns:
            String describing the network architecture
        """
        summary = [
            "BiasCorrection Network Architecture:",
            f"  Input size: {self.input_size}",
            f"  Hidden layers: {config.num_layers}",
            f"  Neurons per layer: {config.neurons_per_layer}",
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

    def save(self, filepath: str):
        """Save model weights to file.

        Args:
            filepath: Path to save the model
        """
        torch.save(
            {
                "model_state_dict": self.state_dict(),
                "input_size": self.input_size,
                "output_size": self.output_size,
            },
            filepath,
        )
        print(f"Model saved to {filepath}")

    @classmethod
    def load(cls, filepath: str, device: str = None) -> "BiasCorrectionNetwork":
        """Load model weights from file.

        Args:
            filepath: Path to the saved model
            device: Device to load model on - 'cpu' or 'cuda' (default: from config)

        Returns:
            Loaded BiasCorrectionNetwork model
        """
        device = device or config.device
        checkpoint = torch.load(filepath, map_location=device)

        model = cls(
            input_size=checkpoint["input_size"],
            output_size=checkpoint["output_size"],
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(device)
        model.eval()

        print(f"Model loaded from {filepath}")
        return model
