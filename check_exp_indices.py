"""Check if exp_indices are correct."""
import torch
from ndi_bias_correction.dataset import NDIDataset
from ndi_bias_correction.config import config
from torch.utils.data import DataLoader

dataset = NDIDataset(config.database_path)
dataset.load_data()

print(f"Number of experiments: {len(dataset.t2_lookup)}")
print(f"Experiment names: {sorted(dataset.t2_lookup.keys())[:5]}...")
print(f"\nExperiment indices stats:")
print(f"  Min: {dataset.experiment_indices.min().item()}")
print(f"  Max: {dataset.experiment_indices.max().item()}")
print(f"  Unique: {len(torch.unique(dataset.experiment_indices))}")

# Check first batch
train_loader = DataLoader(dataset, batch_size=2048, shuffle=False)
for inputs, t2_measured, targets, exp_indices in train_loader:
    print(f"\nFirst batch exp_indices:")
    print(f"  Shape: {exp_indices.shape}")
    print(f"  Min: {exp_indices.min().item()}, Max: {exp_indices.max().item()}")
    print(f"  First 10: {exp_indices[:10]}")
    print(f"  Unique in batch: {len(torch.unique(exp_indices))}")
    break
