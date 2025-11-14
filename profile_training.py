"""Quick profiling to find training bottleneck."""

import time
import torch
from ndi_bias_correction.dataset import NDIDataset
from ndi_bias_correction.config import config

print("Loading dataset...")
start = time.time()
dataset = NDIDataset(config.database_path)
dataset.load_data()
print(f"Data loading took: {time.time() - start:.2f}s")

print(f"\nDataset info:")
print(f"  Samples: {len(dataset)}")
print(f"  Input shape: {dataset.inputs.shape}")
print(f"  Targets shape: {dataset.targets.shape}")
print(f"  T2 shape: {dataset.t2_measured.shape}")

# Create DataLoader
from torch.utils.data import DataLoader
print("\nCreating DataLoader...")
start = time.time()
train_loader = DataLoader(dataset, batch_size=2048, shuffle=True, num_workers=0)
print(f"DataLoader creation took: {time.time() - start:.2f}s")

# Time one epoch
print("\nTiming one iteration through data...")
start = time.time()
for i, (inputs, t2_measured, targets, exp_indices) in enumerate(train_loader):
    if i == 0:
        print(f"  First batch shapes: inputs={inputs.shape}, t2={t2_measured.shape}, targets={targets.shape}, exp_idx={exp_indices.shape}")
    if i >= 10:
        break
elapsed = time.time() - start
print(f"10 batches took: {elapsed:.2f}s ({elapsed/10:.3f}s per batch)")

# Estimate full epoch time
batches_per_epoch = len(train_loader)
estimated_epoch_time = (elapsed / 10) * batches_per_epoch
print(f"\nEstimated full epoch time: {estimated_epoch_time:.1f}s ({estimated_epoch_time/60:.1f}min)")
