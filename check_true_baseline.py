"""Compute true baseline p95 across entire validation set in one shot."""
import torch
from ndi_bias_correction import config
from ndi_bias_correction.dataset import NDIDataset
from ndi_bias_correction.geometrics import quaternion_average, transform_point_quat

print("Loading dataset...")
dataset = NDIDataset(
    database_path=config.config.database_path,
    device=config.config.device,
)
dataset.load_data()

print(f"Total samples: {len(dataset)}")

# Compute average T2
avg_t2_trans = dataset.t2_measured[:, :3].mean(dim=0)
avg_t2_quat = quaternion_average(dataset.t2_measured[:, 3:7])

print(f"Average T2 translation: {avg_t2_trans}")
print(f"Average T2 quaternion: {avg_t2_quat}")

# Split into train/val
total_size = len(dataset)
val_size = int(config.config.validation_split * total_size)
train_size = total_size - val_size

# Use default split (no fixed seed)
indices = torch.randperm(total_size, device=dataset.device)
val_indices = indices[train_size:]

print(f"Validation samples: {val_size}")

# Get validation data
val_inputs = dataset.inputs[val_indices]
val_t2 = dataset.t2_measured[val_indices]
val_targets = dataset.targets[val_indices]

print(f"Val inputs shape: {val_inputs.shape}")
print(f"Val T2 shape: {val_t2.shape}")
print(f"Val targets shape: {val_targets.shape}")

# Compute raw baseline across ALL validation samples at once
batch_size = val_t2.shape[0]
witness_local = torch.zeros(batch_size, 3, device=val_t2.device)

# Expand average T2
t2_avg_trans = avg_t2_trans.unsqueeze(0).expand(batch_size, -1)
t2_avg_quat = avg_t2_quat.unsqueeze(0).expand(batch_size, -1)

# Extract components
t2_meas_trans = val_t2[:, :3]
t2_meas_quat = val_t2[:, 3:]
t1_raw_trans = val_targets[:, :3]
t1_raw_quat = val_targets[:, 3:]

print("\nComputing baseline distances...")

# Corrected path (using average T2)
p_after_t2_avg = transform_point_quat(witness_local, t2_avg_trans, t2_avg_quat)
p_raw_avg = transform_point_quat(p_after_t2_avg, t1_raw_trans, t1_raw_quat)

# Measured path (using measured T2)
p_after_t2_meas = transform_point_quat(witness_local, t2_meas_trans, t2_meas_quat)
p2 = transform_point_quat(p_after_t2_meas, t1_raw_trans, t1_raw_quat)

# Raw baseline distances
raw_distances = torch.norm(p_raw_avg - p2, dim=1)

print(f"Raw distances shape: {raw_distances.shape}")
print(f"Raw distances device: {raw_distances.device}")

# Compute percentiles
percentiles = torch.tensor([0.50, 0.95, 0.99], device=raw_distances.device)
raw_percentiles = torch.quantile(raw_distances, percentiles)

print("\n" + "="*70)
print("TRUE BASELINE (entire validation set computed at once)")
print("="*70)
print(f"Mean:  {raw_distances.mean().item():.4f}mm")
print(f"P50:   {raw_percentiles[0].item():.4f}mm")
print(f"P95:   {raw_percentiles[1].item():.4f}mm")
print(f"P99:   {raw_percentiles[2].item():.4f}mm")
print(f"Max:   {raw_distances.max().item():.4f}mm")
print("="*70)
