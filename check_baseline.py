"""Quick script to check raw baseline without training."""
import torch
from ndi_bias_correction import config
from ndi_bias_correction.dataset import NDIDataset

print("Loading dataset...")
dataset = NDIDataset(
    config.config.database_path,
    noise_filter_window_size=config.config.noise_filter_window_size if config.config.enable_noise_filter else 0,
    device=config.config.device,
)

# Get validation split
total_size = len(dataset)
val_size = int(config.config.validation_split * total_size)
train_size = total_size - val_size
_, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

print(f"\nValidation set size: {len(val_dataset)} samples")

# Compute raw baseline on validation set
from ndi_bias_correction.loss import RigidTransformConsistencyLoss
criterion = RigidTransformConsistencyLoss(config.config)

val_loader = torch.utils.data.DataLoader(
    val_dataset,
    batch_size=config.config.batch_size,
    shuffle=False,
    num_workers=0,
)

print("\nComputing raw baseline (no corrections)...")
all_raw_distances = []

with torch.no_grad():
    for inputs, t2_measured, targets in val_loader:
        # Use targets as-is (zero correction)
        corrected_pose = targets
        
        # Call loss to get metrics (including raw_p95)
        _, metrics = criterion(corrected_pose, t2_measured, targets)
        
        # We need to extract raw distances directly
        # Let me compute it here
        import ndi_bias_correction.geometrics as geo
        
        # Extract T1 components (raw uncorrected)
        t1_trans = targets[:, :3]
        t1_quat = targets[:, 3:7]
        
        # Extract T2 components
        t2_trans = t2_measured[:, :3]
        t2_quat = t2_measured[:, 3:7]
        
        # Compute witness point after T2_avg transform
        p_local = torch.tensor([[0.0, 0.0, 0.0]], device=targets.device)
        p_after_t2_avg = geo.transform_point_quat(p_local, dataset.t2_avg[:3], dataset.t2_avg[3:7])
        
        # Transform witness through T1 (raw) to get position in global frame
        p_raw_avg = geo.transform_point_quat(p_after_t2_avg, t1_trans, t1_quat)
        
        # Expected position using measured T2
        p_after_t2_meas = geo.transform_point_quat(p_local, t2_trans, t2_quat)
        p2 = geo.transform_point_quat(p_after_t2_meas, t1_trans, t1_quat)
        
        # Deviation (raw baseline error)
        raw_distances = torch.norm(p_raw_avg - p2, dim=1)
        all_raw_distances.append(raw_distances.cpu())

# Combine all batches
all_raw_distances = torch.cat(all_raw_distances)

# Compute percentiles
percentiles = [50, 95, 99]
raw_percentiles = torch.quantile(all_raw_distances, torch.tensor([p/100.0 for p in percentiles]))

print("\n" + "="*70)
print("RAW BASELINE (validation set, zero correction):")
print("="*70)
for i, p in enumerate(percentiles):
    print(f"  p{p:2d}: {raw_percentiles[i].item():.3f}mm")
print(f"  Mean: {all_raw_distances.mean().item():.3f}mm")
print(f"  Std:  {all_raw_distances.std().item():.3f}mm")
print("="*70)
