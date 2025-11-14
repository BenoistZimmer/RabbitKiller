"""Test stability of raw baseline across different validation splits."""
import torch
from ndi_bias_correction import config
from ndi_bias_correction.dataset import NDIDataset
from ndi_bias_correction.loss import RigidTransformConsistencyLoss
import numpy as np

print("Loading dataset...")
dataset = NDIDataset(
    database_path=config.config.database_path,
    device=config.config.device,
)
# Load data with filtering from config
dataset.load_data()

print(f"Total samples: {len(dataset)}")
print(f"Validation split: {config.config.validation_split}")

# Compute average T2 from all data
from ndi_bias_correction.geometrics import quaternion_average
avg_t2_trans = dataset.t2_measured[:, :3].mean(dim=0)
avg_t2_quat = quaternion_average(dataset.t2_measured[:, 3:7])

# Create loss function with average T2
criterion = RigidTransformConsistencyLoss(
    avg_t2_trans=avg_t2_trans,
    avg_t2_quat=avg_t2_quat,
)

num_trials = 100
raw_p95_values = []
raw_p50_values = []

print(f"\nRunning {num_trials} trials with different random splits...")

for trial in range(num_trials):
    if (trial + 1) % 100 == 0:
        print(f"  Trial {trial + 1}/{num_trials}...")
    
    # Create random split with different seed each time
    total_size = len(dataset)
    val_size = int(config.config.validation_split * total_size)
    train_size = total_size - val_size
    
    # Random permutation with this trial's seed
    generator = torch.Generator(device=dataset.device)
    generator.manual_seed(trial)
    indices = torch.randperm(total_size, device=dataset.device, generator=generator)
    
    val_indices = indices[train_size:]
    
    # Create validation loader
    val_dataset = torch.utils.data.Subset(dataset, val_indices.cpu().tolist())
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config.config.batch_size,
        shuffle=False,
        num_workers=0,
    )
    
    # Compute raw baseline
    all_raw_p95 = []
    all_raw_p50 = []
    
    with torch.no_grad():
        for inputs, t2_measured, targets in val_loader:
            # Zero correction - just use targets as-is
            corrected_pose = targets
            
            # Get metrics
            _, metrics = criterion(corrected_pose, t2_measured, targets)
            
            all_raw_p95.append(metrics.get('raw_p95', 0))
            all_raw_p50.append(metrics.get('raw_p50', 0))
    
    # Average across batches
    raw_p95_values.append(np.mean(all_raw_p95))
    raw_p50_values.append(np.mean(all_raw_p50))

# Convert to numpy for statistics
raw_p95_values = np.array(raw_p95_values)
raw_p50_values = np.array(raw_p50_values)

print("\n" + "="*70)
print("RAW BASELINE STABILITY TEST")
print("="*70)
print(f"Number of trials: {num_trials}")
print(f"Validation size per trial: {val_size} samples ({config.config.validation_split*100:.1f}%)")
print()
print("RAW P95 STATISTICS:")
print(f"  Mean:   {raw_p95_values.mean():.4f}mm")
print(f"  Std:    {raw_p95_values.std():.4f}mm")
print(f"  Min:    {raw_p95_values.min():.4f}mm")
print(f"  Max:    {raw_p95_values.max():.4f}mm")
print(f"  Range:  {raw_p95_values.max() - raw_p95_values.min():.4f}mm")
print()
print("RAW P50 STATISTICS:")
print(f"  Mean:   {raw_p50_values.mean():.4f}mm")
print(f"  Std:    {raw_p50_values.std():.4f}mm")
print(f"  Min:    {raw_p50_values.min():.4f}mm")
print(f"  Max:    {raw_p50_values.max():.4f}mm")
print(f"  Range:  {raw_p50_values.max() - raw_p50_values.min():.4f}mm")
print("="*70)

# Check if yesterday's 1.5mm and today's 1.095mm fall within the observed range
print("\nCONCLUSION:")
if raw_p95_values.min() <= 1.095 <= raw_p95_values.max():
    print(f"✓ Today's value (1.095mm) is within observed range [{raw_p95_values.min():.3f}, {raw_p95_values.max():.3f}]")
else:
    print(f"✗ Today's value (1.095mm) is OUTSIDE observed range [{raw_p95_values.min():.3f}, {raw_p95_values.max():.3f}]")

if raw_p95_values.min() <= 1.5 <= raw_p95_values.max():
    print(f"✓ Yesterday's value (~1.5mm) is within observed range [{raw_p95_values.min():.3f}, {raw_p95_values.max():.3f}]")
else:
    print(f"✗ Yesterday's value (~1.5mm) is OUTSIDE observed range [{raw_p95_values.min():.3f}, {raw_p95_values.max():.3f}]")

if raw_p95_values.std() > 0.1:
    print(f"\n⚠ WARNING: High variability (std={raw_p95_values.std():.4f}mm) - baseline is NOT stable!")
    print("   This would make training comparisons unreliable.")
else:
    print(f"\n✓ Acceptable variability (std={raw_p95_values.std():.4f}mm) - baseline is relatively stable.")
print("="*70)
