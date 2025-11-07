"""
Detailed profiling of training loop to identify slowdown.

Profiles each component of a single training step:
- Data batching time
- Forward pass time
- Loss computation time
- Backward pass time
- Optimizer step time
"""

import time
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from ndi_bias_correction.config import config
from ndi_bias_correction.dataset import NDIDataset
from ndi_bias_correction.model import BiasCorrectionNetwork
from ndi_bias_correction.loss import RigidTransformConsistencyLoss
from ndi_bias_correction.geometrics import quaternion_average


def profile_training_detailed():
    """Profile each component of training loop."""
    print("=" * 70)
    print("DETAILED TRAINING PROFILING")
    print("=" * 70)
    
    # Load data
    print("\n1. Loading dataset...")
    dataset = NDIDataset(device=config.device)
    train_dataset, val_dataset = dataset.split_train_validation(config.validation_split)
    
    # Move to GPU if using CUDA
    if config.device == "cuda":
        print("\n2. Moving data to GPU...")
        train_dataset.to_device(config.device)
    
    # Create DataLoader
    print("\n3. Creating DataLoader...")
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=0)
    
    # Create model
    print("\n4. Creating model...")
    input_size = train_dataset.inputs.shape[1]
    model = BiasCorrectionNetwork(input_size=input_size, output_size=7)
    model = model.to(config.device)
    
    # Setup training components
    print("\n5. Setting up training components...")
    all_t2 = train_dataset.t2_measured
    avg_t2_trans = all_t2[:, :3].mean(dim=0)
    avg_t2_quat = quaternion_average(all_t2[:, 3:7])
    criterion = RigidTransformConsistencyLoss(avg_t2_trans=avg_t2_trans, avg_t2_quat=avg_t2_quat)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    scaler = torch.amp.GradScaler('cuda', enabled=config.use_mixed_precision)
    correction_scale = train_dataset.correction_scale.to(config.device)
    
    # Profile first 5 batches in detail
    print("\n6. Profiling training batches (detailed timing)...")
    print("=" * 70)
    
    model.train()
    batch_times = []
    
    for batch_idx, (inputs, t2_measured, targets) in enumerate(train_loader):
        if batch_idx >= 5:
            break
        
        print(f"\nBatch {batch_idx + 1}:")
        t_batch_start = time.time()
        
        # Check data properties
        print(f"  Data device: {inputs.device}")
        print(f"  Data contiguous: inputs={inputs.is_contiguous()}, t2={t2_measured.is_contiguous()}, targets={targets.is_contiguous()}")
        print(f"  Batch shape: {inputs.shape}")
        
        # Time: Zero gradients
        t1 = time.time()
        optimizer.zero_grad()
        t2 = time.time()
        print(f"  Zero gradients: {(t2-t1)*1000:.2f}ms")
        
        # Time: Forward pass
        t1 = time.time()
        with torch.amp.autocast(device_type='cuda', enabled=config.use_mixed_precision):
            correction = model(inputs)
            correction_physical = correction * correction_scale
            corrected_pose = targets + correction_physical
            
            # Renormalize quaternion
            trans_part = corrected_pose[:, :3]
            quat_part = corrected_pose[:, 3:7]
            quat_norm = torch.norm(quat_part, dim=1, keepdim=True)
            quat_normalized = quat_part / quat_norm
            corrected_pose = torch.cat([trans_part, quat_normalized], dim=1)
        t2 = time.time()
        print(f"  Forward pass: {(t2-t1)*1000:.2f}ms")
        
        # Time: Loss computation
        t1 = time.time()
        with torch.amp.autocast(device_type='cuda', enabled=config.use_mixed_precision):
            loss_result = criterion(corrected_pose, t2_measured, targets)
            if isinstance(loss_result, tuple):
                loss, _ = loss_result
            else:
                loss = loss_result
        t2 = time.time()
        print(f"  Loss computation: {(t2-t1)*1000:.2f}ms")
        
        # Time: Backward pass
        t1 = time.time()
        scaler.scale(loss).backward()
        t2 = time.time()
        print(f"  Backward pass: {(t2-t1)*1000:.2f}ms")
        
        # Time: Gradient clipping
        t1 = time.time()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.gradient_clip_max_norm)
        t2 = time.time()
        print(f"  Gradient clipping: {(t2-t1)*1000:.2f}ms")
        
        # Time: Optimizer step
        t1 = time.time()
        scaler.step(optimizer)
        scaler.update()
        t2 = time.time()
        print(f"  Optimizer step: {(t2-t1)*1000:.2f}ms")
        
        t_batch_end = time.time()
        batch_time = (t_batch_end - t_batch_start) * 1000
        batch_times.append(batch_time)
        print(f"  TOTAL BATCH TIME: {batch_time:.2f}ms")
    
    avg_batch_time = sum(batch_times) / len(batch_times)
    print("\n" + "=" * 70)
    print(f"Average batch time: {avg_batch_time:.2f}ms")
    print(f"Estimated epoch time: {(avg_batch_time / 1000) * len(train_loader):.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    profile_training_detailed()
