"""
Profiling script to identify bottlenecks in training pipeline.

Measures time spent in:
1. Data loading from database
2. Preprocessing (noise filter, face expansion)
3. Model initialization
4. Training loop (per epoch)
"""

import time
from pathlib import Path

import torch

from ndi_bias_correction.config import config
from ndi_bias_correction.dataset import NDIDataset
from ndi_bias_correction.model import BiasCorrectionNetwork

def profile_data_loading():
    """Profile data loading and preprocessing."""
    print("=" * 70)
    print("PROFILING: Data Loading & Preprocessing")
    print("=" * 70)
    
    # Start timing
    t_start = time.time()
    
    # Load dataset
    print("\n1. Creating dataset object...")
    t1 = time.time()
    dataset = NDIDataset(device=config.device)
    t2 = time.time()
    print(f"   Time: {t2-t1:.2f}s")
    
    # Load data (includes database read, filtering, preprocessing)
    print("\n2. Loading data (database + preprocessing)...")
    t1 = time.time()
    dataset.load_data()
    t2 = time.time()
    print(f"   Time: {t2-t1:.2f}s")
    
    # Split dataset
    print("\n3. Splitting train/validation...")
    t1 = time.time()
    train_dataset, val_dataset = dataset.split_train_validation(config.validation_split)
    t2 = time.time()
    print(f"   Time: {t2-t1:.2f}s")
    
    t_end = time.time()
    print(f"\n📊 TOTAL DATA LOADING: {t_end-t_start:.2f}s")
    print(f"   Samples: {len(dataset.inputs):,}")
    print(f"   Input features: {dataset.inputs.shape[1]}")
    
    return train_dataset, val_dataset

def profile_model_init(input_size):
    """Profile model initialization."""
    print("\n" + "=" * 70)
    print("PROFILING: Model Initialization")
    print("=" * 70)
    
    t1 = time.time()
    model = BiasCorrectionNetwork(input_size=input_size, output_size=7)
    model = model.to(config.device)
    t2 = time.time()
    
    print(f"\n📊 MODEL INIT TIME: {t2-t1:.2f}s")
    print(f"   Parameters: {model.count_parameters():,}")
    
    return model

def profile_training_epoch(model, train_loader, val_loader):
    """Profile one training epoch."""
    print("\n" + "=" * 70)
    print("PROFILING: Training Epoch (single epoch)")
    print("=" * 70)
    
    from torch import optim
    from torch.utils.data import DataLoader
    from ndi_bias_correction.loss import RigidTransformConsistencyLoss
    from ndi_bias_correction.geometrics import quaternion_average
    
    # Setup (minimal)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    scaler = torch.amp.GradScaler('cuda', enabled=config.use_mixed_precision)
    
    # Compute T2 average
    print("\n1. Computing T2 average...")
    t1 = time.time()
    all_t2 = torch.cat([train_loader.dataset.t2_measured, val_loader.dataset.t2_measured], dim=0)
    avg_t2_trans = all_t2[:, :3].mean(dim=0)
    avg_t2_quat = quaternion_average(all_t2[:, 3:7])
    t2 = time.time()
    print(f"   Time: {t2-t1:.2f}s")
    
    criterion = RigidTransformConsistencyLoss(avg_t2_trans=avg_t2_trans, avg_t2_quat=avg_t2_quat)
    correction_scale = train_loader.dataset.correction_scale.to(config.device)
    
    # Profile training
    print("\n2. Training one epoch...")
    model.train()
    t_start = time.time()
    t_batch_total = 0
    num_batches = 0
    
    for batch_idx, (inputs, t2_measured, targets) in enumerate(train_loader):
        t_batch_start = time.time()
        
        # Data already on correct device
        
        optimizer.zero_grad()
        
        with torch.amp.autocast(device_type='cuda', enabled=config.use_mixed_precision):
            correction = model(inputs)
            correction_physical = correction * correction_scale
            corrected_pose = targets + correction_physical
            
            trans_part = corrected_pose[:, :3]
            quat_part = corrected_pose[:, 3:7]
            quat_norm = torch.norm(quat_part, dim=1, keepdim=True)
            quat_normalized = quat_part / quat_norm
            corrected_pose = torch.cat([trans_part, quat_normalized], dim=1)
            
            loss_result = criterion(corrected_pose, t2_measured, targets)
            if isinstance(loss_result, tuple):
                loss, _ = loss_result
            else:
                loss = loss_result
        
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.gradient_clip_max_norm)
        scaler.step(optimizer)
        scaler.update()
        
        t_batch_end = time.time()
        t_batch_total += (t_batch_end - t_batch_start)
        num_batches += 1
        
        # Only profile first 10 batches for speed
        if batch_idx >= 9:
            break
    
    t_end = time.time()
    avg_batch_time = t_batch_total / num_batches
    batches_per_epoch = len(train_loader)
    estimated_epoch_time = avg_batch_time * batches_per_epoch
    
    print(f"\n📊 TRAINING PROFILE:")
    print(f"   Batches profiled: {num_batches}")
    print(f"   Avg time per batch: {avg_batch_time*1000:.1f}ms")
    print(f"   Total batches per epoch: {batches_per_epoch}")
    print(f"   ⏱️  ESTIMATED EPOCH TIME: {estimated_epoch_time:.1f}s ({estimated_epoch_time/60:.1f}min)")
    
    # Profile validation
    print("\n3. Validation...")
    model.eval()
    t1 = time.time()
    val_batches = 0
    
    with torch.no_grad():
        for batch_idx, (inputs, t2_measured, targets) in enumerate(val_loader):
            # Data already on correct device
            
            correction = model(inputs)
            correction_physical = correction * correction_scale
            corrected_pose = targets + correction_physical
            
            trans_part = corrected_pose[:, :3]
            quat_part = corrected_pose[:, 3:7]
            quat_norm = torch.norm(quat_part, dim=1, keepdim=True)
            quat_normalized = quat_part / quat_norm
            corrected_pose = torch.cat([trans_part, quat_normalized], dim=1)
            
            loss_result = criterion(corrected_pose, t2_measured, targets)
            val_batches += 1
            
            # Only profile first 5 batches
            if batch_idx >= 4:
                break
    
    t2 = time.time()
    avg_val_batch_time = (t2-t1) / val_batches
    val_batches_total = len(val_loader)
    estimated_val_time = avg_val_batch_time * val_batches_total
    
    print(f"   Avg time per val batch: {avg_val_batch_time*1000:.1f}ms")
    print(f"   ⏱️  ESTIMATED VAL TIME: {estimated_val_time:.1f}s")
    print(f"   ⏱️  TOTAL EPOCH TIME (train+val): {estimated_epoch_time+estimated_val_time:.1f}s ({(estimated_epoch_time+estimated_val_time)/60:.1f}min)")

def main():
    """Run profiling."""
    print("🔍 NDI Bias Correction - Performance Profiling")
    print(f"Device: {config.device}")
    print(f"Batch size: {config.batch_size}")
    print(f"Noise filter enabled: {config.enable_noise_filter}")
    if config.enable_noise_filter:
        print(f"  Window size: {config.noise_filter_window_size}")
        print(f"  Filter workers: {config.num_filter_workers}")
    print()
    
    # Profile data loading
    train_dataset, val_dataset = profile_data_loading()
    
    # Move data to GPU after preprocessing (if using CUDA)
    if config.device == "cuda":
        print("\n" + "=" * 70)
        print("Moving data to GPU...")
        print("=" * 70)
        train_dataset.to_device(config.device)
        val_dataset.to_device(config.device)
    
    # Profile model init
    input_size = train_dataset.inputs.shape[1]
    model = profile_model_init(input_size)
    
    # Create data loaders
    print("\n" + "=" * 70)
    print("Creating DataLoaders...")
    print("=" * 70)
    from torch.utils.data import DataLoader
    
    t1 = time.time()
    print(f"   Data already on {config.device}, using num_workers=0")
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.batch_size, 
        shuffle=True, 
        num_workers=0,
        pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.batch_size, 
        shuffle=False, 
        num_workers=0,
        pin_memory=False
    )
    t2 = time.time()
    print(f"   Time: {t2-t1:.2f}s")
    
    # Profile training epoch
    profile_training_epoch(model, train_loader, val_loader)
    
    print("\n" + "=" * 70)
    print("✅ PROFILING COMPLETE")
    print("=" * 70)
    print("\n💡 KEY FINDINGS:")
    print("   - Startup time = Data loading + Model init")
    print("   - Training time per epoch shown above")
    print("   - Look for bottlenecks > 30s that could benefit from parallelization")

if __name__ == "__main__":
    main()
