"""
Profile training with PyTorch profiler to generate flame graph.

Generates trace file viewable in Chrome (chrome://tracing) or TensorBoard.
"""

import torch
from torch.profiler import profile, record_function, ProfilerActivity
from ndi_bias_correction.dataset import NDIDataset
from ndi_bias_correction.model import BiasCorrectionNetwork
from ndi_bias_correction.loss import RigidTransformConsistencyLoss
from ndi_bias_correction.config import config
from torch.utils.data import DataLoader

print("Loading dataset...")
dataset = NDIDataset(config.database_path)
dataset.load_data()

# Split dataset
train_dataset, val_dataset = dataset.split_train_validation(validation_split=0.2)

# Move to GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
train_dataset.to_device(device)

# Create model
model = BiasCorrectionNetwork(
    input_size=train_dataset.inputs.shape[1],
    output_size=7
).to(device)

criterion = RigidTransformConsistencyLoss().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
scaler = torch.amp.GradScaler('cuda', enabled=False)

# Create DataLoader (num_workers=0 for CUDA compatibility)
train_loader = DataLoader(
    train_dataset, 
    batch_size=config.batch_size, 
    shuffle=True,
    num_workers=0,  # Must be 0 when data is on GPU
    pin_memory=False
)

# Get t2_lookup
t2_lookup = train_dataset.t2_lookup
sorted_exp_names = sorted(t2_lookup.keys())
t2_list = [t2_lookup[name] for name in sorted_exp_names]
t2_tensor = torch.stack(t2_list)

correction_scale = train_dataset.correction_scale

print(f"\nProfiling training for 10 batches...")
print(f"Results will be saved to: ./trace.json")
print(f"View in Chrome at chrome://tracing or with TensorBoard")

# Profile training
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
    with_stack=True,
    on_trace_ready=torch.profiler.tensorboard_trace_handler('./profile_logs')
) as prof:
    model.train()
    
    for batch_idx, (inputs, t2_measured, targets, exp_indices) in enumerate(train_loader):
        if batch_idx >= 10:  # Profile first 10 batches
            break
            
        with record_function("batch_processing"):
            optimizer.zero_grad()
            
            with record_function("t2_lookup"):
                batch_t2_avg = t2_tensor[exp_indices]
            
            with record_function("forward_pass"):
                correction = model(inputs)
                correction_physical = correction * correction_scale
                
                target_trans = targets[:, :3]
                target_quat = targets[:, 3:7]
                correction_trans = correction_physical[:, :3]
                correction_quat = correction_physical[:, 3:7]
                
                corrected_trans = target_trans + correction_trans
                
                from ndi_bias_correction.geometrics import quaternion_multiply
                corrected_quat = quaternion_multiply(target_quat, correction_quat)
                
                corrected_pose = torch.cat([corrected_trans, corrected_quat], dim=1)
            
            with record_function("loss_computation"):
                loss_result = criterion(corrected_pose, t2_measured, targets, batch_t2_avg)
                if isinstance(loss_result, tuple):
                    loss, metrics = loss_result
                else:
                    loss = loss_result
            
            with record_function("backward_pass"):
                scaler.scale(loss).backward()
            
            with record_function("optimizer_step"):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_max_norm)
                scaler.step(optimizer)
                scaler.update()
        
        prof.step()  # Signal profiler to advance to next iteration

print("\n" + "="*70)
print("Profiling complete!")
print("="*70)
print("\nView results:")
print("  1. TensorBoard: tensorboard --logdir=./profile_logs")
print("  2. Chrome trace: Open ./profile_logs/<timestamp>/trace.json in chrome://tracing")
print("\nKey metrics from profiler:")
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
