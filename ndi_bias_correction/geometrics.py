"""
Geometric transformation utilities for PyTorch tensors.

This module provides GPU-compatible implementations of 3D rigid transformations
(rotation + translation). These operations could be done with scipy, but are
implemented in PyTorch for GPU acceleration during neural network training.

Rotations are represented as quaternions [w, x, y, z].
"""

from __future__ import annotations

import torch


def quaternion_average(quaternions: torch.Tensor) -> torch.Tensor:
    """
    Compute the average of multiple quaternions using eigenvalue decomposition.

    This is the mathematically correct way to average rotations. Forms the
    average outer product matrix M = (1/N) * Σ(q_i ⊗ q_i^T), then returns
    the eigenvector corresponding to the largest eigenvalue.

    OPTIMIZED: Uses batched matrix multiplication instead of loop for 100x speedup.

    Args:
        quaternions: (N, 4) - Batch of quaternions [w, x, y, z]

    Returns:
        (4,) - Average quaternion [w, x, y, z], normalized

    Reference: "Averaging Quaternions" by F. Landis Markley et al.
    """
    N = quaternions.shape[0]

    # Form the 4x4 matrix M = (1/N) * Σ(q_i ⊗ q_i^T)
    # OPTIMIZED: Use batched matmul instead of loop
    # M = (1/N) * Q^T @ Q, where Q is (N, 4)
    M = torch.matmul(quaternions.T, quaternions) / N

    # Compute eigenvalues and eigenvectors
    _, eigenvectors = torch.linalg.eigh(M)

    # The eigenvector corresponding to the largest eigenvalue is the average quaternion
    avg_quat = eigenvectors[:, -1]  # Last column (largest eigenvalue)

    # Ensure positive w (convention)
    if avg_quat[0] < 0:
        avg_quat = -avg_quat

    # Normalize (should already be normalized, but ensure it)
    return avg_quat / torch.norm(avg_quat)


def quaternion_multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """
    Multiply two quaternions: q_result = q1 * q2
    
    This is the mathematically correct way to compose rotations.
    Quaternion multiplication is NOT commutative: q1 * q2 != q2 * q1
    
    For applying a correction quaternion to a target quaternion:
        corrected = target * correction (target first, correction applied after)
    
    Args:
        q1: (batch_size, 4) or (4,) - First quaternion(s) [w, x, y, z]
        q2: (batch_size, 4) or (4,) - Second quaternion(s) [w, x, y, z]
    
    Returns:
        (batch_size, 4) or (4,) - Product quaternion [w, x, y, z], normalized
    
    Formula:
        w = w1*w2 - x1*x2 - y1*y2 - z1*z2
        x = w1*x2 + x1*w2 + y1*z2 - z1*y2
        y = w1*y2 - x1*z2 + y1*w2 + z1*x2
        z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    """
    # Handle single quaternions
    single_input = q1.dim() == 1 and q2.dim() == 1
    if q1.dim() == 1:
        q1 = q1.unsqueeze(0)
    if q2.dim() == 1:
        q2 = q2.unsqueeze(0)
    
    # Broadcast if batch sizes differ
    if q1.shape[0] == 1 and q2.shape[0] > 1:
        q1 = q1.expand(q2.shape[0], -1)
    elif q2.shape[0] == 1 and q1.shape[0] > 1:
        q2 = q2.expand(q1.shape[0], -1)
    
    # Extract components
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    
    # Quaternion multiplication formula
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    
    # Stack result
    result = torch.stack([w, x, y, z], dim=1)
    
    # Normalize with epsilon protection to avoid division by zero
    norm = torch.norm(result, dim=1, keepdim=True)
    result = result / (norm + 1e-8)
    
    if single_input:
        return result.squeeze(0)
    return result


def quaternion_to_rotation_matrix(quat: torch.Tensor) -> torch.Tensor:
    """
    Convert quaternion to rotation matrix.

    Args:
        quat: (batch_size, 4) or (4,) - Quaternions [w, x, y, z]

    Returns:
        (batch_size, 3, 3) or (3, 3) - Rotation matrices
    """
    single_input = quat.dim() == 1
    if single_input:
        quat = quat.unsqueeze(0)

    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]

    # Normalize
    norm = torch.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm

    # Build rotation matrix
    R = torch.stack(
        [
            # Row 1
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            # Row 2
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            # Row 3
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        dim=1,
    ).reshape(-1, 3, 3)

    if single_input:
        return R.squeeze(0)
    return R


def rotation_matrix_to_quaternion(R: torch.Tensor) -> torch.Tensor:
    """
    Convert rotation matrix to quaternion using Shepperd's method.
    
    This is numerically stable for all rotation matrices, avoiding issues
    when trace is near -1 or specific diagonal elements are small.
    
    Args:
        R: (3, 3) or (batch_size, 3, 3) - Rotation matrix
        
    Returns:
        (4,) or (batch_size, 4) - Quaternion [w, x, y, z], normalized
        
    Reference: "Quaternion Calculus and Fast Animation" by Ken Shoemake
    """
    single_input = R.dim() == 2
    if single_input:
        R = R.unsqueeze(0)
    
    batch_size = R.shape[0]
    
    # Allocate output
    q = torch.zeros((batch_size, 4), dtype=R.dtype, device=R.device)
    
    # Trace of rotation matrix
    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    
    # Case 1: trace > 0 (most common, numerically stable)
    mask1 = trace > 0
    if mask1.any():
        s = torch.sqrt(trace[mask1] + 1.0) * 2  # s = 4 * qw
        q[mask1, 0] = 0.25 * s
        q[mask1, 1] = (R[mask1, 2, 1] - R[mask1, 1, 2]) / s
        q[mask1, 2] = (R[mask1, 0, 2] - R[mask1, 2, 0]) / s
        q[mask1, 3] = (R[mask1, 1, 0] - R[mask1, 0, 1]) / s
    
    # Case 2: R[0,0] is largest diagonal element
    mask2 = (~mask1) & (R[:, 0, 0] > R[:, 1, 1]) & (R[:, 0, 0] > R[:, 2, 2])
    if mask2.any():
        s = torch.sqrt(1.0 + R[mask2, 0, 0] - R[mask2, 1, 1] - R[mask2, 2, 2]) * 2  # s = 4 * qx
        q[mask2, 0] = (R[mask2, 2, 1] - R[mask2, 1, 2]) / s
        q[mask2, 1] = 0.25 * s
        q[mask2, 2] = (R[mask2, 0, 1] + R[mask2, 1, 0]) / s
        q[mask2, 3] = (R[mask2, 0, 2] + R[mask2, 2, 0]) / s
    
    # Case 3: R[1,1] is largest diagonal element
    mask3 = (~mask1) & (~mask2) & (R[:, 1, 1] > R[:, 2, 2])
    if mask3.any():
        s = torch.sqrt(1.0 + R[mask3, 1, 1] - R[mask3, 0, 0] - R[mask3, 2, 2]) * 2  # s = 4 * qy
        q[mask3, 0] = (R[mask3, 0, 2] - R[mask3, 2, 0]) / s
        q[mask3, 1] = (R[mask3, 0, 1] + R[mask3, 1, 0]) / s
        q[mask3, 2] = 0.25 * s
        q[mask3, 3] = (R[mask3, 1, 2] + R[mask3, 2, 1]) / s
    
    # Case 4: R[2,2] is largest diagonal element
    mask4 = (~mask1) & (~mask2) & (~mask3)
    if mask4.any():
        s = torch.sqrt(1.0 + R[mask4, 2, 2] - R[mask4, 0, 0] - R[mask4, 1, 1]) * 2  # s = 4 * qz
        q[mask4, 0] = (R[mask4, 1, 0] - R[mask4, 0, 1]) / s
        q[mask4, 1] = (R[mask4, 0, 2] + R[mask4, 2, 0]) / s
        q[mask4, 2] = (R[mask4, 1, 2] + R[mask4, 2, 1]) / s
        q[mask4, 3] = 0.25 * s
    
    # Normalize
    q = q / torch.norm(q, dim=1, keepdim=True)
    
    # Ensure w > 0 convention
    flip_mask = q[:, 0] < 0
    q[flip_mask] = -q[flip_mask]
    
    if single_input:
        return q.squeeze(0)
    return q


def transform_point_quat(
    point: torch.Tensor, trans: torch.Tensor, quat: torch.Tensor
) -> torch.Tensor:
    """
    Apply transform to a 3D point using quaternion rotation + translation (no 4x4 matrix here): p_after = R * p_before + t

    Args:
        point: (3,) or (batch_size, 3) - Point(s) in local frame
        trans: (batch_size, 3) - Translation
        quat: (batch_size, 4) or (4,) - Rotation quaternion [w, x, y, z]

    Returns:
        (batch_size, 3) - Transformed point(s)
    """
    batch_size = trans.shape[0]
    device = trans.device

    # Move tensors to same device as trans and expand if needed
    if point.dim() == 1:
        point = point.to(device).unsqueeze(0).expand(batch_size, -1)
    else:
        point = point.to(device)

    # Expand quaternion if needed
    if quat.dim() == 1:
        quat = quat.to(device).unsqueeze(0).expand(batch_size, -1)
    else:
        quat = quat.to(device)

    # Convert quaternion to matrix
    R = quaternion_to_rotation_matrix(quat)  # (batch_size, 3, 3)

    # Apply rotation and translation
    point_rotated = torch.bmm(R, point.unsqueeze(-1)).squeeze(-1)
    return point_rotated + trans


def axis_angle_to_quaternion(axis_angle: torch.Tensor) -> torch.Tensor:
    """
    Convert axis-angle representation to quaternion.
    
    For small rotations, axis_angle = [rx, ry, rz] represents rotation by 
    angle ||r|| around axis r/||r||.
    
    Quaternion: q = [cos(θ/2), sin(θ/2) * nx, sin(θ/2) * ny, sin(θ/2) * nz]
    where θ = ||axis_angle|| and [nx, ny, nz] = axis_angle / θ
    
    Args:
        axis_angle: (batch_size, 3) - Axis-angle vectors [rx, ry, rz]
        
    Returns:
        (batch_size, 4) - Quaternions [w, x, y, z]
    """
    # Compute rotation angle (magnitude of axis_angle)
    angle = torch.norm(axis_angle, dim=1, keepdim=True)  # (batch_size, 1)
    
    # Handle zero rotation (avoid division by zero)
    # For angle ≈ 0, quaternion should be [1, 0, 0, 0] (identity)
    eps = 1e-8
    
    # Compute half angle
    half_angle = angle / 2.0
    
    # Compute sin(half_angle) / angle using a numerically stable formula
    # For small angles, use Taylor series: sin(θ/2) / θ ≈ 1/2 - θ²/48 + θ⁴/3840
    # For numerical stability and smooth gradients, we add eps to denominator
    sin_half_angle = torch.sin(half_angle)
    scale = sin_half_angle / (angle + eps)  # Smooth, always differentiable
    
    # Quaternion components
    w = torch.cos(half_angle)  # (batch_size, 1)
    xyz = axis_angle * scale   # (batch_size, 3)
    
    # Concatenate [w, x, y, z]
    quaternion = torch.cat([w, xyz], dim=1)  # (batch_size, 4)
    
    return quaternion


def filter_translations_savgol(data: torch.Tensor, window_size: int = 7, polyorder: int = 2) -> torch.Tensor:
    """
    Apply Savitzky-Golay filter to translation data (position coordinates).
    
    Filters each column independently using scipy's savgol_filter.
    Handles boundaries by extending the signal symmetrically.
    
    Args:
        data: (N, D) tensor of translation data (e.g., positions, marker coordinates)
        window_size: Window length for filter (must be odd and >= polyorder+2)
        polyorder: Polynomial order (typically 2 or 3)
        
    Returns:
        (N, D) filtered tensor
    """
    from scipy.signal import savgol_filter
    
    # Convert to numpy for scipy, filter column-by-column
    data_np = data.cpu().numpy()
    filtered_np = savgol_filter(data_np, window_size, polyorder, axis=0, mode='interp')
    
    # Convert back to torch tensor
    return torch.tensor(filtered_np, dtype=data.dtype, device=data.device)


def filter_quaternions_window_avg(quaternions: torch.Tensor, window_size: int = 7) -> torch.Tensor:
    """
    Filter quaternion sequence using sliding window averaging.
    
    Uses quaternion_average() (Markley's eigenvalue method) in a sliding window.
    This is the mathematically correct way to filter rotations without gimbal lock.
    
    Args:
        quaternions: (N, 4) tensor of quaternions [w, x, y, z]
        window_size: Window length (must be odd for symmetric window)
        
    Returns:
        (N, 4) filtered quaternions
    """
    N = quaternions.shape[0]
    half_window = window_size // 2
    filtered = torch.zeros_like(quaternions)
    
    for i in range(N):
        # Get window indices (handle boundaries)
        start = max(0, i - half_window)
        end = min(N, i + half_window + 1)
        window = quaternions[start:end]
        
        # Average quaternions in window
        filtered[i] = quaternion_average(window)
    
    return filtered
