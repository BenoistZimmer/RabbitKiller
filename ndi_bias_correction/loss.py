"""
Custom loss function for NDI bias correction.

Measures consistency of the rigid geometric relationship between NaviTracker (size3)
and 5-spheres reference target.
"""

from __future__ import annotations

import torch
from torch import nn

from ndi_bias_correction.geometrics import transform_point_quat
from ndi_bias_correction.config import config


class RigidTransformConsistencyLoss(nn.Module):
    """
    Loss function based on rigid transform consistency between targets.

    The NaviTracker (size3 for now) and 5-spheres are rigidly attached, so their relative
    transform T2 (spheres in size3 frame) should be constant across all measurements.

    Given:
    - T1 = corrected size3 6D in camera frame (network output) - translation + Euler angles
    - T2 = measured spheres 6D in size3 frame (from database) - translation + quaternion
    - T2_avg = average T2 PER EXPERIMENT using static positions (expert recommendation)

    Loss computation:
    1. Compute witness point using average: p1 = T1 * T2_avg * p_local
    2. Compute witness point using measured: p2 = T1 * T2 * p_local
    3. Loss = ||p1 - p2|| (Euclidean distance)

    This penalizes deviations of the measured relative transform from its average,
    encouraging the network to output T1 that makes the geometry consistent.
    """

    def __init__(self):
        """
        Initialize loss function.
        
        Note: T2_avg is now computed per-experiment and passed per-batch in forward().
        This allows different experiments to have different T2 relationships.
        """
        super().__init__()
        self.register_buffer(
            "witness_local", torch.tensor([0.0, 0.0, 0.0])
        )  # Origin in 5-spheres local frame
        
        # Regularization weight (can be updated during training)
        self.regularization_weight = config.regularization_weight_start
    
    def set_regularization_weight(self, weight: float):
        """Update the regularization weight for the current epoch.
        
        Args:
            weight: New regularization weight value
        """
        self.regularization_weight = weight

    def forward(
        self,
        predictions: torch.Tensor,
        t2_measured: torch.Tensor,
        targets: torch.Tensor,
        batch_t2_avg: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Compute loss based on rigid transform consistency.

        New architecture with precomputed ground truth:
        - T3_measured (t2_measured) = precomputed spheres pose in camera frame (absolute)
        - T2_avg = average relative transform (spheres in NaviTracker frame)
        - T1_corrected = network output (corrected NaviTracker in camera)
        - T1_raw = raw input (uncorrected NaviTracker in camera)

        Loss compares:
        - p1 = T1_corrected × T2_avg × p_local (predicted spheres position)
        - p2 = T3_measured × p_local (ground truth spheres position, independent)

        Args:
            predictions: (batch_size, 7) - Predicted corrected T1 (NaviTracker in camera) [Tx, Ty, Tz, Qw, Qx, Qy, Qz]
            t2_measured: (batch_size, 7) - Precomputed T3 (spheres in camera, absolute) [Tx, Ty, Tz, Qw, Qx, Qy, Qz]
            targets: (batch_size, 7) - Raw uncorrected T1 (NaviTracker in camera) for regularization
            batch_t2_avg: (batch_size, 7) - Per-experiment average T2 (spheres in NaviTracker, relative) [Tx, Ty, Tz, Qw, Qx, Qy, Qz]

        Returns:
            Tuple of (loss, metrics_dict)
        """
        batch_size = predictions.shape[0]

        # Split T1_corrected (network output) and T3_measured (ground truth) - both quaternions
        t1_corr_trans, t1_corr_quat = predictions[:, :3], predictions[:, 3:]
        t3_meas_trans, t3_meas_quat = t2_measured[:, :3], t2_measured[:, 3:]  # Actually T3, but keeping param name
        
        # Split T1_raw (from raw measurements)
        t1_raw_trans, t1_raw_quat = targets[:, :3], targets[:, 3:]

        # Split batch_t2_avg (per-experiment averages of relative transform)
        t2_avg_trans = batch_t2_avg[:, :3]
        t2_avg_quat = batch_t2_avg[:, 3:]

        # 1. Compute p1 = T1_corrected × T2_avg × p_local (predicted spheres position)
        # OPTIMIZATION: witness_local is [0,0,0], so rotating it does nothing!
        # T2_avg × [0,0,0] = just translation t2_avg_trans
        # Then T1_corrected × result requires full transform
        p_after_t2_avg = t2_avg_trans  # Rotation of origin is still origin
        p1 = transform_point_quat(p_after_t2_avg, t1_corr_trans, t1_corr_quat)

        # 2. Compute p2 = T3_measured × p_local (ground truth spheres position, precomputed)
        # OPTIMIZATION: witness_local is [0,0,0], so T3 × [0,0,0] = just translation
        p2 = t3_meas_trans

        # 3. Geometric consistency loss (mean + percentile for robustness)
        geo_distances = torch.norm(p1 - p2, dim=1)
        geo_mean = geo_distances.mean()
        
        # Optionally blend with percentile loss for worst-case robustness
        if config.percentile_loss_weight > 0:
            geo_percentile = torch.quantile(geo_distances, config.percentile_loss_target / 100.0)
            # Weighted combination: (1-w)*mean + w*percentile
            geo_loss = (1.0 - config.percentile_loss_weight) * geo_mean + config.percentile_loss_weight * geo_percentile
        else:
            geo_loss = geo_mean
        
        # 4. Regularization: penalize large corrections (stay close to raw measurement)
        # Translation difference (mm)
        trans_diff = torch.norm(t1_corr_trans - t1_raw_trans, dim=1)
        # Quaternion difference (cosine distance)
        quat_similarity = torch.abs(torch.sum(t1_corr_quat * t1_raw_quat, dim=1))
        quat_diff = 1.0 - quat_similarity  # 0 = identical, 1 = opposite
        
        # Combined regularization (weighted by typical scales)
        reg_loss = trans_diff.mean() + 10.0 * quat_diff.mean()  # 10mm ~ 1 radian rotation
        
        # Total loss: geometric consistency + regularization
        # Regularization prevents wild corrections by keeping output close to raw measurement
        # Weight is scheduled to decrease over training epochs
        loss = geo_loss + self.regularization_weight * reg_loss

        # Metrics
        # Extract percentile values (ignore is_major flag here)
        percentile_values = [p for p, _ in config.error_percentiles]
        
        # Compute percentiles for corrected errors (for worst-case analysis)
        geo_percentiles = torch.quantile(geo_distances, 
                                         torch.tensor(percentile_values, device=geo_distances.device) / 100.0)
        
        metrics = {
            "geometric_loss": geo_loss.item(),  # Blended loss (mean + percentile if enabled)
            "geometric_loss_mean": geo_mean.item(),  # Pure mean (always computed)
            "transform_deviation": geo_distances.mean().item(),  # Same as geometric_loss_mean
            "regularization": reg_loss.item(),
        }
        
        # Add percentile metrics for corrected errors
        for i, (percentile, _) in enumerate(config.error_percentiles):
            metrics[f"geo_p{percentile}"] = geo_percentiles[i].item()

        # Also compute baseline deviation (raw T1 with T2_avg vs T3_measured)
        # This shows what the deviation would be WITHOUT correction
        # p_raw = T1_raw × T2_avg × p_local (baseline prediction using raw input)
        # OPTIMIZATION: p_after_t2_avg already computed above (= t2_avg_trans)
        p_raw_avg = transform_point_quat(p_after_t2_avg, t1_raw_trans, t1_raw_quat)
        raw_distances = torch.norm(p_raw_avg - p2, dim=1)
        metrics["target_transform_deviation"] = raw_distances.mean().item()
        
        # Compute percentiles for raw (uncorrected) errors
        raw_percentiles = torch.quantile(raw_distances,
                                        torch.tensor(percentile_values, device=raw_distances.device) / 100.0)
        for i, (percentile, _) in enumerate(config.error_percentiles):
            metrics[f"raw_p{percentile}"] = raw_percentiles[i].item()

        return loss, metrics
