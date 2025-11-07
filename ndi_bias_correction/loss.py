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
    - T2_avg = average T2 across dataset (should be the true rigid relationship TODO proove that it's correct)

    Loss computation:
    1. Compute witness point using average: p1 = T1 * T2_avg * p_local
    2. Compute witness point using measured: p2 = T1 * T2 * p_local
    3. Loss = ||p1 - p2|| (Euclidean distance)

    This penalizes deviations of the measured relative transform from its average,
    encouraging the network to output T1 that makes the geometry consistent.
    """

    def __init__(self, avg_t2_trans: torch.Tensor, avg_t2_quat: torch.Tensor):
        """
        Initialize loss function with average relative transform.

        Args:
            avg_t2_trans: (3,) tensor - Average T2 translation [Tx, Ty, Tz] in mm
            avg_t2_quat: (4,) tensor - Average T2 rotation quaternion [Qw, Qx, Qy, Qz]
        """
        super().__init__()
        self.register_buffer("avg_t2_trans", avg_t2_trans)
        self.register_buffer("avg_t2_quat", avg_t2_quat)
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
        targets: torch.Tensor = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Compute loss based on rigid transform consistency.

        The key insight: if the rigid relationship is T2, then:
        - camera_to_spheres = camera_to_size3 * size3_to_spheres
        - camera_to_spheres = T1 * T2

        For a corrected T1 with the average T2, the witness point should be at the SAME
        camera position as the raw T1 with its measured T2:
        - T1_corrected * T2_avg * p_local = T1_raw * T2_measured * p_local

        Args:
            predictions: (batch_size, 7) - Predicted corrected T1 (size3 in camera) [Tx, Ty, Tz, Qw, Qx, Qy, Qz]
            t2_measured: (batch_size, 7) - Measured T2 (spheres in size3) [Tx, Ty, Tz, Qw, Qx, Qy, Qz] from database
            targets: (batch_size, 7) - Raw uncorrected T1 (size3 in camera) for computing reference point

        Returns:
            Tuple of (loss, metrics_dict)
        """
        if targets is None:
            raise ValueError("targets (raw T1) must be provided for loss computation")
        
        batch_size = predictions.shape[0]

        # Split T1_corrected (network output) and T2_measured - both quaternions
        t1_corr_trans, t1_corr_quat = predictions[:, :3], predictions[:, 3:]
        t2_meas_trans, t2_meas_quat = t2_measured[:, :3], t2_measured[:, 3:]
        
        # Split T1_raw (from raw measurements)
        t1_raw_trans, t1_raw_quat = targets[:, :3], targets[:, 3:]

        # Expand T2_avg to batch size
        t2_avg_trans = self.avg_t2_trans.unsqueeze(0).expand(batch_size, -1)

        # 1. Compute p1 = T1_corrected * T2_avg * p_local (where we WANT the witness to be)
        # First: T2_avg * p_local
        p_after_t2_avg = transform_point_quat(
            self.witness_local, t2_avg_trans, self.avg_t2_quat
        )
        # Then: T1_corrected * result
        p1 = transform_point_quat(p_after_t2_avg, t1_corr_trans, t1_corr_quat)

        # 2. Compute p2 = T1_raw * T2_measured * p_local (where the witness actually IS)
        # First: T2_measured * p_local
        p_after_t2_meas = transform_point_quat(
            self.witness_local, t2_meas_trans, t2_meas_quat
        )
        # Then: T1_raw * result
        p2 = transform_point_quat(p_after_t2_meas, t1_raw_trans, t1_raw_quat)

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

        # Also compute baseline deviation (raw T1 with T2_avg vs raw T1 with T2_measured)
        # This shows what the deviation would be WITHOUT correction
        p_raw_avg = transform_point_quat(p_after_t2_avg, t1_raw_trans, t1_raw_quat)
        raw_distances = torch.norm(p_raw_avg - p2, dim=1)
        metrics["target_transform_deviation"] = raw_distances.mean().item()
        
        # Compute percentiles for raw (uncorrected) errors
        raw_percentiles = torch.quantile(raw_distances,
                                        torch.tensor(percentile_values, device=raw_distances.device) / 100.0)
        for i, (percentile, _) in enumerate(config.error_percentiles):
            metrics[f"raw_p{percentile}"] = raw_percentiles[i].item()

        return loss, metrics
