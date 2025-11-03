"""
Custom loss function for NDI bias correction.

Measures consistency of the rigid geometric relationship between NaviTracker (size3)
and 5-spheres reference target.
"""

from __future__ import annotations

import torch
from torch import nn

from ndi_bias_correction.geometrics import transform_point_quat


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

    def forward(
        self,
        predictions: torch.Tensor,
        t2_measured: torch.Tensor,
        targets: torch.Tensor = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Compute loss based on rigid transform consistency.

        Args:
            predictions: (batch_size, 7) - Predicted corrected T1 (size3 in camera) [Tx, Ty, Tz, Qw, Qx, Qy, Qz]
            t2_measured: (batch_size, 7) - Measured T2 (spheres in size3) [Tx, Ty, Tz, Qw, Qx, Qy, Qz] from database
            targets: (batch_size, 7) - Target T1 (optional, for metrics)

        Returns:
            Tuple of (loss, metrics_dict)
        """
        batch_size = predictions.shape[0]

        # Split T1 (corrected size3) and T2 (measured spheres in size3) - both quaternions
        t1_trans, t1_quat = predictions[:, :3], predictions[:, 3:]
        t2_meas_trans, t2_meas_quat = t2_measured[:, :3], t2_measured[:, 3:]

        # Expand T2_avg to batch size
        t2_avg_trans = self.avg_t2_trans.unsqueeze(0).expand(batch_size, -1)

        # 1. Compute p1 = T1 * T2_avg * p_local
        # First: T2_avg * p_local
        p_after_t2_avg = transform_point_quat(
            self.witness_local, t2_avg_trans, self.avg_t2_quat
        )
        # Then: T1 * result
        p1 = transform_point_quat(p_after_t2_avg, t1_trans, t1_quat)

        # 2. Compute p2 = T1 * T2_measured * p_local
        # First: T2_measured * p_local
        p_after_t2_meas = transform_point_quat(
            self.witness_local, t2_meas_trans, t2_meas_quat
        )
        # Then: T1 * result
        p2 = transform_point_quat(p_after_t2_meas, t1_trans, t1_quat)

        # 3. Loss = ||p1 - p2||
        distances = torch.norm(p1 - p2, dim=1)
        loss = distances.mean()

        # Metrics
        metrics = {
            "transform_deviation": distances.mean().item(),
        }

        if targets is not None:
            # Compute same for targets (raw size3 measurements - quaternion)
            target_trans, target_quat = targets[:, :3], targets[:, 3:]

            # p1_target = target * T2_avg * p_local
            p_after_t2_avg_target = transform_point_quat(
                self.witness_local, t2_avg_trans, self.avg_t2_quat
            )
            p1_target = transform_point_quat(
                p_after_t2_avg_target, target_trans, target_quat
            )

            # p2_target = target * T2_measured * p_local
            p_after_t2_meas_target = transform_point_quat(
                self.witness_local, t2_meas_trans, t2_meas_quat
            )
            p2_target = transform_point_quat(
                p_after_t2_meas_target, target_trans, target_quat
            )

            target_distances = torch.norm(p1_target - p2_target, dim=1)
            metrics["target_transform_deviation"] = target_distances.mean().item()

        return loss, metrics
