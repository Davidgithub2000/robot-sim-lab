"""Kinematics and control utilities for MuJoCo articulated robots."""

from __future__ import annotations

import mujoco
import numpy as np


def damped_least_squares_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
    dof_ids: np.ndarray,
    target_pos: np.ndarray,
    damping: float = 0.05,
    max_delta: float = 0.15,
) -> np.ndarray:
    """Compute a joint-space step ``dq`` toward ``target_pos`` via Damped Least Squares IK.

    Solves:
        dq = J^T (J J^T + lambda^2 I)^{-1} (x_target - x_current)

    Args:
        model: Compiled MuJoCo model.
        data: Current MuJoCo simulation data (must have updated forward kinematics).
        site_id: End-effector site ID.
        dof_ids: 1D integer array of velocity DOF indices belonging to the controlled arm.
        target_pos: Desired 3D Cartesian position ``(x, y, z)`` in world frame (meters).
        damping: Levenberg-Marquardt damping factor ``lambda`` for singularity robustness.
        max_delta: Maximum per-joint step magnitude (radians) for smooth motion.

    Returns:
        1D numpy array ``dq`` of shape ``(len(dof_ids),)`` in radians.
    """
    target = np.asarray(target_pos, dtype=np.float64).reshape(3)
    current = data.site_xpos[site_id].copy()
    pos_err = target - current

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)

    j_arm = jacp[:, dof_ids]
    jjt = j_arm @ j_arm.T + (damping**2) * np.eye(3, dtype=np.float64)
    dq = j_arm.T @ np.linalg.solve(jjt, pos_err)

    max_abs = float(np.max(np.abs(dq)))
    if max_abs > max_delta and max_abs > 0.0:
        dq = dq * (max_delta / max_abs)

    return dq
