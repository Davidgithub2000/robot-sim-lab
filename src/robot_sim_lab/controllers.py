"""Kinematics and control utilities for MuJoCo articulated robots."""

from __future__ import annotations

import mujoco
import numpy as np


def rotation_error_world(
    current_mat: np.ndarray,
    target_mat: np.ndarray,
) -> np.ndarray:
    """Compute 3D orientation error vector ``omega_err`` in world frame (radians).

    Given current rotation ``R_c`` and desired rotation ``R_d`` (both 3x3), computes the
    axis-angle logarithm of ``R_err = R_d @ R_c.T`` so that ``omega_err`` aligns directly
    with MuJoCo's world-frame rotational Jacobian ``jacr``.
    """
    r_c = np.asarray(current_mat, dtype=np.float64).reshape(3, 3)
    r_d = np.asarray(target_mat, dtype=np.float64).reshape(3, 3)
    r_err = r_d @ r_c.T

    vee = 0.5 * np.array(
        [
            r_err[2, 1] - r_err[1, 2],
            r_err[0, 2] - r_err[2, 0],
            r_err[1, 0] - r_err[0, 1],
        ],
        dtype=np.float64,
    )
    sin_theta = float(np.linalg.norm(vee))
    cos_theta = float(np.clip(0.5 * (np.trace(r_err) - 1.0), -1.0, 1.0))

    if sin_theta < 1e-7:
        if cos_theta > 0.0:
            return vee
        # Near pi rotation: extract axis from symmetric part (R_err + I)
        diag = np.clip(0.5 * (np.diag(r_err) + 1.0), 0.0, 1.0)
        axis = np.sqrt(diag)
        norm = float(np.linalg.norm(axis))
        return (np.pi / norm) * axis if norm > 1e-8 else np.zeros(3, dtype=np.float64)

    theta = float(np.arctan2(sin_theta, cos_theta))
    return (theta / sin_theta) * vee


def damped_least_squares_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
    dof_ids: np.ndarray,
    target_pos: np.ndarray,
    damping: float = 0.05,
    max_delta: float = 0.15,
) -> np.ndarray:
    """Compute a joint-space step ``dq`` toward 3D ``target_pos`` via Damped Least Squares IK.

    Solves:
        dq = J^T (J J^T + lambda^2 I)^{-1} (x_target - x_current)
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


def damped_least_squares_pose_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
    dof_ids: np.ndarray,
    target_pos: np.ndarray,
    target_mat: np.ndarray | None = None,
    rot_weight: float = 0.5,
    damping: float = 0.05,
    max_delta: float = 0.12,
) -> np.ndarray:
    """Compute a 6-DOF joint-space step ``dq`` tracking both 3D position and 3D orientation.

    If ``target_mat`` is ``None``, falls back to 3D position-only IK.
    """
    if target_mat is None:
        return damped_least_squares_ik(
            model=model,
            data=data,
            site_id=site_id,
            dof_ids=dof_ids,
            target_pos=target_pos,
            damping=damping,
            max_delta=max_delta,
        )

    target = np.asarray(target_pos, dtype=np.float64).reshape(3)
    current_pos = data.site_xpos[site_id].copy()
    current_mat = data.site_xmat[site_id].reshape(3, 3).copy()

    pos_err = target - current_pos
    rot_err = rotation_error_world(current_mat, target_mat)
    err_6d = np.concatenate([pos_err, rot_weight * rot_err])

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)

    j_6d = np.vstack([jacp[:, dof_ids], rot_weight * jacr[:, dof_ids]])
    jjt = j_6d @ j_6d.T + (damping**2) * np.eye(6, dtype=np.float64)
    dq = j_6d.T @ np.linalg.solve(jjt, err_6d)

    max_abs = float(np.max(np.abs(dq)))
    if max_abs > max_delta and max_abs > 0.0:
        dq = dq * (max_delta / max_abs)

    return dq
