"""Kinematics, Damped Least Squares IK, and Constrained QP Differential IK for MuJoCo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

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
    """Compute a joint-space step ``dq`` toward 3D ``target_pos`` via Damped Least Squares IK."""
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
    """Compute a 6-DOF joint-space step ``dq`` tracking both 3D position and 3D orientation."""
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


@dataclass
class QPIKConstraints:
    """Safety and workspace constraints for ``constrained_qp_pose_ik`` (mink-style QP-IK).

    Attributes:
        joint_margin_rad: Safety buffer (radians) kept away from hard joint limits.
        config_limit_gain: Damper gain ``gamma_q in (0, 1]`` braking smoothly near joint limits.
        min_tcp_z: Optional minimum allowed TCP world Z coordinate (meters) acting as a virtual
            safety floor above the worktable.
        collision_pairs: Sequence of ``(robot_geom, obstacle_geom)`` names or integer geom IDs
            monitored via ``mujoco.mj_geomDistance`` velocity dampers.
        collision_safe_dist: Minimum allowed surface-to-surface clearance (meters).
        collision_influence_dist: Distance threshold (meters) below which collision constraints
            become active.
        collision_gain: Velocity damper gain ``gamma_c in (0, 1]`` for obstacle & Z-floor planes.
        posture_weight: Secondary task weight regularizing toward ``nominal_qpos``.
        nominal_qpos: Optional nominal elbow-up joint configuration (shape ``(n_dof,)``).
    """

    joint_margin_rad: float = 0.03
    config_limit_gain: float = 0.5
    min_tcp_z: float | None = None
    collision_pairs: Sequence[tuple[str | int, str | int]] = ()
    collision_safe_dist: float = 0.030
    collision_influence_dist: float = 0.18
    collision_gain: float = 0.28
    posture_weight: float = 1e-3
    nominal_qpos: np.ndarray | None = None


def solve_strictly_convex_qp(
    h_mat: np.ndarray,
    c_vec: np.ndarray,
    a_ineq: np.ndarray | None = None,
    b_ineq: np.ndarray | None = None,
    max_iter: int = 160,
    tol: float = 1e-8,
) -> np.ndarray:
    """Solve strictly convex QP: ``min 0.5 x^T H x + c^T x  s.t.  A x <= b`` via Dual Gauss-Seidel.

    Designed for low-dimensional robot differential IK (``n = 6..9``) with zero external solver
    dependencies beyond NumPy. When unconstrained optimum ``x0 = -H^{-1} c`` already satisfies
    ``A x0 <= b``, returns immediately in a single linear solve.
    """
    h = np.asarray(h_mat, dtype=np.float64)
    c = np.asarray(c_vec, dtype=np.float64).reshape(-1)
    x0 = np.linalg.solve(h, -c)

    if a_ineq is None or b_ineq is None or len(b_ineq) == 0:
        return x0

    a = np.asarray(a_ineq, dtype=np.float64)
    b = np.asarray(b_ineq, dtype=np.float64).reshape(-1)
    violation = a @ x0 - b
    if float(np.max(violation)) <= tol:
        return x0

    # Dual formulation: min_{mu >= 0} 0.5 mu^T P mu - violation^T mu, where P = A H^{-1} A^T
    h_inv_at = np.linalg.solve(h, a.T)
    m = a.shape[0]
    p_dual = a @ h_inv_at
    # Tiny Tikhonov regularization guarantees graceful minimum-norm resolution even if
    # two active constraints become collinear or slightly conflicting.
    p_dual.flat[:: m + 1] += 1e-9
    diag_p = np.diag(p_dual).copy()

    mu = np.zeros(m, dtype=np.float64)
    for _ in range(max_iter):
        max_change = 0.0
        for i in range(m):
            d_ii = diag_p[i]
            if d_ii <= 1e-14:
                continue
            grad_i = float(p_dual[i] @ mu) - violation[i]
            new_mu_i = max(0.0, mu[i] - grad_i / d_ii)
            diff = abs(new_mu_i - mu[i])
            if diff > max_change:
                max_change = diff
            mu[i] = new_mu_i
        if max_change <= tol:
            break

    return x0 - h_inv_at @ mu


def _resolve_geom_ids(model: mujoco.MjModel, ref: str | int) -> list[int]:
    """Resolve a geom ID, geom name, or body name into one or more MuJoCo geom IDs."""
    if isinstance(ref, (int, np.integer)):
        return [int(ref)]
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, str(ref))
    if gid >= 0:
        return [int(gid)]
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(ref))
    if bid >= 0:
        start = int(model.body_geomadr[bid])
        num = int(model.body_geomnum[bid])
        if num > 0:
            # Prefer collision-enabled geoms on the body if present; otherwise all geoms on body
            gids = list(range(start, start + num))
            col_gids = [g for g in gids if int(model.geom_contype[g]) != 0 or int(model.geom_conaffinity[g]) != 0]
            return col_gids if col_gids else gids
    raise ValueError(f"Geom or body '{ref}' not found in MuJoCo model.")


def constrained_qp_pose_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
    qpos_ids: np.ndarray,
    dof_ids: np.ndarray,
    joint_limits: np.ndarray,
    target_pos: Sequence[float],
    target_mat: np.ndarray | None = None,
    *,
    rot_weight: float = 0.5,
    damping: float = 0.05,
    max_delta: float = 0.08,
    constraints: QPIKConstraints | None = None,
) -> np.ndarray:
    """Compute a safety-constrained 6-DOF joint step ``dq`` via Quadratic Programming (QP-IK).

    Combines a task-space SE(3) objective and nullspace posture regularization with linear
    inequality constraints enforcing:
      1. Per-step joint velocity bounds ``-max_delta <= dq <= max_delta``
      2. Configuration-space joint limit dampers ``q_min + margin <= q + dq <= q_max - margin``
      3. Optional Cartesian virtual Z-floor ``z_tcp + J_z dq >= z_min``
      4. Optional 3D geom-to-geom collision avoidance dampers via ``mj_geomDistance``
    """
    cfg = QPIKConstraints() if constraints is None else constraints
    n_dof = len(dof_ids)
    q_curr = data.qpos[qpos_ids].copy()

    target = np.asarray(target_pos, dtype=np.float64).reshape(3)
    current_pos = data.site_xpos[site_id].copy()
    pos_err = target - current_pos

    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)

    if target_mat is None:
        j_task = jacp[:, dof_ids]
        err_task = pos_err
    else:
        current_mat = data.site_xmat[site_id].reshape(3, 3).copy()
        rot_err = rotation_error_world(current_mat, target_mat)
        j_task = np.vstack([jacp[:, dof_ids], rot_weight * jacr[:, dof_ids]])
        err_task = np.concatenate([pos_err, rot_weight * rot_err])

    # Assemble QP objective: 0.5 dq^T H dq + c^T dq
    w_post = max(0.0, float(cfg.posture_weight))
    h_mat = j_task.T @ j_task + (damping**2 + w_post) * np.eye(n_dof, dtype=np.float64)
    c_vec = -(j_task.T @ err_task)
    if w_post > 0.0 and cfg.nominal_qpos is not None:
        q_nom = np.asarray(cfg.nominal_qpos, dtype=np.float64).reshape(n_dof)
        c_vec = c_vec - w_post * (q_nom - q_curr)

    # 1 & 2. Box bounds merging step velocity limits and joint configuration dampers
    q_low = joint_limits[:, 0] + cfg.joint_margin_rad
    q_high = joint_limits[:, 1] - cfg.joint_margin_rad
    dq_cfg_low = cfg.config_limit_gain * (q_low - q_curr)
    dq_cfg_high = cfg.config_limit_gain * (q_high - q_curr)

    lb = np.maximum(-max_delta, dq_cfg_low)
    ub = np.minimum(max_delta, dq_cfg_high)
    # Keep box non-empty if robot starts slightly inside margin
    inverted = lb > ub
    if np.any(inverted):
        mid = np.clip(0.5 * (dq_cfg_low + dq_cfg_high), -max_delta, max_delta)
        lb = np.where(inverted, mid, lb)
        ub = np.where(inverted, mid, ub)

    a_rows: list[np.ndarray] = [
        np.eye(n_dof, dtype=np.float64),
        -np.eye(n_dof, dtype=np.float64),
    ]
    b_vals: list[np.ndarray] = [ub, -lb]

    # 3. Cartesian virtual Z-floor safety damper: z_curr + J_z dq >= min_tcp_z
    #    => -J_z dq <= gamma_c * (z_curr - min_tcp_z)
    if cfg.min_tcp_z is not None:
        j_z = jacp[2, dof_ids]
        z_rhs = cfg.collision_gain * (float(current_pos[2]) - float(cfg.min_tcp_z))
        a_rows.append((-j_z).reshape(1, n_dof))
        b_vals.append(np.array([z_rhs], dtype=np.float64))

    # 4. 3D Geom-to-Geom Collision Velocity Dampers via exact mj_geomDistance
    if cfg.collision_pairs:
        fromto = np.zeros(6, dtype=np.float64)
        jac_pt1 = np.zeros((3, model.nv), dtype=np.float64)
        jac_pt2 = np.zeros((3, model.nv), dtype=np.float64)
        for g1_ref, g2_ref in cfg.collision_pairs:
            for gid1 in _resolve_geom_ids(model, g1_ref):
                for gid2 in _resolve_geom_ids(model, g2_ref):
                    dist = float(
                        mujoco.mj_geomDistance(
                            model,
                            data,
                            gid1,
                            gid2,
                            cfg.collision_influence_dist,
                            fromto,
                        )
                    )
                    if dist >= cfg.collision_influence_dist:
                        continue

                    p1 = fromto[:3].copy()
                    p2 = fromto[3:].copy()
                    delta_p = p2 - p1
                    norm_dp = float(np.linalg.norm(delta_p))
                    if norm_dp > 1e-7:
                        sign = 1.0 if dist >= 0.0 else -1.0
                        normal_1_to_2 = sign * (delta_p / norm_dp)
                    else:
                        b1 = int(model.geom_bodyid[gid1])
                        b2 = int(model.geom_bodyid[gid2])
                        diff_b = data.xpos[b2] - data.xpos[b1]
                        nb = float(np.linalg.norm(diff_b))
                        if nb <= 1e-7:
                            continue
                        normal_1_to_2 = diff_b / nb

                    body1 = int(model.geom_bodyid[gid1])
                    body2 = int(model.geom_bodyid[gid2])
                    jac_pt1.fill(0.0)
                    jac_pt2.fill(0.0)
                    mujoco.mj_jac(model, data, jac_pt1, None, p1, body1)
                    mujoco.mj_jac(model, data, jac_pt2, None, p2, body2)

                    j_rel = jac_pt1[:, dof_ids] - jac_pt2[:, dof_ids]
                    a_vec = normal_1_to_2 @ j_rel
                    dt_ctrl = float(model.opt.timestep) * 5.0
                    inward_disp = max(0.0, float(a_vec @ data.qvel[dof_ids]) * dt_ctrl)
                    b_col = cfg.collision_gain * (dist - cfg.collision_safe_dist) - 0.6 * inward_disp
                    a_rows.append(a_vec.reshape(1, n_dof))
                    b_vals.append(np.array([b_col], dtype=np.float64))

    a_ineq = np.vstack(a_rows)
    b_ineq = np.concatenate(b_vals)
    dq = solve_strictly_convex_qp(h_mat, c_vec, a_ineq=a_ineq, b_ineq=b_ineq)
    return np.clip(dq, -max_delta, max_delta)
