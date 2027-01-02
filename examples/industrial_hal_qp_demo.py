#!/usr/bin/env python3
"""Industrial Sim-to-Real HAL + MjSpec Modular Workcell + Constrained QP-IK Obstacle Avoidance Demo.

Demonstrates:
  1. Dynamic in-memory workcell composition via ``compose_jaka_zu5_spec`` (attaching the D435 +
     rotatable 3-finger soft gripper onto bare ``jaka_zu5.xml`` and injecting a cylindrical
     safety obstacle right between the pick and place zones).
  2. Hardware-agnostic task execution written exclusively against ``JakaRobotDriver`` and
     ``RGBDCamera`` (ready to swap to ``HardwareJakaSdkDriver`` + ``HardwareRealSenseD435``).
  3. Real-time ``constrained_qp_pose_ik`` enforcing joint limits, virtual table Z-floor, and
     3D ``mj_geomDistance`` collision-avoidance velocity dampers around the obstacle pillar.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np

from robot_sim_lab import (
    HardwareJakaSdkDriver,
    HardwareRealSenseD435,
    JAKA_ZU5_HOME_QPOS,
    JakaRobotDriver,
    JakaZu5Env,
    JakaZu5SoftGraspEnv,
    ObstacleSpec,
    QPIKConstraints,
    RGBDCamera,
    SimJakaDriver,
    compose_jaka_zu5_spec,
    compute_world_to_camera_eye_in_hand,
    detect_fruit_center,
    top_down_flange_orientation,
)

OBSERVATION_TCP = np.array([0.55, -0.245, 0.36], dtype=np.float64)
PLACE_XY = np.array([0.58, 0.16], dtype=np.float64)
OBSTACLE = ObstacleSpec(
    name="safety_pillar",
    pos=(0.56, 0.00, 0.13),
    size=(0.036, 0.13),
    geom_type="cylinder",
    rgba=(0.92, 0.45, 0.12, 0.92),
)


def execute_hal_vision_pick_twist_place(
    driver: JakaRobotDriver,
    camera: RGBDCamera,
    get_cam_world_pose: Callable[[], np.ndarray],
    on_record: Callable[[str], None] | None = None,
) -> bool:
    """Hardware-agnostic vision-guided grasp, +120-deg twist, and obstacle-avoiding transport."""
    target_mat = top_down_flange_orientation(yaw=0.0)

    # 1. Move to wrist-camera observation pose via HAL
    driver.set_gripper(close=0.0, rot_rad=0.0)
    driver.move_cartesian(OBSERVATION_TCP, target_mat, pos_tol=0.002, max_steps=260)

    frame = camera.get_frame()
    t_world_cam = get_cam_world_pose()
    fruit = detect_fruit_center(frame, t_world_cam)
    if fruit is None:
        print("HAL Vision: No valid spherical fruit detected. Aborting safely.")
        return False

    gx, gy, gz = fruit.position_world
    print(
        f"[HAL + D435] Fitted sphere center=({gx:.4f}, {gy:.4f}, {gz:.4f}) m | "
        f"R={fruit.radius*1000:.1f} mm | RMSE={fruit.fit_rmse*1000:.2f} mm"
    )

    # 2. Hover & descend to soft-finger enveloping height (virtual Z-floor active at 32 mm)
    hover_pick = np.array([gx, gy, 0.15], dtype=np.float64)
    grasp_pos = np.array([gx, gy, gz + 0.008], dtype=np.float64)
    driver.move_cartesian(hover_pick, target_mat, max_steps=180, on_step=lambda: on_record("approach") if on_record else None)
    driver.move_cartesian(grasp_pos, target_mat, max_steps=120, on_step=lambda: on_record("descend") if on_record else None)

    # 3. Progressive compliant 3-finger tendon closure
    for k in range(80):
        close_cmd = 0.92 * min(1.0, (k + 1) / 55.0)
        driver.step_cartesian(grasp_pos, target_mat, gripper_close=close_cmd, gripper_rot=0.0)
        if on_record:
            on_record("grasp")

    # 4. Lift to transport height (z = 0.19 m, directly level with the 260 mm tall safety pillar!)
    lift_pick = np.array([gx, gy, 0.19], dtype=np.float64)
    for k in range(100):
        alpha = min(1.0, (k + 1) / 75.0)
        driver.step_cartesian(
            (1.0 - alpha) * grasp_pos + alpha * lift_pick,
            target_mat,
            gripper_close=0.92,
            gripper_rot=0.0,
        )
        if on_record:
            on_record("lift")

    # 5. +120 deg axial rotary twist
    twist_rad = float(np.deg2rad(120.0))
    for k in range(100):
        alpha = min(1.0, (k + 1) / 75.0)
        driver.step_cartesian(
            lift_pick,
            target_mat,
            gripper_close=0.92,
            gripper_rot=alpha * twist_rad,
        )
        if on_record:
            on_record("twist")

    # 6. Command straight-line waypoints across y in [-0.16 -> +0.16] right past safety_pillar!
    #    Constrained QP-IK collision dampers automatically deflect the arm/gripper around the pillar.
    hover_place = np.array([PLACE_XY[0], PLACE_XY[1], 0.19], dtype=np.float64)
    for k in range(180):
        alpha = min(1.0, (k + 1) / 140.0)
        wp = (1.0 - alpha) * lift_pick + alpha * hover_place
        driver.step_cartesian(
            wp,
            target_mat,
            gripper_close=0.92,
            gripper_rot=twist_rad,
        )
        if on_record:
            on_record("avoid")

    # 7. Gentle placement & release on target pad
    place_pos = np.array([PLACE_XY[0], PLACE_XY[1], 0.035], dtype=np.float64)
    driver.move_cartesian(
        place_pos,
        target_mat,
        max_steps=120,
        gripper_close=0.92,
        gripper_rot=twist_rad,
        on_step=lambda: on_record("place") if on_record else None,
    )
    for k in range(65):
        c_cmd = 0.92 * max(0.0, 1.0 - (k + 1) / 40.0)
        driver.step_cartesian(place_pos, target_mat, gripper_close=c_cmd, gripper_rot=twist_rad)
        if on_record:
            on_record("release")

    retract_pos = np.array([PLACE_XY[0], PLACE_XY[1], 0.19], dtype=np.float64)
    driver.move_cartesian(retract_pos, target_mat, max_steps=100, gripper_close=0.0, gripper_rot=twist_rad)
    return True


def run_sim_demo(save_summary: Path | None = None) -> bool:
    # Dynamically compose JAKA Zu 5 + D435 + 3-finger soft gripper + obstacle pillar via MjSpec
    spec = compose_jaka_zu5_spec(
        tool="soft",
        tool_prefix="tool_",
        with_arena=True,
        include_fruit=True,
        obstacles=[OBSTACLE],
    )
    env = JakaZu5SoftGraspEnv(
        model_path=spec,
        tool_prefix="tool_",
        depth_noise_scale=0.0015,
        seed=7,
    )
    env.reset(fruit_xy=(0.58, -0.16))

    # Protect gripper palm, D435 housing, and all 3 soft fingers against the safety pillar
    protected_geoms = [
        "tool_palm_disc",
        "tool_d435_housing",
        "Link5",
    ]
    # Add distal & middle soft finger pad geoms by ID
    for gid in range(env.model.ngeom):
        bname = mujoco.mj_id2name(
            env.model, mujoco.mjtObj.mjOBJ_BODY, int(env.model.geom_bodyid[gid])
        )
        if bname and bname.startswith("tool_f") and int(env.model.geom_contype[gid]) != 0:
            protected_geoms.append(gid)

    qp_cfg = QPIKConstraints(
        joint_margin_rad=0.04,
        min_tcp_z=0.032,
        collision_pairs=[(g, "safety_pillar") for g in protected_geoms],
        collision_safe_dist=0.035,
        collision_influence_dist=0.22,
        collision_gain=0.28,
        posture_weight=1.5e-3,
        nominal_qpos=np.asarray(JAKA_ZU5_HOME_QPOS, dtype=np.float64),
    )

    from robot_sim_lab.controllers import _resolve_geom_ids

    protected_geom_ids: list[int] = []
    for ref in protected_geoms:
        protected_geom_ids.extend(_resolve_geom_ids(env.model, ref))

    tcp_xy_trace: list[np.ndarray] = []
    min_clearances_mm: list[float] = []
    mid_avoid_frame: np.ndarray | None = None
    pillar_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "safety_pillar")
    fromto = np.zeros(6, dtype=np.float64)

    def record_cb(phase: str) -> None:
        nonlocal mid_avoid_frame
        if phase == "avoid":
            tcp_xy_trace.append(env.get_ee_pos()[:2].copy())
            dists = [
                mujoco.mj_geomDistance(
                    env.model,
                    env.data,
                    gid,
                    pillar_gid,
                    0.50,
                    fromto,
                )
                for gid in protected_geom_ids
            ]
            min_clearances_mm.append(float(min(dists)) * 1000.0)
            if mid_avoid_frame is None and abs(float(env.get_ee_pos()[1])) < 0.025:
                mid_avoid_frame = env.render_rgb(width=960, height=720, camera="overview_cam")

    with SimJakaDriver(env, use_qp_ik=True, qp_constraints=qp_cfg) as driver:
        ok = execute_hal_vision_pick_twist_place(
            driver=driver,
            camera=env.camera,
            get_cam_world_pose=env.get_camera_world_pose_from_fk,
            on_record=record_cb,
        )

    final_fruit, _ = env.get_body_pose("target_fruit")
    place_err_mm = float(np.linalg.norm(final_fruit[:2] - PLACE_XY) * 1000.0)
    min_clear_mm = min(min_clearances_mm) if min_clearances_mm else 0.0
    print(
        f"[QP-IK Safety Report] Min surface clearance to pillar={min_clear_mm:.1f} mm | "
        f"Final fruit tray XY error={place_err_mm:.1f} mm"
    )

    if save_summary is not None and tcp_xy_trace:
        import matplotlib.patches as mpatches
        import matplotlib.pyplot as plt

        if mid_avoid_frame is None:
            mid_avoid_frame = env.render_rgb(width=960, height=720, camera="overview_cam")

        xy_arr = np.vstack(tcp_xy_trace)
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), layout="constrained")
        axes[0].imshow(mid_avoid_frame)
        axes[0].set_title("MjSpec Composed Workcell: QP-IK Obstacle Avoidance Mid-Flight")
        axes[0].set_axis_off()

        axes[1].plot(
            [0.58, PLACE_XY[0]],
            [-0.16, PLACE_XY[1]],
            "--",
            color="#888888",
            lw=1.8,
            label="Commanded Straight Line (Collides!)",
        )
        axes[1].plot(
            xy_arr[:, 0],
            xy_arr[:, 1],
            "-",
            color="#00897b",
            lw=2.4,
            label="Actual QP-IK Deflected TCP Path",
        )
        pillar_circle = mpatches.Circle(
            (OBSTACLE.pos[0], OBSTACLE.pos[1]),
            OBSTACLE.size[0],
            color="#ea731e",
            alpha=0.85,
            label="Obstacle Pillar (R=36 mm)",
        )
        margin_circle = mpatches.Circle(
            (OBSTACLE.pos[0], OBSTACLE.pos[1]),
            OBSTACLE.size[0] + qp_cfg.collision_safe_dist,
            fill=False,
            linestyle=":",
            edgecolor="#d84315",
            lw=1.6,
            label="QP Safety Buffer (+35 mm)",
        )
        axes[1].add_patch(pillar_circle)
        axes[1].add_patch(margin_circle)
        axes[1].scatter([0.58], [-0.16], c="#d32f2f", s=70, zorder=5, label="Pick (D435 Fitted)")
        axes[1].scatter([PLACE_XY[0]], [PLACE_XY[1]], c="#1976d2", s=70, zorder=5, label="Place Tray")
        axes[1].set_xlabel("JAKA Base X (m)")
        axes[1].set_ylabel("JAKA Base Y (m)")
        axes[1].set_title(
            f"Top-Down XY Avoidance Trajectory (Min Surface Clearance = {min_clear_mm:.1f} mm)"
        )
        axes[1].axis("equal")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="best", fontsize=8.5)

        save_summary.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_summary, dpi=150)
        plt.close(fig)
        print(f"Saved industrial QP-IK + HAL summary figure to: {save_summary}")

    env.close()
    return bool(ok and min_clear_mm > 15.0 and place_err_mm < 25.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--real",
        action="store_true",
        help="Connect to a physical JAKA Zu 5 (jkrc) + Intel RealSense D435 instead of MuJoCo.",
    )
    parser.add_argument("--jaka-ip", type=str, default="192.168.1.100")
    parser.add_argument("--save-summary", type=Path, default=None)
    args = parser.parse_args()

    if args.real:
        # Kinematic shadow model gives real hardware the exact same QP-IK obstacle avoidance!
        shadow_spec = compose_jaka_zu5_spec(tool="soft", tool_prefix="tool_", obstacles=[OBSTACLE])
        shadow_env = JakaZu5Env(model_path=shadow_spec, ee_site_name="tool_grasp_site")
        t_flange_cam = np.eye(4)
        with (
            HardwareJakaSdkDriver(ip=args.jaka_ip, shadow_env=shadow_env) as driver,
            HardwareRealSenseD435() as camera,
        ):
            execute_hal_vision_pick_twist_place(
                driver=driver,
                camera=camera,
                get_cam_world_pose=lambda: compute_world_to_camera_eye_in_hand(
                    np.eye(4), t_flange_cam
                ),
            )
        shadow_env.close()
    else:
        if not run_sim_demo(save_summary=args.save_summary):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
