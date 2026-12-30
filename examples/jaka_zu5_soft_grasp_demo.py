#!/usr/bin/env python3
"""JAKA Zu 5 + Rotatable 3-Finger Soft Gripper: Compliant Grasp, Axial Twist & Place Demo."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from robot_sim_lab import (
    JakaZu5SoftGraspEnv,
    rotation_error_world,
    top_down_flange_orientation,
)


def run_soft_grasp_demo(
    save_gallery: Path | None = None,
    save_plot: Path | None = None,
) -> None:
    env = JakaZu5SoftGraspEnv()
    env.reset(gripper_close=0.0, gripper_rot=0.0)
    target_mat = top_down_flange_orientation(yaw=0.0)

    fruit_pos0, fruit_mat0 = env.get_body_pose("target_fruit")
    pick_xy = fruit_pos0[:2].copy()
    place_xy = np.array([0.58, 0.16], dtype=np.float64)

    print("JAKA Zu 5 + Rotatable 3-Finger Compliant Soft Gripper Demo")
    print(f"Initial target_fruit position (m): {np.round(fruit_pos0, 4)}")
    print("-" * 72)

    telemetry: list[dict[str, float]] = []
    sim_time = 0.0
    dt_step = env.model.opt.timestep * 5

    def record_step(
        target_pos: np.ndarray,
        close_cmd: float,
        rot_cmd: float,
    ) -> None:
        nonlocal sim_time
        obs = env.step_pose_ik(
            target_pos=target_pos,
            target_mat=target_mat,
            rot_weight=0.5,
            damping=0.04,
            max_delta=0.08,
            n_substeps=5,
            gripper_close=close_cmd,
            gripper_rot=rot_cmd,
        )
        sim_time += dt_step
        f_pos, f_mat = env.get_body_pose("target_fruit")
        f_rot_vec = rotation_error_world(fruit_mat0, f_mat)
        g = obs["gripper"]
        f_q = g["finger_qpos"]
        telemetry.append(
            {
                "t": sim_time,
                "tcp_z": float(obs["ee_pos"][2]),
                "fruit_z": float(f_pos[2]),
                "gripper_rot_deg": float(g["rot_deg"]),
                "fruit_twist_deg": float(-np.rad2deg(f_rot_vec[2])),
                "tendon_len": float(g["tendon_length"]),
                "j1_deg": float(np.rad2deg(np.mean(f_q[:, 0]))),
                "j2_deg": float(np.rad2deg(np.mean(f_q[:, 1]))),
                "j3_deg": float(np.rad2deg(np.mean(f_q[:, 2]))),
            }
        )

    def maybe_save_frame(filename: str, camera: str = "closeup_cam") -> None:
        if save_gallery is None:
            return
        import imageio.v2 as imageio

        save_gallery.mkdir(parents=True, exist_ok=True)
        img = env.render_rgb(width=960, height=720, camera=camera)
        out_path = save_gallery / filename
        imageio.imwrite(out_path, img)
        print(f"  -> Saved render: {out_path}")

    # Stage 1: Approach & hover above target_fruit with 3 soft fingers wide open
    hover_pick = np.array([pick_xy[0], pick_xy[1], 0.14], dtype=np.float64)
    for _ in range(220):
        record_step(hover_pick, close_cmd=0.0, rot_cmd=0.0)

    # Stage 2: Vertical descent to enveloping grasp height (z = 0.036 m)
    grasp_pos = np.array([pick_xy[0], pick_xy[1], 0.036], dtype=np.float64)
    for k in range(110):
        alpha = min(1.0, (k + 1) / 80.0)
        p = (1.0 - alpha) * hover_pick + alpha * grasp_pos
        record_step(p, close_cmd=0.0, rot_cmd=0.0)
    print(
        f"[Stage 1-2] Open Descent Complete | TCP={np.round(env.get_ee_pos(), 4)} m"
    )
    maybe_save_frame("stage1_open_descent.png", camera="closeup_cam")

    # Stage 3: Smooth differential tendon closure -> 9 compliant phalanges wrap target
    target_close = 0.92
    for k in range(100):
        c_cmd = target_close * min(1.0, (k + 1) / 65.0)
        record_step(grasp_pos, close_cmd=c_cmd, rot_cmd=0.0)
    g_state = env.get_gripper_state()
    mean_phalanx_deg = np.round(np.rad2deg(g_state["finger_qpos"].mean(axis=0)), 1)
    print(
        f"[Stage 3] 3-Finger Soft Envelope Grasp | "
        f"Phalanx angles (prox/mid/dist)={mean_phalanx_deg} deg"
    )
    maybe_save_frame("stage2_soft_envelope_grasp.png", camera="closeup_cam")

    # Stage 4: Vertical lift to z = 0.20 m, then +120 deg axial twist/rotation
    lift_pos = np.array([pick_xy[0], pick_xy[1], 0.20], dtype=np.float64)
    for k in range(120):
        alpha = min(1.0, (k + 1) / 85.0)
        p = (1.0 - alpha) * grasp_pos + alpha * lift_pos
        record_step(p, close_cmd=target_close, rot_cmd=0.0)

    fruit_pos_lifted, fruit_mat_before_twist = env.get_body_pose("target_fruit")
    twist_target_rad = np.deg2rad(120.0)
    for k in range(130):
        alpha = min(1.0, (k + 1) / 90.0)
        record_step(lift_pos, close_cmd=target_close, rot_cmd=alpha * twist_target_rad)

    fruit_pos_twisted, fruit_mat_after_twist = env.get_body_pose("target_fruit")
    twist_vec_deg = np.rad2deg(
        rotation_error_world(fruit_mat_before_twist, fruit_mat_after_twist)
    )
    print(
        f"[Stage 4] Lift & +120 deg Axial Twist | "
        f"Fruit Z={fruit_pos_twisted[2]*1000:.1f} mm | "
        f"Gripper Rot={env.get_gripper_state()['rot_deg']:.1f} deg | "
        f"Fruit World Yaw Delta={-twist_vec_deg[2]:.1f} deg"
    )
    maybe_save_frame("stage3_lift_and_120deg_twist.png", camera="closeup_cam")

    # Stage 5: Transport across worktable & descend onto placement pad (0.58, +0.16)
    hover_place = np.array([place_xy[0], place_xy[1], 0.20], dtype=np.float64)
    for k in range(150):
        alpha = min(1.0, (k + 1) / 115.0)
        p = (1.0 - alpha) * lift_pos + alpha * hover_place
        record_step(p, close_cmd=target_close, rot_cmd=twist_target_rad)

    place_pos = np.array([place_xy[0], place_xy[1], 0.035], dtype=np.float64)
    for k in range(110):
        alpha = min(1.0, (k + 1) / 85.0)
        p = (1.0 - alpha) * hover_place + alpha * place_pos
        record_step(p, close_cmd=target_close, rot_cmd=twist_target_rad)

    # Stage 6: Release tendon tension (passive spring opening) & retract upward
    for k in range(80):
        c_cmd = target_close * max(0.0, 1.0 - (k + 1) / 45.0)
        record_step(place_pos, close_cmd=c_cmd, rot_cmd=twist_target_rad)

    retract_pos = np.array([place_xy[0], place_xy[1], 0.18], dtype=np.float64)
    for k in range(100):
        alpha = min(1.0, (k + 1) / 70.0)
        p = (1.0 - alpha) * place_pos + alpha * retract_pos
        record_step(p, close_cmd=0.0, rot_cmd=twist_target_rad)

    final_fruit_pos, _ = env.get_body_pose("target_fruit")
    place_xy_err_mm = float(np.linalg.norm(final_fruit_pos[:2] - place_xy) * 1000.0)
    print(
        f"[Stage 5-6] Placed & Retracted | Final Fruit Pos={np.round(final_fruit_pos, 4)} m | "
        f"Tray XY Offset={place_xy_err_mm:.1f} mm"
    )
    maybe_save_frame("stage4_placed_on_tray.png", camera="overview_cam")

    if save_plot is not None:
        import matplotlib.pyplot as plt

        t = np.array([row["t"] for row in telemetry])
        fig, axes = plt.subplots(3, 1, figsize=(9.5, 7.5), sharex=True)

        axes[0].plot(t, [r["tcp_z"] * 1000 for r in telemetry], "--", label="Gripper TCP Z (mm)", lw=1.7)
        axes[0].plot(t, [r["fruit_z"] * 1000 for r in telemetry], "-", label="Target Fruit Z (mm)", lw=2.0)
        axes[0].set_ylabel("Height (mm)")
        axes[0].set_title("JAKA Zu 5 + Rotatable 3-Finger Soft Gripper: Grasp, Twist & Place Telemetry")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc="upper right")

        axes[1].plot(t, [r["gripper_rot_deg"] for r in telemetry], "--", label="Gripper Rotary Command/Angle (deg)", lw=1.8)
        axes[1].plot(t, [r["fruit_twist_deg"] for r in telemetry], "-", label="Grasped Fruit Axial Rotation (deg)", lw=2.0)
        axes[1].set_ylabel("Axial Angle (deg)")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="upper left")

        axes[2].plot(t, [r["j1_deg"] for r in telemetry], label="Proximal Phalanx j1 (deg)", lw=1.7)
        axes[2].plot(t, [r["j2_deg"] for r in telemetry], label="Middle Phalanx j2 (deg)", lw=1.7)
        axes[2].plot(t, [r["j3_deg"] for r in telemetry], label="Distal Soft Tip j3 (deg)", lw=1.7)
        axes[2].set_ylabel("Flexion (deg)")
        axes[2].set_xlabel("Simulation Time (s)")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(loc="upper right")

        fig.tight_layout()
        save_plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_plot, dpi=150)
        plt.close(fig)
        print(f"  -> Saved telemetry plot: {save_plot}")

    env.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--save-gallery",
        type=Path,
        default=None,
        help="Optional directory to save 4 multi-stage MuJoCo 3D renders.",
    )
    parser.add_argument(
        "--save-plot",
        type=Path,
        default=None,
        help="Optional path to save grasp/twist/flexion telemetry PNG.",
    )
    args = parser.parse_args(argv)
    run_soft_grasp_demo(save_gallery=args.save_gallery, save_plot=args.save_plot)


if __name__ == "__main__":
    main()
