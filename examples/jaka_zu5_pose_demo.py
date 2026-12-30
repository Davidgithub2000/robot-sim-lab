#!/usr/bin/env python3
"""JAKA Zu 5 6-DOF Pose IK circular trajectory & tabletop waypoint demo."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from robot_sim_lab import (
    JakaZu5Env,
    rotation_error_world,
    top_down_flange_orientation,
)


def run_jaka_demo(
    circle_steps: int = 360,
    save_plot: Path | None = None,
    save_snapshot: Path | None = None,
) -> None:
    env = JakaZu5Env()
    obs = env.reset()
    target_mat = top_down_flange_orientation(yaw=0.0)

    print("JAKA Zu 5 Simulation Initialized")
    print(f"Home Flange TCP (m): {np.round(obs['ee_pos'], 4)}")
    print("-" * 68)

    # Phase 1: Move smoothly to circle start point (0.68, 0.0, 0.28)
    center = np.array([0.56, 0.00, 0.28], dtype=np.float64)
    radius = 0.12
    start_pos = center + np.array([radius, 0.0, 0.0])

    for _ in range(250):
        obs = env.step_pose_ik(
            target_pos=start_pos,
            target_mat=target_mat,
            rot_weight=0.5,
            damping=0.04,
            max_delta=0.08,
            n_substeps=5,
        )

    start_err_mm = float(np.linalg.norm(start_pos - obs["ee_pos"]) * 1000.0)
    start_rot_deg = float(
        np.rad2deg(np.linalg.norm(rotation_error_world(obs["ee_mat"], target_mat)))
    )
    print(
        f"[Phase 1] Circle Start Reached: pos_err={start_err_mm:.2f} mm | "
        f"rot_err={start_rot_deg:.2f} deg"
    )

    # Phase 2: Trace continuous 3D horizontal circle while holding flange vertical
    ee_history: list[np.ndarray] = []
    tgt_history: list[np.ndarray] = []
    rot_err_deg_history: list[float] = []

    for k in range(circle_steps):
        theta = 2.0 * np.pi * (k / circle_steps)
        target_pos = center + np.array(
            [radius * np.cos(theta), radius * np.sin(theta), 0.0], dtype=np.float64
        )
        # Inner IK refinement steps per trajectory sample
        for _ in range(2):
            obs = env.step_pose_ik(
                target_pos=target_pos,
                target_mat=target_mat,
                rot_weight=0.5,
                damping=0.04,
                max_delta=0.08,
                n_substeps=3,
            )

        ee_history.append(obs["ee_pos"])
        tgt_history.append(target_pos)
        rot_deg = float(
            np.rad2deg(np.linalg.norm(rotation_error_world(obs["ee_mat"], target_mat)))
        )
        rot_err_deg_history.append(rot_deg)

    ee_arr = np.vstack(ee_history)
    tgt_arr = np.vstack(tgt_history)
    pos_errs_mm = np.linalg.norm(tgt_arr - ee_arr, axis=1) * 1000.0
    print(
        f"[Phase 2] 3D Circle Tracking ({circle_steps} pts, R={radius*1000:.0f} mm): "
        f"mean_pos_err={np.mean(pos_errs_mm):.2f} mm | "
        f"max_pos_err={np.max(pos_errs_mm):.2f} mm | "
        f"max_rot_err={np.max(rot_err_deg_history):.2f} deg"
    )

    # Phase 3: Hover vertically 10 cm above workpiece cube at (0.58, -0.16, 0.125)
    pre_grasp_pos = np.array([0.58, -0.16, 0.125], dtype=np.float64)
    for _ in range(160):
        obs = env.step_pose_ik(
            target_pos=pre_grasp_pos,
            target_mat=target_mat,
            rot_weight=0.5,
            damping=0.04,
            max_delta=0.08,
            n_substeps=5,
        )

    final_err_mm = float(np.linalg.norm(pre_grasp_pos - obs["ee_pos"]) * 1000.0)
    final_rot_deg = float(
        np.rad2deg(np.linalg.norm(rotation_error_world(obs["ee_mat"], target_mat)))
    )
    print(
        f"[Phase 3] Workpiece Pre-Grasp Hover {np.round(pre_grasp_pos, 3)}: "
        f"pos_err={final_err_mm:.2f} mm | rot_err={final_rot_deg:.2f} deg"
    )

    if save_snapshot is not None:
        import imageio.v2 as imageio

        frame = env.render_rgb(width=960, height=720, camera="overview_cam")
        save_snapshot.parent.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(save_snapshot, frame)
        print(f"Saved MuJoCo scene snapshot to: {save_snapshot}")

    if save_plot is not None:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        axes[0].plot(tgt_arr[:, 0], tgt_arr[:, 1], "--", label="Target Circle", lw=2.0)
        axes[0].plot(ee_arr[:, 0], ee_arr[:, 1], "-", label="JAKA Zu 5 TCP", lw=2.0)
        axes[0].set_xlabel("Base X (m)")
        axes[0].set_ylabel("Base Y (m)")
        axes[0].set_title("JAKA Zu 5 XY Plane Circular Path")
        axes[0].axis("equal")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        steps_idx = np.arange(len(pos_errs_mm))
        axes[1].plot(steps_idx, pos_errs_mm, label="Position Error (mm)", lw=1.8)
        axes[1].plot(
            steps_idx,
            rot_err_deg_history,
            label="Orientation Error (deg)",
            lw=1.8,
        )
        axes[1].set_xlabel("Trajectory Step")
        axes[1].set_ylabel("Tracking Error")
        axes[1].set_title("6-DOF Pose Tracking Error")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

        fig.tight_layout()
        save_plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_plot, dpi=150)
        plt.close(fig)
        print(f"Saved tracking plot to: {save_plot}")

    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps",
        type=int,
        default=360,
        help="Number of points along the 3D circular path (default: 360).",
    )
    parser.add_argument(
        "--save-plot",
        type=Path,
        default=None,
        help="Optional path to save XY path & tracking error plot PNG.",
    )
    parser.add_argument(
        "--save-snapshot",
        type=Path,
        default=None,
        help="Optional path to save offscreen rendered RGB image PNG.",
    )
    args = parser.parse_args()
    run_jaka_demo(
        circle_steps=args.steps,
        save_plot=args.save_plot,
        save_snapshot=args.save_snapshot,
    )


if __name__ == "__main__":
    main()
