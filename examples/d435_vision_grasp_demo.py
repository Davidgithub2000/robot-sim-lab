#!/usr/bin/env python3
"""Eye-in-Hand RealSense D435 vision-guided 4-DOF grasping demo on JAKA Zu 5."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

from robot_sim_lab import (
    JakaZu5GraspEnv,
    detect_target_grasp_pose,
    invert_transform,
    transform_points,
    wrap_yaw_symmetric,
)

DROP_ZONE_XY = np.array([0.56, 0.24], dtype=np.float64)
OBSERVE_POS = np.array([0.56, -0.05, 0.44], dtype=np.float64)


def _project_world_segment(
    p1_world: np.ndarray,
    p2_world: np.ndarray,
    t_world_cam: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> tuple[np.ndarray, np.ndarray]:
    t_cam_world = invert_transform(t_world_cam)
    pts_cam = transform_points(np.vstack([p1_world, p2_world]), t_cam_world)
    u = fx * (pts_cam[:, 0] / pts_cam[:, 2]) + cx
    v = fy * (pts_cam[:, 1] / pts_cam[:, 2]) + cy
    return u, v


def run_vision_grasp_demo(
    block_x: float = 0.56,
    block_y: float = -0.14,
    block_yaw_deg: float = 28.0,
    randomize: bool = False,
    seed: int = 42,
    depth_noise: float = 0.002,
    save_summary: Path | None = None,
) -> bool:
    rng = np.random.default_rng(seed)
    if randomize:
        block_x = float(rng.uniform(0.49, 0.60))
        block_y = float(rng.uniform(-0.18, -0.07))
        block_yaw_deg = float(rng.uniform(-75.0, 75.0))

    env = JakaZu5GraspEnv(depth_noise_scale=depth_noise, seed=seed)
    try:
        env.reset(
            block_xy=(block_x, block_y),
            block_yaw=float(np.deg2rad(block_yaw_deg)),
        )
        gt_pos, gt_yaw = env.get_target_block_pose()
        print("JAKA Zu 5 + Eye-in-Hand RealSense D435 Vision Grasp Demo")
        print(
            f"Ground-Truth Block: pos={np.round(gt_pos, 4)} m | "
            f"yaw={np.rad2deg(gt_yaw):.1f} deg"
        )
        print("-" * 68)

        # 1. Move to Eye-in-Hand observation pose
        env.move_to_pose(OBSERVE_POS, yaw=0.0, steps=320, max_delta=0.08)

        # 2. Capture RGB-D from D435 and compute camera pose from arm FK + extrinsics
        frame = env.capture_rgbd()
        t_world_cam = env.get_camera_world_pose_from_fk()

        # 3. Run RGB-D segmentation + 2D PCA / OBB 4-DOF grasp estimation
        candidate = detect_target_grasp_pose(frame, t_world_cam)
        if candidate is None:
            print("[FAIL] No target grasp candidate detected from D435 frame.")
            return False

        xy_err_mm = float(np.linalg.norm(candidate.position_world[:2] - gt_pos[:2]) * 1000.0)
        z_err_mm = float(abs(candidate.position_world[2] - gt_pos[2]) * 1000.0)
        expected_grasp_yaw = wrap_yaw_symmetric(gt_yaw + 0.5 * np.pi)
        yaw_err_deg = float(
            np.rad2deg(abs(wrap_yaw_symmetric(candidate.yaw - expected_grasp_yaw)))
        )

        print(
            f"[Vision] Detected {candidate.num_points} pts | "
            f"est_pos={np.round(candidate.position_world, 4)} m | "
            f"est_grasp_yaw={np.rad2deg(candidate.yaw):.1f} deg"
        )
        print(
            f"[Vision] Errors vs GT: xy_err={xy_err_mm:.2f} mm | "
            f"z_err={z_err_mm:.2f} mm | yaw_err={yaw_err_deg:.2f} deg"
        )

        # 4. Execute Pick & Place using ONLY vision-estimated 4-DOF pose
        gx, gy, gz = candidate.position_world
        gyaw = candidate.yaw

        env.move_to_pose([gx, gy, gz + 0.12], yaw=gyaw, steps=320, max_delta=0.06)
        env.move_to_pose([gx, gy, gz + 0.002], yaw=gyaw, steps=240, max_delta=0.035)
        env.actuate_gripper(opening=0.22, steps=80)

        env.move_to_pose([gx, gy, gz + 0.16], yaw=gyaw, steps=240, max_delta=0.035)
        lifted_pos, _ = env.get_target_block_pose()
        lift_snapshot = env.render_rgb(width=960, height=720, camera="overview_cam")
        print(f"[Grasp] Lifted block height z={lifted_pos[2]:.3f} m")

        # Transport to drop zone and place
        dx, dy = float(DROP_ZONE_XY[0]), float(DROP_ZONE_XY[1])
        env.move_to_pose([dx, dy, gz + 0.16], yaw=0.0, steps=320, max_delta=0.04)
        env.move_to_pose([dx, dy, gz + 0.012], yaw=0.0, steps=220, max_delta=0.035)
        env.actuate_gripper(opening=1.0, steps=60)
        env.move_to_pose([dx, dy, gz + 0.18], yaw=0.0, steps=200, max_delta=0.05)

        final_pos, _ = env.get_target_block_pose()
        place_snapshot = env.render_rgb(width=960, height=720, camera="overview_cam")
        drop_err_mm = float(np.linalg.norm(final_pos[:2] - DROP_ZONE_XY) * 1000.0)
        print(
            f"[Place] Final block pos={np.round(final_pos, 4)} m | "
            f"drop_zone_err={drop_err_mm:.2f} mm"
        )

        success = lifted_pos[2] > 0.12 and drop_err_mm < 35.0
        print("-" * 68)
        print(f"RESULT: {'PASS' if success else 'FAIL'}")

        if save_summary is not None:
            import matplotlib.pyplot as plt

            m = candidate.mask
            eroded = m.copy()
            eroded[1:, :] &= m[:-1, :]
            eroded[:-1, :] &= m[1:, :]
            eroded[:, 1:] &= m[:, :-1]
            eroded[:, :-1] &= m[:, 1:]
            contour = m & ~eroded

            rgb_vis = frame.rgb.copy()
            rgb_vis[contour] = np.array([0, 255, 80], dtype=np.uint8)

            axis_dir = np.array([np.cos(gyaw), np.sin(gyaw), 0.0], dtype=np.float64)
            u_line, v_line = _project_world_segment(
                candidate.position_world - 0.040 * axis_dir,
                candidate.position_world + 0.040 * axis_dir,
                t_world_cam,
                frame.intrinsics.fx,
                frame.intrinsics.fy,
                frame.intrinsics.cx,
                frame.intrinsics.cy,
            )

            fig, axes = plt.subplots(2, 2, figsize=(12, 9))

            axes[0, 0].imshow(rgb_vis)
            axes[0, 0].plot(
                candidate.pixel_center[0],
                candidate.pixel_center[1],
                "o",
                color="yellow",
                markersize=7,
                label="Centroid",
            )
            axes[0, 0].plot(
                u_line,
                v_line,
                "-",
                color="cyan",
                linewidth=2.5,
                label="Grasp Axis",
            )
            axes[0, 0].set_title(
                f"D435 RGB + Segmentation (XY err={xy_err_mm:.1f} mm, Yaw err={yaw_err_deg:.1f}°)"
            )
            axes[0, 0].legend(loc="upper right")
            axes[0, 0].axis("off")

            depth_vis = np.ma.masked_where(frame.depth <= 0.0, frame.depth)
            im_depth = axes[0, 1].imshow(depth_vis, cmap="turbo", vmin=0.25, vmax=0.70)
            axes[0, 1].set_title("D435 Metric Depth (m)")
            axes[0, 1].axis("off")
            fig.colorbar(im_depth, ax=axes[0, 1], fraction=0.046, pad=0.04)

            axes[1, 0].imshow(lift_snapshot)
            axes[1, 0].set_title(f"Overview: Lifted Block (z={lifted_pos[2]:.3f} m)")
            axes[1, 0].axis("off")

            axes[1, 1].imshow(place_snapshot)
            axes[1, 1].set_title(
                f"Overview: Placed on Drop Zone (err={drop_err_mm:.1f} mm)"
            )
            axes[1, 1].axis("off")

            fig.tight_layout()
            save_summary.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_summary, dpi=150)
            plt.close(fig)
            print(f"Saved vision grasp summary figure to: {save_summary}")

        return success
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-x", type=float, default=0.56)
    parser.add_argument("--block-y", type=float, default=-0.14)
    parser.add_argument("--block-yaw-deg", type=float, default=28.0)
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--depth-noise", type=float, default=0.002)
    parser.add_argument("--save-summary", type=Path, default=None)
    args = parser.parse_args()

    ok = run_vision_grasp_demo(
        block_x=args.block_x,
        block_y=args.block_y,
        block_yaw_deg=args.block_yaw_deg,
        randomize=args.randomize,
        seed=args.seed,
        depth_noise=args.depth_noise,
        save_summary=args.save_summary,
    )
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
