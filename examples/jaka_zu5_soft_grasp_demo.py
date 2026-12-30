#!/usr/bin/env python3
"""Locate a fruit with a wrist D435, grasp it with three fingers, twist and place."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import time
from typing import Callable

import numpy as np

from robot_sim_lab import (
    FruitEstimate,
    JakaZu5SoftGraspEnv,
    RGBDFrame,
    detect_fruit_center,
    invert_transform,
    rotation_error_world,
    top_down_flange_orientation,
    transform_points,
)


OBSERVATION_TCP = (0.55, -0.245, 0.36)


def _save_detection(
    directory: Path, frame: RGBDFrame, tf: np.ndarray, fruit: FruitEstimate
) -> None:
    import matplotlib.pyplot as plt

    x, y, z = transform_points(fruit.position_world, invert_transform(tf))[0]
    k = frame.intrinsics
    u, v = k.fx * x / z + k.cx, k.fy * y / z + k.cy
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    axes[0].imshow(frame.rgb)
    axes[0].contour(fruit.mask, levels=[0.5], colors="#00897b", linewidths=1.2)
    axes[0].plot(u, v, "+", color="black", markersize=12, markeredgewidth=2)
    axes[0].set_title("Wrist RGB  /  fitted center")
    depth = np.ma.masked_where(frame.depth <= 0, frame.depth * 1000)
    im = axes[1].imshow(depth, cmap="viridis", vmin=350, vmax=430)
    axes[1].set_title("Aligned depth")
    fig.colorbar(im, ax=axes[1], label="mm", shrink=0.75)
    for ax in axes:
        ax.set_axis_off()
    cx, cy, cz = fruit.position_world * 1000
    fig.suptitle(
        f"Center ({cx:.1f}, {cy:.1f}, {cz:.1f}) mm   |   "
        f"Radius {fruit.radius*1000:.1f} mm   |   Fit RMSE {fruit.fit_rmse*1000:.2f} mm"
    )
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / "stage0_d435.png", dpi=140)
    plt.close(fig)


def _run_episode(
    env: JakaZu5SoftGraspEnv,
    save_gallery: Path | None = None,
    save_plot: Path | None = None,
    on_step: Callable[[], None] | None = None,
) -> bool:
    # Start at the same observation pose for every fruit location.
    env.move_to_pose(OBSERVATION_TCP, pos_tol=0.0003, on_step=on_step)
    frame = env.capture_rgbd()
    tf = env.get_camera_world_pose_from_fk()
    fruit = detect_fruit_center(frame, tf)
    if fruit is None:
        print("RESULT: FAIL (no reliable fruit detection, stopped before approach)")
        return False
    gx, gy, gz = fruit.position_world
    if not (0.44 <= gx <= 0.66 and -0.26 <= gy <= -0.085):
        print("RESULT: FAIL (fruit outside the pick area, stopped before approach)")
        return False
    if save_gallery is not None:
        _save_detection(save_gallery, frame, tf, fruit)

    target_mat = top_down_flange_orientation(yaw=0.0)
    pick_xy = fruit.position_world[:2]
    # The soft finger pads surround the equator with the TCP 8 mm above it.
    grasp_pos = np.array([gx, gy, gz + 0.008])
    place_xy = np.array([0.58, 0.16], dtype=np.float64)

    # Simulator body poses below are used only for scoring and telemetry.
    fruit_pos0, fruit_mat0 = env.get_body_pose("target_fruit")
    error_mm = 1000 * np.linalg.norm(fruit.position_world - fruit_pos0)
    print(
        f"[D435] center={fruit.position_world.round(5)} m | radius={fruit.radius*1000:.2f} mm "
        f"| points={fruit.mask.sum()} | center_err={error_mm:.3f} mm"
    )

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
        if on_step is not None:
            on_step()
        if save_plot is None:
            return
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

    # Stage 2: Vertical descent to the RGB-D-derived TCP height.
    for k in range(110):
        alpha = min(1.0, (k + 1) / 80.0)
        p = (1.0 - alpha) * hover_pick + alpha * grasp_pos
        record_step(p, close_cmd=0.0, rot_cmd=0.0)
    print(f"[Stage 1-2] Open Descent Complete | TCP={np.round(env.get_ee_pos(), 4)} m")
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
    twist_vec_deg = np.rad2deg(rotation_error_world(fruit_mat_before_twist, fruit_mat_after_twist))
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

        axes[0].plot(
            t, [r["tcp_z"] * 1000 for r in telemetry], "--", label="Gripper TCP Z (mm)", lw=1.7
        )
        axes[0].plot(
            t, [r["fruit_z"] * 1000 for r in telemetry], "-", label="Target Fruit Z (mm)", lw=2.0
        )
        axes[0].set_ylabel("Height (mm)")
        axes[0].set_title(
            "JAKA Zu 5 + Rotatable 3-Finger Soft Gripper: Grasp, Twist & Place Telemetry"
        )
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc="upper right")

        axes[1].plot(
            t,
            [r["gripper_rot_deg"] for r in telemetry],
            "--",
            label="Gripper Rotary Command/Angle (deg)",
            lw=1.8,
        )
        axes[1].plot(
            t,
            [r["fruit_twist_deg"] for r in telemetry],
            "-",
            label="Grasped Fruit Axial Rotation (deg)",
            lw=2.0,
        )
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

    success = (
        min(fruit_pos_lifted[2], fruit_pos_twisted[2]) > 0.18
        and abs(-twist_vec_deg[2] - 120.0) < 10.0
        and place_xy_err_mm < 25.0
        and abs(final_fruit_pos[2] - fruit.radius) < 0.005
    )
    print(f"RESULT: {'PASS' if success else 'FAIL'}")
    return bool(success)


class _ViewerClosed(Exception):
    pass


def run_soft_grasp_demo(
    save_gallery: Path | None = None,
    save_plot: Path | None = None,
    *,
    fruit_xy: tuple[float, float] = (0.58, -0.16),
    randomize: bool = False,
    episodes: int = 1,
    seed: int = 42,
    depth_noise: float = 0.002,
    viewer: bool = False,
) -> bool:
    if episodes < 1 or depth_noise < 0:
        raise ValueError("episodes must be positive and depth_noise nonnegative")
    rng = np.random.default_rng(seed)
    passed = 0
    with ExitStack() as stack:
        env = JakaZu5SoftGraspEnv(depth_noise_scale=depth_noise, seed=seed)
        stack.callback(env.close)
        on_step = None
        if viewer:
            import mujoco.viewer

            window = stack.enter_context(mujoco.viewer.launch_passive(env.model, env.data))
            window.cam.lookat[:] = [0.50, 0.0, 0.16]
            window.cam.distance = 1.25
            window.cam.azimuth = 135.0
            window.cam.elevation = -24.0

            def sync() -> None:
                if not window.is_running():
                    raise _ViewerClosed
                window.sync()
                time.sleep(env.model.opt.timestep * 5)

            on_step = sync

        for i in range(episodes):
            xy = rng.uniform([0.48, -0.22], [0.62, -0.10]) if randomize else fruit_xy
            env.reset(fruit_xy=xy)
            print(f"=== Episode {i + 1} ===")
            try:
                passed += _run_episode(
                    env, save_gallery if i == 0 else None, save_plot if i == 0 else None, on_step
                )
            except _ViewerClosed:
                print("Viewer closed. Simulation stopped.")
                return False
    print(f"Passed {passed}/{episodes} vision-guided soft grasps.")
    return passed == episodes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fruit-x", type=float, default=0.58)
    parser.add_argument("--fruit-y", type=float, default=-0.16)
    parser.add_argument("--randomize", action="store_true", help="Randomize fruit XY per episode.")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--depth-noise", type=float, default=0.002)
    parser.add_argument("--viewer", action="store_true", help="Show the live MuJoCo viewer.")
    parser.add_argument(
        "--save-gallery",
        type=Path,
        default=None,
        help="Save D435 detection and four stage renders for the first episode.",
    )
    parser.add_argument(
        "--save-plot",
        type=Path,
        default=None,
        help="Optional path to save grasp/twist/flexion telemetry PNG.",
    )
    args = parser.parse_args(argv)
    ok = run_soft_grasp_demo(
        save_gallery=args.save_gallery,
        save_plot=args.save_plot,
        fruit_xy=(args.fruit_x, args.fruit_y),
        randomize=args.randomize,
        episodes=args.episodes,
        seed=args.seed,
        depth_noise=args.depth_noise,
        viewer=args.viewer,
    )
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
