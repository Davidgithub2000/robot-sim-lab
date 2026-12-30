#!/usr/bin/env python3
"""Eye-in-Hand RealSense D435 vision-guided 4-DOF grasping demo on JAKA Zu 5."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

from robot_sim_lab import (
    GraspCandidate,
    JakaZu5GraspEnv,
    RGBDFrame,
    detect_target_grasp_pose,
    invert_transform,
    transform_points,
    wrap_yaw_symmetric,
)

DROP_ZONE_XY = np.array([0.56, 0.24], dtype=np.float64)
OBSERVE_POS = np.array([0.56, -0.05, 0.44], dtype=np.float64)
GIF_PANEL_WIDTH = 384
GIF_PANEL_HEIGHT = 288
GIF_CAPTURE_STRIDE = 8


class _ViewerClosed(Exception):
    """Internal signal raised when the interactive MuJoCo viewer window closes."""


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


def _annotate_d435_rgb(
    frame: RGBDFrame,
    candidate: GraspCandidate,
    t_world_cam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw green segmentation contour and return ``(rgb_vis, u_line, v_line)``."""
    m = candidate.mask
    eroded = m.copy()
    eroded[1:, :] &= m[:-1, :]
    eroded[:-1, :] &= m[1:, :]
    eroded[:, 1:] &= m[:, :-1]
    eroded[:, :-1] &= m[:, 1:]
    contour = m & ~eroded

    rgb_vis = frame.rgb.copy()
    rgb_vis[contour] = np.array([0, 255, 80], dtype=np.uint8)

    axis_dir = np.array(
        [np.cos(candidate.yaw), np.sin(candidate.yaw), 0.0], dtype=np.float64
    )
    u_line, v_line = _project_world_segment(
        candidate.position_world - 0.040 * axis_dir,
        candidate.position_world + 0.040 * axis_dir,
        t_world_cam,
        frame.intrinsics.fx,
        frame.intrinsics.fy,
        frame.intrinsics.cx,
        frame.intrinsics.cy,
    )
    return rgb_vis, u_line, v_line


def _compose_dual_view_frame(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
) -> np.ndarray:
    """Combine overview and wrist D435 panels side-by-side with a dark divider."""
    divider = np.full((GIF_PANEL_HEIGHT, 4, 3), 30, dtype=np.uint8)
    return np.hstack([left_rgb, divider, right_rgb])


def _capture_dual_view_frame(env: JakaZu5GraspEnv) -> np.ndarray:
    overview = env.render_rgb(
        width=GIF_PANEL_WIDTH, height=GIF_PANEL_HEIGHT, camera="overview_cam"
    )
    wrist = env.render_rgb(
        width=GIF_PANEL_WIDTH, height=GIF_PANEL_HEIGHT, camera="d435_cam"
    )
    return _compose_dual_view_frame(overview, wrist)


def _render_vision_lock_panel(
    frame: RGBDFrame,
    candidate: GraspCandidate,
    t_world_cam: np.ndarray,
) -> np.ndarray:
    """Render an annotated wrist D435 panel resized to ``GIF_PANEL_WIDTH x GIF_PANEL_HEIGHT``."""
    from PIL import Image, ImageDraw

    rgb_vis, u_line, v_line = _annotate_d435_rgb(frame, candidate, t_world_cam)
    img = Image.fromarray(rgb_vis)
    draw = ImageDraw.Draw(img)
    draw.line(
        [(float(u_line[0]), float(v_line[0])), (float(u_line[1]), float(v_line[1]))],
        fill=(0, 240, 255),
        width=4,
    )
    cx, cy = candidate.pixel_center
    r = 6
    draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], fill=(255, 235, 0))
    resized = img.resize(
        (GIF_PANEL_WIDTH, GIF_PANEL_HEIGHT), Image.Resampling.BILINEAR
    )
    return np.asarray(resized, dtype=np.uint8)


def _sleep_viewer(viewer: object | None, duration_s: float) -> None:
    if viewer is None or duration_s <= 0.0:
        return
    end = time.perf_counter() + duration_s
    while time.perf_counter() < end:
        if not viewer.is_running():  # type: ignore[attr-defined]
            raise _ViewerClosed()
        viewer.sync()  # type: ignore[attr-defined]
        time.sleep(0.02)


def _save_gif_frames(gif_frames: list[np.ndarray], save_gif: Path, gif_fps: int) -> None:
    from PIL import Image

    if not gif_frames:
        return
    save_gif.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [Image.fromarray(frame) for frame in gif_frames]
    duration_ms = max(20, int(round(1000.0 / max(1, gif_fps))))
    pil_frames[0].save(
        save_gif,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    print(f"Saved animated GIF ({len(pil_frames)} frames) to: {save_gif}")


def _save_summary_figure(
    save_summary: Path,
    frame: RGBDFrame,
    candidate: GraspCandidate,
    t_world_cam: np.ndarray,
    xy_err_mm: float,
    yaw_err_deg: float,
    lift_snapshot: np.ndarray,
    lifted_z: float,
    place_snapshot: np.ndarray,
    drop_err_mm: float,
) -> None:
    import matplotlib.pyplot as plt

    rgb_vis, u_line, v_line = _annotate_d435_rgb(frame, candidate, t_world_cam)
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
    axes[1, 0].set_title(f"Overview: Lifted Block (z={lifted_z:.3f} m)")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(place_snapshot)
    axes[1, 1].set_title(f"Overview: Placed on Drop Zone (err={drop_err_mm:.1f} mm)")
    axes[1, 1].axis("off")

    fig.tight_layout()
    save_summary.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_summary, dpi=150)
    plt.close(fig)
    print(f"Saved vision grasp summary figure to: {save_summary}")


def _run_episode(
    env: JakaZu5GraspEnv,
    block_x: float,
    block_y: float,
    block_yaw_deg: float,
    episode_idx: int,
    viewer_handle: object | None,
    speed: float,
    gif_frames: list[np.ndarray] | None,
    save_summary: Path | None,
) -> bool:
    env.reset(
        block_xy=(block_x, block_y),
        block_yaw=float(np.deg2rad(block_yaw_deg)),
    )
    gt_pos, gt_yaw = env.get_target_block_pose()
    print(f"=== Episode {episode_idx + 1} ===")
    print(
        f"Ground-Truth Block: pos={np.round(gt_pos, 4)} m | "
        f"yaw={np.rad2deg(gt_yaw):.1f} deg"
    )
    print("-" * 68)

    sim_dt = 5.0 * float(env.model.opt.timestep)
    step_counter = [0]
    last_step_time = [time.perf_counter()]

    def on_step() -> None:
        step_counter[0] += 1
        if gif_frames is not None and (step_counter[0] % GIF_CAPTURE_STRIDE == 0):
            gif_frames.append(_capture_dual_view_frame(env))
        if viewer_handle is not None:
            if not viewer_handle.is_running():  # type: ignore[attr-defined]
                raise _ViewerClosed()
            viewer_handle.sync()  # type: ignore[attr-defined]
            if speed > 0.0:
                target_dt = sim_dt / speed
                elapsed = time.perf_counter() - last_step_time[0]
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)
            last_step_time[0] = time.perf_counter()

    if viewer_handle is not None:
        viewer_handle.sync()  # type: ignore[attr-defined]
    if gif_frames is not None:
        gif_frames.append(_capture_dual_view_frame(env))

    # 1. Move to Eye-in-Hand observation pose
    env.move_to_pose(OBSERVE_POS, yaw=0.0, steps=320, max_delta=0.08, on_step=on_step)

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

    if gif_frames is not None:
        overview_obs = env.render_rgb(
            width=GIF_PANEL_WIDTH, height=GIF_PANEL_HEIGHT, camera="overview_cam"
        )
        lock_panel = _render_vision_lock_panel(frame, candidate, t_world_cam)
        lock_frame = _compose_dual_view_frame(overview_obs, lock_panel)
        gif_frames.extend([lock_frame] * 8)

    _sleep_viewer(viewer_handle, 0.4 / max(speed, 0.25))

    # 4. Execute Pick & Place using ONLY vision-estimated 4-DOF pose
    gx, gy, gz = candidate.position_world
    gyaw = candidate.yaw

    env.move_to_pose(
        [gx, gy, gz + 0.12], yaw=gyaw, steps=320, max_delta=0.06, on_step=on_step
    )
    env.move_to_pose(
        [gx, gy, gz + 0.002], yaw=gyaw, steps=240, max_delta=0.035, on_step=on_step
    )
    env.actuate_gripper(opening=0.22, steps=80, on_step=on_step)

    env.move_to_pose(
        [gx, gy, gz + 0.16], yaw=gyaw, steps=240, max_delta=0.035, on_step=on_step
    )
    lifted_pos, _ = env.get_target_block_pose()
    lift_snapshot = (
        env.render_rgb(width=960, height=720, camera="overview_cam")
        if save_summary is not None
        else None
    )
    print(f"[Grasp] Lifted block height z={lifted_pos[2]:.3f} m")

    # Transport to drop zone and place
    dx, dy = float(DROP_ZONE_XY[0]), float(DROP_ZONE_XY[1])
    env.move_to_pose(
        [dx, dy, gz + 0.16], yaw=0.0, steps=320, max_delta=0.04, on_step=on_step
    )
    env.move_to_pose(
        [dx, dy, gz + 0.012], yaw=0.0, steps=220, max_delta=0.035, on_step=on_step
    )
    env.actuate_gripper(opening=1.0, steps=60, on_step=on_step)
    env.move_to_pose(
        [dx, dy, gz + 0.18], yaw=0.0, steps=200, max_delta=0.05, on_step=on_step
    )

    if gif_frames is not None:
        gif_frames.extend([_capture_dual_view_frame(env)] * 12)

    final_pos, _ = env.get_target_block_pose()
    drop_err_mm = float(np.linalg.norm(final_pos[:2] - DROP_ZONE_XY) * 1000.0)
    print(
        f"[Place] Final block pos={np.round(final_pos, 4)} m | "
        f"drop_zone_err={drop_err_mm:.2f} mm"
    )

    success = lifted_pos[2] > 0.12 and drop_err_mm < 35.0
    print("-" * 68)
    print(f"RESULT: {'PASS' if success else 'FAIL'}")

    if save_summary is not None and lift_snapshot is not None:
        place_snapshot = env.render_rgb(width=960, height=720, camera="overview_cam")
        _save_summary_figure(
            save_summary=save_summary,
            frame=frame,
            candidate=candidate,
            t_world_cam=t_world_cam,
            xy_err_mm=xy_err_mm,
            yaw_err_deg=yaw_err_deg,
            lift_snapshot=lift_snapshot,
            lifted_z=float(lifted_pos[2]),
            place_snapshot=place_snapshot,
            drop_err_mm=drop_err_mm,
        )

    _sleep_viewer(viewer_handle, 0.8 / max(speed, 0.25))
    return success


def run_vision_grasp_demo(
    block_x: float = 0.56,
    block_y: float = -0.14,
    block_yaw_deg: float = 28.0,
    randomize: bool = False,
    seed: int = 42,
    depth_noise: float = 0.002,
    save_summary: Path | None = None,
    viewer: bool = False,
    speed: float = 1.0,
    loop: bool = False,
    episodes: int = 1,
    save_gif: Path | None = None,
    gif_fps: int = 16,
) -> bool:
    rng = np.random.default_rng(seed)
    env = JakaZu5GraspEnv(depth_noise_scale=depth_noise, seed=seed)
    gif_frames: list[np.ndarray] | None = [] if save_gif is not None else None
    all_passed = True

    print("JAKA Zu 5 + Eye-in-Hand RealSense D435 Vision Grasp Demo")
    viewer_cm = None
    viewer_handle = None
    try:
        if viewer:
            import mujoco.viewer

            viewer_cm = mujoco.viewer.launch_passive(env.model, env.data)
            viewer_handle = viewer_cm.__enter__()
            viewer_handle.cam.lookat[:] = [0.45, 0.02, 0.16]
            viewer_handle.cam.distance = 1.45
            viewer_handle.cam.azimuth = 135.0
            viewer_handle.cam.elevation = -24.0

        ep_idx = 0
        while loop or ep_idx < max(1, episodes):
            if randomize:
                cur_x = float(rng.uniform(0.49, 0.60))
                cur_y = float(rng.uniform(-0.18, -0.07))
                cur_yaw_deg = float(rng.uniform(-75.0, 75.0))
            else:
                cur_x, cur_y, cur_yaw_deg = block_x, block_y, block_yaw_deg

            ep_summary = save_summary if ep_idx == 0 else None
            ok = _run_episode(
                env=env,
                block_x=cur_x,
                block_y=cur_y,
                block_yaw_deg=cur_yaw_deg,
                episode_idx=ep_idx,
                viewer_handle=viewer_handle,
                speed=speed,
                gif_frames=gif_frames,
                save_summary=ep_summary,
            )
            all_passed = all_passed and ok
            ep_idx += 1

        if gif_frames is not None and save_gif is not None:
            _save_gif_frames(gif_frames, save_gif=save_gif, gif_fps=gif_fps)

        if viewer_handle is not None and not loop:
            print("Demo finished. Close the MuJoCo viewer window (or press Ctrl+C) to exit.")
            while viewer_handle.is_running():
                viewer_handle.sync()
                time.sleep(0.02)

        return all_passed
    except (_ViewerClosed, KeyboardInterrupt):
        print("\nDemo stopped by user.")
        if gif_frames is not None and save_gif is not None and gif_frames:
            _save_gif_frames(gif_frames, save_gif=save_gif, gif_fps=gif_fps)
        return all_passed
    finally:
        if viewer_cm is not None:
            viewer_cm.__exit__(None, None, None)
        env.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-x", type=float, default=0.56)
    parser.add_argument("--block-y", type=float, default=-0.14)
    parser.add_argument("--block-yaw-deg", type=float, default=28.0)
    parser.add_argument(
        "--randomize",
        action="store_true",
        help="Randomize block position and yaw for each episode.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--depth-noise", type=float, default=0.002)
    parser.add_argument("--save-summary", type=Path, default=None)
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Open live interactive MuJoCo 3D window and play the pick-and-place animation.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Real-time playback speed multiplier in --viewer mode (default: 1.0).",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Continuously run episodes until viewer closes or Ctrl+C.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Number of episodes to run when --loop is not set (default: 1).",
    )
    parser.add_argument(
        "--save-gif",
        type=Path,
        default=None,
        help="Optional path to record dual-view (overview + wrist D435) animated GIF.",
    )
    parser.add_argument(
        "--gif-fps",
        type=int,
        default=16,
        help="Frame rate for --save-gif (default: 16).",
    )
    args = parser.parse_args(argv)

    ok = run_vision_grasp_demo(
        block_x=args.block_x,
        block_y=args.block_y,
        block_yaw_deg=args.block_yaw_deg,
        randomize=args.randomize,
        seed=args.seed,
        depth_noise=args.depth_noise,
        save_summary=args.save_summary,
        viewer=args.viewer,
        speed=args.speed,
        loop=args.loop,
        episodes=args.episodes,
        save_gif=args.save_gif,
        gif_fps=args.gif_fps,
    )
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
