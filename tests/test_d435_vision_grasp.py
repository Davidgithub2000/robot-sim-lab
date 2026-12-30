"""Unit and end-to-end tests for Eye-in-Hand RealSense D435 vision-guided grasping."""

from __future__ import annotations

import sys

import mujoco
import numpy as np
import pytest

from robot_sim_lab import (
    JAKA_ZU5_D435_GRIPPER_MODEL_PATH,
    HardwareRealSenseD435,
    JakaZu5GraspEnv,
    RGBDCamera,
    detect_target_grasp_pose,
    wrap_yaw_symmetric,
)


def test_d435_gripper_model_compiles_and_no_self_collision() -> None:
    model = mujoco.MjModel.from_xml_path(str(JAKA_ZU5_D435_GRIPPER_MODEL_PATH))
    assert model.nq == 8
    assert model.nu == 8
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "d435_cam") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "grasp_site") >= 0

    env = JakaZu5GraspEnv()
    try:
        env.reset()
        for i in range(env.data.ncon):
            c = env.data.contact[i]
            b1 = mujoco.mj_id2name(
                env.model, mujoco.mjtObj.mjOBJ_BODY, env.model.geom_bodyid[c.geom1]
            )
            b2 = mujoco.mj_id2name(
                env.model, mujoco.mjtObj.mjOBJ_BODY, env.model.geom_bodyid[c.geom2]
            )
            assert "target_block" in {b1, b2}, f"Unexpected collision between {b1} and {b2}"
    finally:
        env.close()


def test_sim_d435_frame_and_eye_in_hand_fk_alignment() -> None:
    env = JakaZu5GraspEnv()
    try:
        env.reset()
        env.move_to_pose([0.56, -0.05, 0.44], yaw=0.25, steps=320)
        frame = env.capture_rgbd()

        assert frame.rgb.shape == (480, 640, 3)
        assert frame.rgb.dtype == np.uint8
        assert frame.depth.shape == (480, 640)
        assert frame.depth.dtype == np.float32
        assert np.all(np.isfinite(frame.depth))
        assert np.any(frame.depth > 0.2)

        t_fk = env.get_camera_world_pose_from_fk()
        t_gt = env.camera.get_world_pose()
        assert np.allclose(t_fk, t_gt, atol=1e-5)
    finally:
        env.close()


@pytest.mark.parametrize(
    ("block_xy", "block_yaw"),
    [
        ((0.56, -0.14), 0.45),
        ((0.50, -0.06), -0.60),
    ],
)
def test_d435_vision_4dof_pose_estimation(
    block_xy: tuple[float, float],
    block_yaw: float,
) -> None:
    env = JakaZu5GraspEnv(depth_noise_scale=0.001, seed=7)
    try:
        env.reset(block_xy=block_xy, block_yaw=block_yaw)
        gt_pos, gt_yaw = env.get_target_block_pose()

        env.move_to_pose([0.56, -0.05, 0.44], yaw=0.0, steps=320)
        frame = env.capture_rgbd()
        t_world_cam = env.get_camera_world_pose_from_fk()

        candidate = detect_target_grasp_pose(frame, t_world_cam)
        assert candidate is not None

        xy_err_m = float(np.linalg.norm(candidate.position_world[:2] - gt_pos[:2]))
        z_err_m = float(abs(candidate.position_world[2] - gt_pos[2]))
        expected_grasp_yaw = wrap_yaw_symmetric(gt_yaw + 0.5 * np.pi)
        yaw_err_deg = float(
            np.rad2deg(abs(wrap_yaw_symmetric(candidate.yaw - expected_grasp_yaw)))
        )

        assert xy_err_m < 0.008, f"XY error {xy_err_m * 1000:.2f} mm >= 8 mm"
        assert z_err_m < 0.005, f"Z error {z_err_m * 1000:.2f} mm >= 5 mm"
        assert yaw_err_deg < 5.0, f"Yaw error {yaw_err_deg:.2f} deg >= 5 deg"
    finally:
        env.close()


def test_d435_vision_guided_pick_and_place() -> None:
    env = JakaZu5GraspEnv(depth_noise_scale=0.001, seed=123)
    try:
        env.reset(block_xy=(0.55, -0.13), block_yaw=0.52)
        env.move_to_pose([0.56, -0.05, 0.44], yaw=0.0, steps=320)

        frame = env.capture_rgbd()
        t_world_cam = env.get_camera_world_pose_from_fk()
        candidate = detect_target_grasp_pose(frame, t_world_cam)
        assert candidate is not None

        gx, gy, gz = candidate.position_world
        gyaw = candidate.yaw

        env.move_to_pose([gx, gy, gz + 0.12], yaw=gyaw, steps=320, max_delta=0.06)
        env.move_to_pose([gx, gy, gz + 0.002], yaw=gyaw, steps=240, max_delta=0.035)
        env.actuate_gripper(opening=0.22, steps=80)

        env.move_to_pose([gx, gy, gz + 0.16], yaw=gyaw, steps=240, max_delta=0.035)
        lifted_pos, _ = env.get_target_block_pose()
        assert lifted_pos[2] > 0.12, f"Block was not lifted cleanly: z={lifted_pos[2]:.3f}"

        drop_xy = np.array([0.56, 0.24], dtype=np.float64)
        env.move_to_pose([drop_xy[0], drop_xy[1], gz + 0.16], yaw=0.0, steps=320, max_delta=0.04)
        env.move_to_pose([drop_xy[0], drop_xy[1], gz + 0.012], yaw=0.0, steps=220, max_delta=0.035)
        env.actuate_gripper(opening=1.0, steps=60)
        env.move_to_pose([drop_xy[0], drop_xy[1], gz + 0.18], yaw=0.0, steps=200, max_delta=0.05)

        final_pos, _ = env.get_target_block_pose()
        drop_err_m = float(np.linalg.norm(final_pos[:2] - drop_xy))
        assert drop_err_m < 0.035, f"Placed block too far from drop zone: {drop_err_m * 1000:.2f} mm"
    finally:
        env.close()


def test_hardware_realsense_d435_requires_pyrealsense2(monkeypatch: pytest.MonkeyPatch) -> None:
    assert issubclass(HardwareRealSenseD435, RGBDCamera)
    monkeypatch.setitem(sys.modules, "pyrealsense2", None)
    with pytest.raises(ImportError, match="pyrealsense2"):
        HardwareRealSenseD435()
