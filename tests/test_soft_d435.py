"""Regression tests for the flange-mounted D435 and three-finger grasp."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from robot_sim_lab import JakaZu5SoftGraspEnv, detect_fruit_center


@pytest.fixture(scope="module")
def demo():
    path = Path(__file__).resolve().parents[1] / "examples/jaka_zu5_soft_grasp_demo.py"
    spec = importlib.util.spec_from_file_location("soft_demo", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def env():
    arm = JakaZu5SoftGraspEnv(depth_noise_scale=0.002, seed=11)
    try:
        yield arm
    finally:
        arm.close()


def test_camera_tracks_flange_independently_of_rotary_hub(env, demo):
    env.reset(gripper_rot=1.3)
    env.move_to_pose(demo.OBSERVATION_TCP, yaw=0.25)
    frame = env.capture_rgbd()
    assert frame.rgb.shape == (480, 640, 3)
    assert frame.depth.shape == (480, 640)
    assert env.get_gripper_state()["rot_rad"] == pytest.approx(1.3, abs=0.02)
    np.testing.assert_allclose(
        env.get_camera_world_pose_from_fk(), env.camera.get_world_pose(), atol=1e-6
    )
    np.testing.assert_allclose(
        env.get_eye_in_hand_extrinsics()[:3, 3], [0, -0.085, 0.033], atol=1e-6
    )


@pytest.mark.parametrize("xy", [(0.48, -0.22), (0.62, -0.10), (0.52, -0.12)])
def test_noisy_rgbd_sphere_fit(env, demo, xy):
    env.reset(fruit_xy=xy)
    env.move_to_pose(demo.OBSERVATION_TCP)
    frame = env.capture_rgbd()
    pose = env.get_camera_world_pose_from_fk()
    estimate = detect_fruit_center(frame, pose)
    assert estimate is not None
    actual, _ = env.get_body_pose("target_fruit")
    assert np.linalg.norm(estimate.position_world - actual) < 0.002
    assert estimate.radius == pytest.approx(0.028, abs=0.002)
    assert estimate.fit_rmse < 0.001
    # A red flat patch is not a valid fruit.
    frame.depth.fill(0.38)
    assert detect_fruit_center(frame, pose) is None


def test_missing_depth_aborts_before_descent(env, demo, monkeypatch):
    capture = env.capture_rgbd

    def missing_depth():
        frame = capture()
        frame.depth.fill(0)
        return frame

    monkeypatch.setattr(env, "capture_rgbd", missing_depth)
    assert not demo._run_episode(env)
    np.testing.assert_allclose(env.get_ee_pos(), demo.OBSERVATION_TCP, atol=0.002)
    assert env.get_gripper_state()["close_cmd"] == 0


def test_visible_fruit_outside_pick_zone_aborts(env, demo, capsys):
    env.reset(fruit_xy=(0.70, -0.16))
    assert not demo._run_episode(env)
    assert "outside the pick area" in capsys.readouterr().out
    np.testing.assert_allclose(env.get_ee_pos(), demo.OBSERVATION_TCP, atol=0.002)


def test_vision_guided_twist_and_place_ignores_initial_ground_truth(env, demo, monkeypatch):
    env.reset(fruit_xy=(0.50, -0.20))
    body_pose = env.get_body_pose

    def offset_initial_ground_truth(name):
        pos, mat = body_pose(name)
        if pos[1] < 0 and pos[2] < 0.05:
            pos[0] += 0.10
        return pos, mat

    # An artificial 10 cm error in evaluation data must not steer the grasp.
    monkeypatch.setattr(env, "get_body_pose", offset_initial_ground_truth)
    assert demo._run_episode(env)
    final, _ = body_pose("target_fruit")
    np.testing.assert_allclose(final, [0.58, 0.16, 0.028], atol=0.005)
