"""Unit tests for JAKA Zu 5 + Rotatable 3-Finger Compliant Soft Gripper."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from robot_sim_lab import (
    JAKA_ZU5_SOFT_GRIPPER_MODEL_PATH,
    JakaZu5GraspEnv,
    JakaZu5SoftGraspEnv,
    rotation_error_world,
    top_down_flange_orientation,
)


def test_standalone_jaka_zu5_soft_gripper_xml_compiles() -> None:
    model = mujoco.MjModel.from_xml_path(str(JAKA_ZU5_SOFT_GRIPPER_MODEL_PATH))
    # 6 arm joints + 1 gripper rotary joint + 9 soft finger phalanx joints = 16
    assert model.nq == 16
    # 6 arm servos + 1 rotary servo + 1 differential tendon actuator = 8
    assert model.nu == 8
    assert model.ntendon == 1


def test_jaka_zu5_scene_home_pose_and_no_self_collision() -> None:
    env = JakaZu5SoftGraspEnv()
    obs = env.reset()
    assert env.n_joints == 6
    flange_z = obs["ee_mat"][:, 2]
    assert np.allclose(flange_z, np.array([0.0, 0.0, -1.0]), atol=1e-2)

    allowed_bodies = {"worktable", "workpiece_cube", "target_fruit"}
    for i in range(env.data.ncon):
        c = env.data.contact[i]
        b1 = mujoco.mj_id2name(
            env.model, mujoco.mjtObj.mjOBJ_BODY, env.model.geom_bodyid[c.geom1]
        )
        b2 = mujoco.mj_id2name(
            env.model, mujoco.mjtObj.mjOBJ_BODY, env.model.geom_bodyid[c.geom2]
        )
        assert {b1, b2}.issubset(
            allowed_bodies
        ), f"Unexpected robot/gripper self-collision between {b1} and {b2}"
    env.close()


@pytest.mark.parametrize(
    "target_pos",
    [
        np.array([0.58, 0.15, 0.26]),
        np.array([0.55, -0.18, 0.18]),
        np.array([0.64, 0.00, 0.30]),
    ],
)
def test_jaka_zu5_6dof_pose_ik_accuracy(target_pos: np.ndarray) -> None:
    env = JakaZu5SoftGraspEnv()
    env.reset()
    target_mat = top_down_flange_orientation(yaw=0.0)

    obs = env.get_obs()
    for _ in range(260):
        obs = env.step_pose_ik(
            target_pos=target_pos,
            target_mat=target_mat,
            rot_weight=0.5,
            damping=0.04,
            max_delta=0.08,
            n_substeps=5,
        )

    pos_err = float(np.linalg.norm(target_pos - obs["ee_pos"]))
    rot_err_deg = float(
        np.rad2deg(np.linalg.norm(rotation_error_world(obs["ee_mat"], target_mat)))
    )
    assert pos_err < 0.005, (
        f"JAKA Zu 5 position error {pos_err * 1000:.2f} mm exceeded 5 mm for {target_pos}"
    )
    assert rot_err_deg < 1.0, (
        f"JAKA Zu 5 orientation error {rot_err_deg:.2f} deg exceeded 1.0 deg"
    )
    env.close()


def test_parallel_and_soft_grippers_have_independent_controls() -> None:
    parallel = JakaZu5GraspEnv()
    soft = JakaZu5SoftGraspEnv()
    try:
        parallel.set_gripper(opening=0.4)
        parallel_ctrl = parallel.data.ctrl.copy()
        soft.reset(gripper_close=0.7, gripper_rot=0.5)
        soft_ctrl = soft.data.ctrl.copy()
        np.testing.assert_array_equal(parallel.data.ctrl, parallel_ctrl)
        assert soft.get_gripper_state()["close_cmd"] == pytest.approx(0.7)
        assert soft.get_gripper_state()["rot_rad"] == pytest.approx(0.5)

        parallel.reset()
        assert parallel.get_gripper_width() == pytest.approx(0.085)
        np.testing.assert_array_equal(soft.data.ctrl, soft_ctrl)
        state = soft.reset()["gripper"]
        assert state["close_cmd"] == 0.0
        assert state["rot_rad"] == 0.0
    finally:
        soft.close()
        parallel.close()


def test_soft_gripper_decoupled_rotation_and_symmetric_flexion() -> None:
    env = JakaZu5SoftGraspEnv()
    obs0 = env.reset()
    hold_pos = obs0["ee_pos"].copy()
    hold_mat = top_down_flange_orientation(yaw=0.0)

    # Command +90 deg gripper rotation and 0.75 soft tendon closure in free space
    target_rot = 0.5 * np.pi
    for _ in range(120):
        obs = env.step_pose_ik(
            target_pos=hold_pos,
            target_mat=hold_mat,
            gripper_close=0.75,
            gripper_rot=target_rot,
        )

    g = obs["gripper"]
    # Rotary hub tracks +90 deg while TCP stays anchored within 2 mm
    assert abs(g["rot_deg"] - 90.0) < 1.5
    assert float(np.linalg.norm(obs["ee_pos"] - hold_pos)) < 0.002

    # In free space, all 3 symmetric 120-deg fingers flex identically
    fq = g["finger_qpos"]
    assert np.allclose(fq[0], fq[1], atol=1e-2)
    assert np.allclose(fq[1], fq[2], atol=1e-2)
    assert np.all(fq[:, 0] > 0.0)
    assert np.all(fq.sum(axis=1) > 0.80)
    env.close()


def test_soft_gripper_enveloping_grasp_lift_and_axial_twist() -> None:
    env = JakaZu5SoftGraspEnv()
    env.reset()
    t_mat = top_down_flange_orientation(yaw=0.0)
    fruit_pos0, _ = env.get_body_pose("target_fruit")

    # 1. Hover & descend around target_fruit
    hover = np.array([fruit_pos0[0], fruit_pos0[1], 0.14])
    grasp = np.array([fruit_pos0[0], fruit_pos0[1], 0.036])
    for _ in range(210):
        env.step_pose_ik(hover, t_mat, max_delta=0.08, gripper_close=0.0, gripper_rot=0.0)
    for _ in range(100):
        env.step_pose_ik(grasp, t_mat, max_delta=0.08, gripper_close=0.0, gripper_rot=0.0)

    # 2. Close 3-finger soft tendon gripper & lift to z = 0.20 m
    for k in range(90):
        env.step_pose_ik(
            grasp,
            t_mat,
            max_delta=0.08,
            gripper_close=0.92 * min(1.0, (k + 1) / 55.0),
            gripper_rot=0.0,
        )
    lift = np.array([fruit_pos0[0], fruit_pos0[1], 0.20])
    for _ in range(130):
        env.step_pose_ik(lift, t_mat, max_delta=0.08, gripper_close=0.92, gripper_rot=0.0)

    pos_before_twist, mat_before_twist = env.get_body_pose("target_fruit")
    assert pos_before_twist[2] > 0.18, f"Fruit failed to lift: z={pos_before_twist[2]:.4f}"

    # 3. Rotate gripper axially by +120 deg while airborne
    twist_rad = np.deg2rad(120.0)
    for k in range(120):
        alpha = min(1.0, (k + 1) / 80.0)
        env.step_pose_ik(
            lift,
            t_mat,
            max_delta=0.08,
            gripper_close=0.92,
            gripper_rot=alpha * twist_rad,
        )

    pos_after_twist, mat_after_twist = env.get_body_pose("target_fruit")
    rot_vec_deg = np.rad2deg(rotation_error_world(mat_before_twist, mat_after_twist))

    # Fruit must remain securely held in mid-air AND rotate > 100 deg around vertical axis
    assert pos_after_twist[2] > 0.18, "Fruit slipped/dropped during axial gripper rotation!"
    assert abs(rot_vec_deg[2]) > 100.0, (
        f"Expected >100 deg axial fruit twist, got {rot_vec_deg}"
    )
    env.close()
