"""Unit tests for the JAKA Zu 5 MuJoCo model and 6-DOF Pose IK controller."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from robot_sim_lab import (
    JAKA_ZU5_MODEL_PATH,
    JakaZu5Env,
    rotation_error_world,
    top_down_flange_orientation,
)


def test_standalone_jaka_zu5_xml_compiles() -> None:
    model = mujoco.MjModel.from_xml_path(str(JAKA_ZU5_MODEL_PATH))
    assert model.nq == 6
    assert model.nu == 6


def test_jaka_zu5_scene_home_pose_and_no_self_collision() -> None:
    env = JakaZu5Env()
    obs = env.reset()
    assert env.n_joints == 6
    # At home pose, tool flange +Z points straight down (0, 0, -1)
    flange_z = obs["ee_mat"][:, 2]
    assert np.allclose(flange_z, np.array([0.0, 0.0, -1.0]), atol=1e-2)

    # Ensure zero arm self-collisions (only contact allowed is workpiece_cube on table)
    for i in range(env.data.ncon):
        c = env.data.contact[i]
        b1 = mujoco.mj_id2name(
            env.model, mujoco.mjtObj.mjOBJ_BODY, env.model.geom_bodyid[c.geom1]
        )
        b2 = mujoco.mj_id2name(
            env.model, mujoco.mjtObj.mjOBJ_BODY, env.model.geom_bodyid[c.geom2]
        )
        pair = {b1, b2}
        assert "workpiece_cube" in pair, f"Unexpected arm collision between {b1} and {b2}"
    env.close()


@pytest.mark.parametrize(
    "target_pos",
    [
        np.array([0.58, 0.15, 0.30]),
        np.array([0.55, -0.18, 0.22]),
        np.array([0.65, 0.00, 0.35]),
    ],
)
def test_jaka_zu5_6dof_pose_ik_accuracy(target_pos: np.ndarray) -> None:
    env = JakaZu5Env()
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
