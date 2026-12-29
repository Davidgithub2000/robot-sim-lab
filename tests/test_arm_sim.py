"""Unit tests for the 6-DOF MuJoCo robot arm simulation environment."""

from __future__ import annotations

import numpy as np
import pytest

from robot_sim_lab import ArmSimEnv


def test_model_loads_and_resets() -> None:
    env = ArmSimEnv()
    obs = env.reset()
    assert env.n_joints == 6
    assert obs["qpos"].shape == (6,)
    assert obs["qvel"].shape == (6,)
    assert obs["ee_pos"].shape == (3,)
    assert np.all(np.isfinite(obs["ee_pos"]))
    env.close()


@pytest.mark.parametrize(
    "target_pos",
    [
        np.array([0.34, 0.12, 0.70]),
        np.array([0.38, -0.10, 0.62]),
        np.array([0.30, 0.00, 0.75]),
    ],
)
def test_closed_loop_ik_reaches_workspace_targets(target_pos: np.ndarray) -> None:
    env = ArmSimEnv()
    env.reset()

    obs = env.get_obs()
    for _ in range(140):
        obs = env.step_ik(target_pos, damping=0.05, max_delta=0.10, n_substeps=5)

    pos_error = float(np.linalg.norm(target_pos - obs["ee_pos"]))
    assert pos_error < 0.010, (
        f"IK failed to converge within 10 mm for target {target_pos}: "
        f"final error = {pos_error * 1000:.2f} mm"
    )
    env.close()
