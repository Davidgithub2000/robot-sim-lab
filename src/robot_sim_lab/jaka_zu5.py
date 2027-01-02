"""JAKA Zu 5 (6-DOF collaborative robot arm) MuJoCo simulation environment."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from robot_sim_lab.env import ArmSimEnv

JAKA_ZU5_DIR = Path(__file__).resolve().parents[2] / "models" / "jaka_zu5"
JAKA_ZU5_MODEL_PATH = JAKA_ZU5_DIR / "jaka_zu5.xml"
JAKA_ZU5_SCENE_PATH = JAKA_ZU5_DIR / "scene.xml"

JAKA_ZU5_JOINT_NAMES: tuple[str, ...] = (
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
)

JAKA_ZU5_ACTUATOR_NAMES: tuple[str, ...] = (
    "act_1",
    "act_2",
    "act_3",
    "act_4",
    "act_5",
    "act_6",
)

# Ready pose: elbow up, tool flange at ~(0.617, 0.114, 0.440) m pointing straight down (-Z)
JAKA_ZU5_HOME_QPOS: tuple[float, ...] = (0.0, 1.25, -1.20, 1.52, 1.5708, 0.0)


def top_down_flange_orientation(yaw: float = 0.0) -> np.ndarray:
    """Return a 3x3 target rotation matrix with flange +Z pointing straight down (world -Z).

    Args:
        yaw: Rotation angle (radians) around world Z axis.
    """
    c = float(np.cos(yaw))
    s = float(np.sin(yaw))
    # Columns are flange X, Y, Z axes in world coordinates (det = +1)
    return np.array(
        [
            [c, s, 0.0],
            [s, -c, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )


class JakaZu5Env(ArmSimEnv):
    """MuJoCo simulation wrapper tailored for the JAKA Zu 5 collaborative robot arm."""

    def __init__(
        self,
        model_path: str | Path | object = JAKA_ZU5_SCENE_PATH,
        ee_site_name: str = "ee_site",
        gravity_compensation: bool = True,
    ) -> None:
        super().__init__(
            model_path=model_path,
            ee_site_name=ee_site_name,
            joint_names=JAKA_ZU5_JOINT_NAMES,
            actuator_names=JAKA_ZU5_ACTUATOR_NAMES,
            home_qpos=JAKA_ZU5_HOME_QPOS,
            gravity_compensation=gravity_compensation,
        )
