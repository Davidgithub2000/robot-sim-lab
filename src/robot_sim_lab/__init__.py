"""robot-sim-lab: Open-source MuJoCo + Python robotics simulation toolkit."""

import os
import sys

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from robot_sim_lab.controllers import (
    damped_least_squares_ik,
    damped_least_squares_pose_ik,
    rotation_error_world,
)
from robot_sim_lab.env import DEFAULT_ARM_MODEL_PATH, ArmSimEnv
from robot_sim_lab.jaka_zu5 import (
    JAKA_ZU5_HOME_QPOS,
    JAKA_ZU5_MODEL_PATH,
    JAKA_ZU5_SCENE_PATH,
    JakaZu5Env,
    top_down_flange_orientation,
)

__all__ = [
    "ArmSimEnv",
    "DEFAULT_ARM_MODEL_PATH",
    "JAKA_ZU5_HOME_QPOS",
    "JAKA_ZU5_MODEL_PATH",
    "JAKA_ZU5_SCENE_PATH",
    "JakaZu5Env",
    "damped_least_squares_ik",
    "damped_least_squares_pose_ik",
    "rotation_error_world",
    "top_down_flange_orientation",
]
__version__ = "0.2.0"
