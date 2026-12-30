"""robot-sim-lab: Open-source MuJoCo + Python robotics simulation toolkit."""

import os
import sys

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from robot_sim_lab.camera import (
    CameraIntrinsics,
    HardwareRealSenseD435,
    RGBDCamera,
    RGBDFrame,
    SimRealSenseD435,
    compute_world_to_camera_eye_in_hand,
    invert_transform,
    make_transform,
    mujoco_camera_pose_to_optical,
    transform_points,
)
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
from robot_sim_lab.jaka_zu5_grasp import (
    JAKA_ZU5_D435_GRASP_SCENE_PATH,
    JAKA_ZU5_D435_GRIPPER_MODEL_PATH,
    JakaZu5GraspEnv,
)
from robot_sim_lab.jaka_zu5_soft_grasp import (
    JAKA_ZU5_SOFT_GRASP_SCENE_PATH,
    JAKA_ZU5_SOFT_GRIPPER_MODEL_PATH,
    JakaZu5SoftGraspEnv,
)
from robot_sim_lab.vision import (
    FruitEstimate,
    GraspCandidate,
    detect_fruit_center,
    detect_target_grasp_pose,
    segment_red_object,
    wrap_yaw_symmetric,
)

__all__ = [
    "ArmSimEnv",
    "CameraIntrinsics",
    "DEFAULT_ARM_MODEL_PATH",
    "FruitEstimate",
    "GraspCandidate",
    "HardwareRealSenseD435",
    "JAKA_ZU5_D435_GRASP_SCENE_PATH",
    "JAKA_ZU5_D435_GRIPPER_MODEL_PATH",
    "JAKA_ZU5_HOME_QPOS",
    "JAKA_ZU5_MODEL_PATH",
    "JAKA_ZU5_SCENE_PATH",
    "JAKA_ZU5_SOFT_GRASP_SCENE_PATH",
    "JAKA_ZU5_SOFT_GRIPPER_MODEL_PATH",
    "JakaZu5Env",
    "JakaZu5GraspEnv",
    "JakaZu5SoftGraspEnv",
    "RGBDCamera",
    "RGBDFrame",
    "SimRealSenseD435",
    "compute_world_to_camera_eye_in_hand",
    "damped_least_squares_ik",
    "damped_least_squares_pose_ik",
    "detect_fruit_center",
    "detect_target_grasp_pose",
    "invert_transform",
    "make_transform",
    "mujoco_camera_pose_to_optical",
    "rotation_error_world",
    "segment_red_object",
    "top_down_flange_orientation",
    "transform_points",
    "wrap_yaw_symmetric",
]
__version__ = "0.2.0"
