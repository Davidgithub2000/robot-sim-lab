"""JAKA Zu 5 + Eye-in-Hand RealSense D435 + 2-finger gripper grasping environment."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import mujoco
import numpy as np

from robot_sim_lab.camera import (
    RGBDFrame,
    SimRealSenseD435,
    compute_world_to_camera_eye_in_hand,
    make_transform,
)
from robot_sim_lab.controllers import rotation_error_world
from robot_sim_lab.jaka_zu5 import (
    JAKA_ZU5_DIR,
    JakaZu5Env,
    top_down_flange_orientation,
)

JAKA_ZU5_D435_GRIPPER_MODEL_PATH = JAKA_ZU5_DIR / "jaka_zu5_d435_gripper.xml"
JAKA_ZU5_D435_GRASP_SCENE_PATH = JAKA_ZU5_DIR / "scene_d435_grasp.xml"

GRIPPER_JOINT_NAMES: tuple[str, ...] = (
    "finger_left_joint",
    "finger_right_joint",
)
GRIPPER_ACTUATOR_NAMES: tuple[str, ...] = (
    "act_finger_left",
    "act_finger_right",
)
MAX_FINGER_STROKE_M = 0.0425
DEFAULT_BLOCK_XY = (0.56, -0.14)
DEFAULT_BLOCK_Z = 0.020


class JakaZu5GraspEnv(JakaZu5Env):
    """JAKA Zu 5 environment equipped with Eye-in-Hand RealSense D435 and parallel gripper."""

    def __init__(
        self,
        model_path: str | Path = JAKA_ZU5_D435_GRASP_SCENE_PATH,
        camera_width: int = 640,
        camera_height: int = 480,
        depth_noise_scale: float = 0.0,
        seed: int | None = None,
        gravity_compensation: bool = True,
    ) -> None:
        super().__init__(
            model_path=model_path,
            ee_site_name="grasp_site",
            gravity_compensation=gravity_compensation,
        )

        self.flange_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site"
        )
        if self.flange_site_id < 0:
            raise ValueError("Flange site 'ee_site' not found in model.")

        gripper_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in GRIPPER_JOINT_NAMES
        ]
        if any(jid < 0 for jid in gripper_jids):
            raise ValueError(f"Missing gripper joints {list(GRIPPER_JOINT_NAMES)}")
        self.gripper_joint_ids = np.array(gripper_jids, dtype=np.int32)
        self.gripper_qpos_ids = self.model.jnt_qposadr[self.gripper_joint_ids]

        gripper_aids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in GRIPPER_ACTUATOR_NAMES
        ]
        if any(aid < 0 for aid in gripper_aids):
            raise ValueError(f"Missing gripper actuators {list(GRIPPER_ACTUATOR_NAMES)}")
        self.gripper_act_ids = np.array(gripper_aids, dtype=np.int32)

        self.target_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "target_block"
        )
        block_jid = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "target_block_free"
        )
        self.target_freejoint_qpos_adr = (
            int(self.model.jnt_qposadr[block_jid]) if block_jid >= 0 else -1
        )
        self.target_freejoint_dof_adr = (
            int(self.model.jnt_dofadr[block_jid]) if block_jid >= 0 else -1
        )

        self.camera = SimRealSenseD435(
            model=self.model,
            data=self.data,
            camera_name="d435_cam",
            width=camera_width,
            height=camera_height,
            depth_noise_scale=depth_noise_scale,
            seed=seed,
        )
        self._t_flange_cam = self.camera.get_flange_to_camera_extrinsics(
            self.flange_site_id
        )
        self.reset()

    def reset(
        self,
        qpos: Sequence[float] | None = None,
        target_pos: Sequence[float] | None = None,
        block_xy: Sequence[float] | None = None,
        block_yaw: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Reset arm, open gripper, and optionally place ``target_block`` at ``(x, y, yaw)``."""
        obs = super().reset(qpos=qpos, target_pos=target_pos)
        if not hasattr(self, "gripper_qpos_ids"):
            return obs

        self.data.qpos[self.gripper_qpos_ids] = MAX_FINGER_STROKE_M
        self.set_gripper(1.0)

        if self.target_freejoint_qpos_adr >= 0 and (
            block_xy is not None or block_yaw is not None
        ):
            xy = DEFAULT_BLOCK_XY if block_xy is None else (float(block_xy[0]), float(block_xy[1]))
            yaw = 0.0 if block_yaw is None else float(block_yaw)
            adr = self.target_freejoint_qpos_adr
            self.data.qpos[adr : adr + 3] = np.array(
                [xy[0], xy[1], DEFAULT_BLOCK_Z], dtype=np.float64
            )
            half = 0.5 * yaw
            self.data.qpos[adr + 3 : adr + 7] = np.array(
                [np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64
            )
            if self.target_freejoint_dof_adr >= 0:
                dof = self.target_freejoint_dof_adr
                self.data.qvel[dof : dof + 6] = 0.0

        mujoco.mj_forward(self.model, self.data)
        return self.get_obs()

    def get_flange_pose(self) -> np.ndarray:
        """Return 4x4 ``T_world_flange`` transform from robot forward kinematics."""
        mujoco.mj_kinematics(self.model, self.data)
        return make_transform(
            self.data.site_xmat[self.flange_site_id],
            self.data.site_xpos[self.flange_site_id],
        )

    def get_eye_in_hand_extrinsics(self) -> np.ndarray:
        """Return calibrated rigid 4x4 ``T_flange_cam_opt`` extrinsics."""
        return self._t_flange_cam.copy()

    def get_camera_world_pose_from_fk(self) -> np.ndarray:
        """Compute 4x4 ``T_world_cam_opt`` via flange FK and calibrated extrinsics."""
        return compute_world_to_camera_eye_in_hand(
            self.get_flange_pose(), self._t_flange_cam
        )

    def capture_rgbd(self) -> RGBDFrame:
        """Capture an aligned RGB-D frame from the wrist-mounted D435 camera."""
        return self.camera.get_frame()

    def set_gripper(self, opening: float) -> None:
        """Set normalized gripper opening in ``[0.0, 1.0]`` (0=closed, 1=fully open)."""
        clipped = float(np.clip(opening, 0.0, 1.0))
        stroke = clipped * MAX_FINGER_STROKE_M
        self.data.ctrl[self.gripper_act_ids] = stroke

    def get_gripper_width(self) -> float:
        """Return total distance between fingertip pads in meters."""
        return float(np.sum(self.data.qpos[self.gripper_qpos_ids]))

    def actuate_gripper(
        self,
        opening: float,
        steps: int = 60,
        n_substeps: int = 5,
        on_step: Callable[[], None] | None = None,
    ) -> dict[str, np.ndarray]:
        """Hold current arm joint targets while opening or closing the gripper."""
        self.set_gripper(opening)
        arm_ctrl = self.data.ctrl[self.arm_act_ids].copy()
        obs = self.get_obs()
        for _ in range(steps):
            obs = self.step(arm_ctrl, n_substeps=n_substeps)
            if on_step is not None:
                on_step()
        return obs

    def move_to_pose(
        self,
        target_pos: Sequence[float],
        yaw: float = 0.0,
        steps: int = 320,
        pos_tol: float = 0.004,
        rot_tol_deg: float = 1.5,
        rot_weight: float = 0.5,
        damping: float = 0.04,
        max_delta: float = 0.08,
        n_substeps: int = 5,
        on_step: Callable[[], None] | None = None,
    ) -> dict[str, np.ndarray]:
        """Move ``grasp_site`` smoothly to top-down ``(target_pos, yaw)`` using 6-DOF Pose IK."""
        target = np.asarray(target_pos, dtype=np.float64).reshape(3)
        target_mat = top_down_flange_orientation(yaw=yaw)
        obs = self.get_obs()
        settled = 0
        for _ in range(steps):
            obs = self.step_pose_ik(
                target_pos=target,
                target_mat=target_mat,
                rot_weight=rot_weight,
                damping=damping,
                max_delta=max_delta,
                n_substeps=n_substeps,
            )
            if on_step is not None:
                on_step()
            pos_err = float(np.linalg.norm(target - obs["ee_pos"]))
            rot_err_deg = float(
                np.rad2deg(np.linalg.norm(rotation_error_world(obs["ee_mat"], target_mat)))
            )
            if pos_err <= pos_tol and rot_err_deg <= rot_tol_deg:
                settled += 1
                if settled >= 6:
                    break
            else:
                settled = 0
        return obs

    def get_target_block_pose(self) -> tuple[np.ndarray, float]:
        """Return ground-truth ``(pos_xyz, yaw_rad)`` of ``target_block`` for evaluation."""
        if self.target_freejoint_qpos_adr < 0:
            raise RuntimeError("'target_block_free' joint not found in model.")
        adr = self.target_freejoint_qpos_adr
        pos = self.data.qpos[adr : adr + 3].copy()
        quat = self.data.qpos[adr + 3 : adr + 7].copy()
        mat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mat, quat)
        mat_3x3 = mat.reshape(3, 3)
        yaw = float(np.arctan2(mat_3x3[1, 0], mat_3x3[0, 0]))
        return pos, yaw

    def close(self) -> None:
        self.camera.close()
        super().close()
