"""JAKA Zu 5 + Rotatable 3-Finger Compliant Soft Gripper MuJoCo environment."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import mujoco
import numpy as np

from robot_sim_lab.jaka_zu5 import JAKA_ZU5_DIR
from robot_sim_lab.jaka_zu5_d435 import JakaZu5D435Env

JAKA_ZU5_SOFT_GRIPPER_MODEL_PATH = JAKA_ZU5_DIR / "jaka_zu5_soft_gripper.xml"
JAKA_ZU5_SOFT_GRASP_SCENE_PATH = JAKA_ZU5_DIR / "scene_soft_grasp.xml"

SOFT_FINGER_JOINT_NAMES = tuple(
    f"f{finger}_j{joint}" for finger in range(1, 4) for joint in range(1, 4)
)
SOFT_FINGER_OPEN_QPOS = (-0.22, 0.15, 0.20) * 3
TENDON_CTRL_OPEN = -0.15
TENDON_CTRL_CLOSED = 1.45


class JakaZu5SoftGraspEnv(JakaZu5D435Env):
    """JAKA Zu 5 with three tendon-driven fingers and an independent rotary hub."""

    def __init__(
        self,
        model_path: str | Path | mujoco.MjSpec | mujoco.MjModel = JAKA_ZU5_SOFT_GRASP_SCENE_PATH,
        gravity_compensation: bool = True,
        *,
        tool_prefix: str = "",
        camera_width: int = 640,
        camera_height: int = 480,
        depth_noise_scale: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self._tool_prefix = tool_prefix
        ee_site = f"{tool_prefix}grasp_site" if tool_prefix else "ee_site"
        cam_name = f"{tool_prefix}d435_cam"
        super().__init__(
            model_path=model_path,
            ee_site_name=ee_site,
            flange_site_name="flange_site",
            gravity_compensation=gravity_compensation,
            camera_width=camera_width,
            camera_height=camera_height,
            depth_noise_scale=depth_noise_scale,
            seed=seed,
            camera_name=cam_name,
        )

    def _bind_gripper_handles(self) -> None:
        # Named access fails early if a different gripper XML is supplied.
        p = self._tool_prefix
        model = self.model
        self.gripper_rot_qpos_id = model.joint(f"{p}gripper_rot_joint").qposadr[0]
        self.gripper_rot_act_id = model.actuator(f"{p}act_gripper_rot").id
        self.gripper_close_act_id = model.actuator(f"{p}act_gripper_close").id
        self.soft_tendon_id = model.tendon(f"{p}soft_grasp_tendon").id
        self.gripper_tcp_site_id = model.site(f"{p}gripper_tcp_site").id
        self.finger_qpos_ids = np.array(
            [model.joint(f"{p}{name}").qposadr[0] for name in SOFT_FINGER_JOINT_NAMES]
        )

    def reset(
        self,
        qpos: Sequence[float] | None = None,
        target_pos: Sequence[float] | None = None,
        gripper_close: float = 0.0,
        gripper_rot: float = 0.0,
        fruit_xy: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        # ArmSimEnv invokes reset during construction, once the model is loaded.
        if not hasattr(self, "finger_qpos_ids"):
            self._bind_gripper_handles()
        self._gripper_close_cmd = 0.0
        super().reset(qpos=qpos, target_pos=target_pos)
        self.set_gripper(close=gripper_close, rot_rad=gripper_rot)
        self.data.qpos[self.gripper_rot_qpos_id] = self.data.ctrl[self.gripper_rot_act_id]
        self.data.qpos[self.finger_qpos_ids] = SOFT_FINGER_OPEN_QPOS
        if fruit_xy is not None:
            # Scene initialization only. The controller must locate the fruit from RGB-D.
            self.data.joint("fruit_free").qpos[:2] = np.asarray(fruit_xy).reshape(2)
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs()

    def set_gripper(
        self,
        close: float | None = None,
        rot_rad: float | None = None,
    ) -> None:
        """Set closure (0 open, 1 closed) or axial rotation (rad). Omitted commands persist."""
        if close is not None:
            self._gripper_close_cmd = float(np.clip(close, 0.0, 1.0))
            self.data.ctrl[self.gripper_close_act_id] = (
                TENDON_CTRL_OPEN + self._gripper_close_cmd * (TENDON_CTRL_CLOSED - TENDON_CTRL_OPEN)
            )
        if rot_rad is not None:
            limits = self.model.actuator_ctrlrange[self.gripper_rot_act_id]
            self.data.ctrl[self.gripper_rot_act_id] = np.clip(rot_rad, *limits)

    def get_gripper_state(self) -> dict[str, Any]:
        """Read the actual rotary angle, tendon length and nine phalanx angles."""
        rot_rad = float(self.data.qpos[self.gripper_rot_qpos_id])
        return {
            "rot_rad": rot_rad,
            "rot_deg": float(np.rad2deg(rot_rad)),
            "close_cmd": self._gripper_close_cmd,
            "tendon_length": float(self.data.ten_length[self.soft_tendon_id]),
            "finger_qpos": self.data.qpos[self.finger_qpos_ids].reshape(3, 3),
            "gripper_tcp_mat": self.data.site_xmat[self.gripper_tcp_site_id].reshape(3, 3).copy(),
        }

    def get_body_pose(self, body_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Return world ``(pos_3, mat_3x3)`` of a named scene body (e.g. ``'target_fruit'``)."""
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            raise ValueError(f"Body '{body_name}' not found in MuJoCo model.")
        return (
            self.data.xpos[bid].copy(),
            self.data.xmat[bid].reshape(3, 3).copy(),
        )

    def get_obs(self) -> dict[str, Any]:
        obs = super().get_obs()
        obs["gripper"] = self.get_gripper_state()
        return obs

    def step(
        self,
        ctrl: Sequence[float],
        n_substeps: int = 5,
        gripper_close: float | None = None,
        gripper_rot: float | None = None,
    ) -> dict[str, Any]:
        """Advance physics with arm joint targets plus optional soft gripper closure & rotation."""
        self.set_gripper(close=gripper_close, rot_rad=gripper_rot)
        return super().step(ctrl=ctrl, n_substeps=n_substeps)

    def step_pose_ik(
        self,
        target_pos: Sequence[float],
        target_mat: np.ndarray | None = None,
        rot_weight: float = 0.5,
        damping: float = 0.05,
        max_delta: float = 0.10,
        n_substeps: int = 5,
        gripper_close: float | None = None,
        gripper_rot: float | None = None,
    ) -> dict[str, Any]:
        """Closed-loop 6-DOF arm Pose IK step with simultaneous soft gripper closure & rotation."""
        self.set_gripper(close=gripper_close, rot_rad=gripper_rot)
        return super().step_pose_ik(
            target_pos=target_pos,
            target_mat=target_mat,
            rot_weight=rot_weight,
            damping=damping,
            max_delta=max_delta,
            n_substeps=n_substeps,
        )

    def step_qp_pose_ik(
        self,
        target_pos: Sequence[float],
        target_mat: np.ndarray | None = None,
        *,
        rot_weight: float = 0.5,
        damping: float = 0.05,
        max_delta: float = 0.08,
        n_substeps: int = 5,
        constraints: Any = None,
        gripper_close: float | None = None,
        gripper_rot: float | None = None,
    ) -> dict[str, Any]:
        """Safety-constrained 6-DOF QP-IK step with simultaneous soft gripper closure & rotation."""
        self.set_gripper(close=gripper_close, rot_rad=gripper_rot)
        return super().step_qp_pose_ik(
            target_pos=target_pos,
            target_mat=target_mat,
            rot_weight=rot_weight,
            damping=damping,
            max_delta=max_delta,
            n_substeps=n_substeps,
            constraints=constraints,
        )
