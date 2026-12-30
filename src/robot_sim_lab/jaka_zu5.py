"""JAKA Zu 5 + Rotatable 3-Finger Compliant Soft Gripper MuJoCo environment."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import mujoco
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

SOFT_FINGER_JOINT_NAMES: tuple[str, ...] = (
    "f1_j1",
    "f1_j2",
    "f1_j3",
    "f2_j1",
    "f2_j2",
    "f2_j3",
    "f3_j1",
    "f3_j2",
    "f3_j3",
)

# Open resting angles for each 3-phalange soft finger: slight proximal flare + natural curve
SOFT_FINGER_OPEN_QPOS: tuple[float, ...] = (
    -0.22,
    0.15,
    0.20,
    -0.22,
    0.15,
    0.20,
    -0.22,
    0.15,
    0.20,
)

# Ready pose: elbow up, 3-finger soft grasp TCP at ~(0.617, 0.114, 0.345) m pointing straight down (-Z)
JAKA_ZU5_HOME_QPOS: tuple[float, ...] = (0.0, 1.25, -1.20, 1.52, 1.5708, 0.0)

# Tendon actuator mapping: normalized close in [0.0, 1.0] -> tendon ctrl in [-0.15, 1.45]
TENDON_CTRL_OPEN: float = -0.15
TENDON_CTRL_CLOSED: float = 1.45


def top_down_flange_orientation(yaw: float = 0.0) -> np.ndarray:
    """Return a 3x3 target rotation matrix with tool +Z pointing straight down (world -Z).

    Args:
        yaw: Arm flange rotation angle (radians) around world Z axis.
    """
    c = float(np.cos(yaw))
    s = float(np.sin(yaw))
    return np.array(
        [
            [c, s, 0.0],
            [s, -c, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )


class JakaZu5Env(ArmSimEnv):
    """MuJoCo simulation wrapper for JAKA Zu 5 equipped with a rotatable 3-finger soft gripper."""

    def __init__(
        self,
        model_path: str | Path = JAKA_ZU5_SCENE_PATH,
        gravity_compensation: bool = True,
    ) -> None:
        self._gripper_close_cmd: float = 0.0
        self._gripper_rot_cmd: float = 0.0
        self.gripper_rot_joint_id: int = -1
        self.gripper_rot_qpos_id: int = -1
        self.gripper_rot_act_id: int = -1
        self.gripper_close_act_id: int = -1
        self.soft_tendon_id: int = -1
        self.gripper_tcp_site_id: int = -1
        self.finger_qpos_ids: np.ndarray = np.array([], dtype=np.int32)

        super().__init__(
            model_path=model_path,
            ee_site_name="ee_site",
            joint_names=JAKA_ZU5_JOINT_NAMES,
            actuator_names=JAKA_ZU5_ACTUATOR_NAMES,
            home_qpos=JAKA_ZU5_HOME_QPOS,
            gravity_compensation=gravity_compensation,
        )

    def _bind_gripper_handles(self) -> None:
        """Bind MuJoCo IDs for the rotatable 3-finger tendon-driven soft gripper."""
        self.gripper_rot_joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "gripper_rot_joint"
        )
        if self.gripper_rot_joint_id >= 0:
            self.gripper_rot_qpos_id = int(
                self.model.jnt_qposadr[self.gripper_rot_joint_id]
            )

        self.gripper_rot_act_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gripper_rot"
        )
        self.gripper_close_act_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gripper_close"
        )
        self.soft_tendon_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_TENDON, "soft_grasp_tendon"
        )
        self.gripper_tcp_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper_tcp_site"
        )

        f_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in SOFT_FINGER_JOINT_NAMES
        ]
        if all(jid >= 0 for jid in f_jids):
            self.finger_qpos_ids = self.model.jnt_qposadr[
                np.array(f_jids, dtype=np.int32)
            ]

    @staticmethod
    def _close_to_tendon_ctrl(close: float) -> float:
        alpha = float(np.clip(close, 0.0, 1.0))
        return TENDON_CTRL_OPEN + alpha * (TENDON_CTRL_CLOSED - TENDON_CTRL_OPEN)

    def _apply_gripper_ctrl(self) -> None:
        if self.gripper_rot_act_id >= 0:
            rot_lim = self.model.actuator_ctrlrange[self.gripper_rot_act_id]
            self.data.ctrl[self.gripper_rot_act_id] = float(
                np.clip(self._gripper_rot_cmd, rot_lim[0], rot_lim[1])
            )
        if self.gripper_close_act_id >= 0:
            self.data.ctrl[self.gripper_close_act_id] = self._close_to_tendon_ctrl(
                self._gripper_close_cmd
            )

    def reset(
        self,
        qpos: Sequence[float] | None = None,
        target_pos: Sequence[float] | None = None,
        gripper_close: float = 0.0,
        gripper_rot: float = 0.0,
    ) -> dict[str, Any]:
        """Reset JAKA Zu 5 arm and rotatable 3-finger soft gripper to open ready state."""
        if self.gripper_rot_joint_id < 0:
            self._bind_gripper_handles()

        mujoco.mj_resetData(self.model, self.data)
        home_q = (
            self.default_home_qpos.copy()
            if qpos is None
            else np.asarray(qpos, dtype=np.float64)
        )
        home_q = np.clip(home_q, self.joint_limits[:, 0], self.joint_limits[:, 1])
        self.data.qpos[self.arm_qpos_ids] = home_q
        self.data.ctrl[self.arm_act_ids] = home_q

        if self.gripper_rot_qpos_id >= 0:
            self.data.qpos[self.gripper_rot_qpos_id] = float(gripper_rot)
        if len(self.finger_qpos_ids) == 9:
            self.data.qpos[self.finger_qpos_ids] = np.asarray(
                SOFT_FINGER_OPEN_QPOS, dtype=np.float64
            )

        self._gripper_close_cmd = float(np.clip(gripper_close, 0.0, 1.0))
        self._gripper_rot_cmd = float(gripper_rot)
        self._apply_gripper_ctrl()

        if target_pos is not None:
            self.set_target_marker(target_pos)

        mujoco.mj_forward(self.model, self.data)
        return self.get_obs()

    def set_gripper(
        self,
        close: float | None = None,
        rot_rad: float | None = None,
    ) -> None:
        """Update persistent soft gripper closure ``[0, 1]`` and/or axial rotation (radians)."""
        if close is not None:
            self._gripper_close_cmd = float(np.clip(close, 0.0, 1.0))
        if rot_rad is not None:
            self._gripper_rot_cmd = float(rot_rad)
        self._apply_gripper_ctrl()

    def get_gripper_state(self) -> dict[str, Any]:
        """Return live rotary angle, tendon displacement, and 3x3 phalanx flexion angles."""
        rot_rad = (
            float(self.data.qpos[self.gripper_rot_qpos_id])
            if self.gripper_rot_qpos_id >= 0
            else 0.0
        )
        tendon_len = (
            float(self.data.ten_length[self.soft_tendon_id])
            if self.soft_tendon_id >= 0
            else 0.0
        )
        finger_qpos = (
            self.data.qpos[self.finger_qpos_ids].reshape(3, 3).copy()
            if len(self.finger_qpos_ids) == 9
            else np.zeros((3, 3), dtype=np.float64)
        )
        tcp_mat = (
            self.data.site_xmat[self.gripper_tcp_site_id].reshape(3, 3).copy()
            if self.gripper_tcp_site_id >= 0
            else self.get_ee_mat()
        )
        return {
            "rot_rad": rot_rad,
            "rot_deg": float(np.rad2deg(rot_rad)),
            "close_cmd": self._gripper_close_cmd,
            "tendon_length": tendon_len,
            "finger_qpos": finger_qpos,
            "gripper_tcp_mat": tcp_mat,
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
