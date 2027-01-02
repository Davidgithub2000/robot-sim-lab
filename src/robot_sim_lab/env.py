"""MuJoCo 6-DOF collaborative robot arm simulation environment."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

from robot_sim_lab.controllers import (
    QPIKConstraints,
    constrained_qp_pose_ik,
    damped_least_squares_ik,
    damped_least_squares_pose_ik,
)

DEFAULT_ARM_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "models" / "six_dof_arm.xml"
)

ARM_JOINT_NAMES: tuple[str, ...] = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
)

ARM_ACTUATOR_NAMES: tuple[str, ...] = (
    "act1",
    "act2",
    "act3",
    "act4",
    "act5",
    "act6",
)

DEFAULT_HOME_QPOS: tuple[float, ...] = (0.0, -0.45, 0.95, -0.50, 0.0, 0.0)


class ArmSimEnv:
    """Configurable MuJoCo wrapper for 6-DOF collaborative arm kinematics & control."""

    def __init__(
        self,
        model_path: str | Path | mujoco.MjSpec | mujoco.MjModel = DEFAULT_ARM_MODEL_PATH,
        ee_site_name: str = "ee_site",
        joint_names: Sequence[str] = ARM_JOINT_NAMES,
        actuator_names: Sequence[str] = ARM_ACTUATOR_NAMES,
        home_qpos: Sequence[float] = DEFAULT_HOME_QPOS,
        gravity_compensation: bool = True,
    ) -> None:
        if isinstance(model_path, mujoco.MjModel):
            self.model_path = Path("<in-memory-MjModel>")
            self.model = model_path
        elif isinstance(model_path, mujoco.MjSpec):
            self.model_path = Path("<composed-MjSpec>")
            self.model = model_path.compile()
        else:
            self.model_path = Path(model_path)
            self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self.gravity_compensation = gravity_compensation
        self.default_home_qpos = np.asarray(home_qpos, dtype=np.float64)

        self.ee_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, ee_site_name
        )
        if self.ee_site_id < 0:
            raise ValueError(f"End-effector site '{ee_site_name}' not found in model.")

        target_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "target_marker"
        )
        self.target_mocap_id = (
            int(self.model.body_mocapid[target_body_id])
            if target_body_id >= 0
            else -1
        )

        joint_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in joint_names
        ]
        if any(jid < 0 for jid in joint_ids):
            raise ValueError(
                f"Missing expected arm joints {list(joint_names)} in {self.model_path}"
            )

        self.arm_joint_ids = np.array(joint_ids, dtype=np.int32)
        self.arm_qpos_ids = self.model.jnt_qposadr[self.arm_joint_ids]
        self.arm_dof_ids = self.model.jnt_dofadr[self.arm_joint_ids]
        self.joint_limits = self.model.jnt_range[self.arm_joint_ids].copy()

        act_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in actuator_names
        ]
        if any(aid < 0 for aid in act_ids):
            raise ValueError(
                f"Missing expected arm actuators {list(actuator_names)} in {self.model_path}"
            )
        self.arm_act_ids = np.array(act_ids, dtype=np.int32)

        self._renderer: mujoco.Renderer | None = None
        self.reset()

    @property
    def n_joints(self) -> int:
        return len(self.arm_joint_ids)

    def reset(
        self,
        qpos: Sequence[float] | None = None,
        target_pos: Sequence[float] | None = None,
    ) -> dict[str, np.ndarray]:
        """Reset simulation state to home configuration (or custom ``qpos``)."""
        mujoco.mj_resetData(self.model, self.data)
        home_q = (
            self.default_home_qpos.copy()
            if qpos is None
            else np.asarray(qpos, dtype=np.float64)
        )
        home_q = np.clip(home_q, self.joint_limits[:, 0], self.joint_limits[:, 1])
        self.data.qpos[self.arm_qpos_ids] = home_q
        self.data.ctrl[self.arm_act_ids] = home_q

        if target_pos is not None:
            self.set_target_marker(target_pos)

        mujoco.mj_forward(self.model, self.data)
        return self.get_obs()

    def set_target_marker(self, target_pos: Sequence[float]) -> None:
        """Update visual target sphere position if present in scene."""
        if self.target_mocap_id >= 0:
            self.data.mocap_pos[self.target_mocap_id] = np.asarray(
                target_pos, dtype=np.float64
            )

    def get_qpos(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos_ids].copy()

    def get_qvel(self) -> np.ndarray:
        return self.data.qvel[self.arm_dof_ids].copy()

    def get_ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.ee_site_id].copy()

    def get_ee_mat(self) -> np.ndarray:
        return self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()

    def get_obs(self) -> dict[str, np.ndarray]:
        return {
            "qpos": self.get_qpos(),
            "qvel": self.get_qvel(),
            "ee_pos": self.get_ee_pos(),
            "ee_mat": self.get_ee_mat(),
        }

    def step(
        self, ctrl: Sequence[float], n_substeps: int = 5
    ) -> dict[str, np.ndarray]:
        """Advance physics simulation with target joint positions ``ctrl``."""
        q_cmd = np.clip(
            np.asarray(ctrl, dtype=np.float64),
            self.joint_limits[:, 0],
            self.joint_limits[:, 1],
        )
        self.data.ctrl[self.arm_act_ids] = q_cmd

        for _ in range(n_substeps):
            if self.gravity_compensation:
                self.data.qfrc_applied[self.arm_dof_ids] = self.data.qfrc_bias[
                    self.arm_dof_ids
                ]
            else:
                self.data.qfrc_applied[self.arm_dof_ids] = 0.0
            mujoco.mj_step(self.model, self.data)

        return self.get_obs()

    def step_ik(
        self,
        target_pos: Sequence[float],
        damping: float = 0.05,
        max_delta: float = 0.12,
        n_substeps: int = 5,
    ) -> dict[str, np.ndarray]:
        """Compute one closed-loop 3D position IK step toward ``target_pos`` and step physics."""
        target = np.asarray(target_pos, dtype=np.float64).reshape(3)
        self.set_target_marker(target)
        dq = damped_least_squares_ik(
            model=self.model,
            data=self.data,
            site_id=self.ee_site_id,
            dof_ids=self.arm_dof_ids,
            target_pos=target,
            damping=damping,
            max_delta=max_delta,
        )
        q_cmd = self.get_qpos() + dq
        return self.step(q_cmd, n_substeps=n_substeps)

    def step_pose_ik(
        self,
        target_pos: Sequence[float],
        target_mat: np.ndarray | None = None,
        rot_weight: float = 0.5,
        damping: float = 0.05,
        max_delta: float = 0.10,
        n_substeps: int = 5,
    ) -> dict[str, np.ndarray]:
        """Compute one closed-loop 6-DOF Pose IK step (position + orientation) and step physics."""
        target = np.asarray(target_pos, dtype=np.float64).reshape(3)
        self.set_target_marker(target)
        dq = damped_least_squares_pose_ik(
            model=self.model,
            data=self.data,
            site_id=self.ee_site_id,
            dof_ids=self.arm_dof_ids,
            target_pos=target,
            target_mat=target_mat,
            rot_weight=rot_weight,
            damping=damping,
            max_delta=max_delta,
        )
        q_cmd = self.get_qpos() + dq
        return self.step(q_cmd, n_substeps=n_substeps)

    def step_qp_pose_ik(
        self,
        target_pos: Sequence[float],
        target_mat: np.ndarray | None = None,
        *,
        rot_weight: float = 0.5,
        damping: float = 0.05,
        max_delta: float = 0.08,
        n_substeps: int = 5,
        constraints: QPIKConstraints | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute one safety-constrained QP-IK step (limits + Z-floor + obstacle avoidance)."""
        target = np.asarray(target_pos, dtype=np.float64).reshape(3)
        self.set_target_marker(target)
        dq = constrained_qp_pose_ik(
            model=self.model,
            data=self.data,
            site_id=self.ee_site_id,
            qpos_ids=self.arm_qpos_ids,
            dof_ids=self.arm_dof_ids,
            joint_limits=self.joint_limits,
            target_pos=target,
            target_mat=target_mat,
            rot_weight=rot_weight,
            damping=damping,
            max_delta=max_delta,
            constraints=constraints,
        )
        q_cmd = self.get_qpos() + dq
        return self.step(q_cmd, n_substeps=n_substeps)

    def render_rgb(
        self,
        width: int = 640,
        height: int = 480,
        camera: str = "overview_cam",
    ) -> np.ndarray:
        """Render an offscreen RGB frame of shape ``(height, width, 3)``."""
        if (
            self._renderer is None
            or self._renderer.width != width
            or self._renderer.height != height
        ):
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
