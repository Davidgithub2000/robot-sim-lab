"""Unified Sim-to-Real Hardware Abstraction Layer (HAL) for JAKA Zu 5 + Grippers.

Inspired by ``ros2_control``'s ``HardwareInterface``: high-level perception and manipulation
pipelines interact exclusively with ``JakaRobotDriver`` (and ``RGBDCamera``), enabling zero-code
switching between MuJoCo physics (``SimJakaDriver``) and a physical JAKA Zu 5 controller via
JAKA's official ``jkrc`` Python SDK (``HardwareJakaSdkDriver``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import time
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from robot_sim_lab.controllers import QPIKConstraints, rotation_error_world
from robot_sim_lab.env import ArmSimEnv
from robot_sim_lab.jaka_zu5 import JAKA_ZU5_HOME_QPOS

# Official JAKA Zu 5 joint hardware limits in radians (joints 1..6)
JAKA_ZU5_JOINT_LIMITS = np.array(
    [
        [-6.28, 6.28],
        [-1.48, 4.62],
        [-3.05, 3.05],
        [-1.48, 4.62],
        [-6.28, 6.28],
        [-6.28, 6.28],
    ],
    dtype=np.float64,
)


def mat_to_jaka_rpy(mat: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix ``R`` to JAKA extrinsic XYZ RPY ``[rx, ry, rz]`` (rad).

    JAKA ``jkrc`` Cartesian poses follow ``R = Rz(rz) @ Ry(ry) @ Rx(rx)``.
    """
    r = np.asarray(mat, dtype=np.float64).reshape(3, 3)
    sy = float(np.hypot(r[0, 0], r[1, 0]))
    if sy > 1e-7:
        rx = float(np.arctan2(r[2, 1], r[2, 2]))
        ry = float(np.arctan2(-r[2, 0], sy))
        rz = float(np.arctan2(r[1, 0], r[0, 0]))
    else:
        # Gimbal lock at ry = +-pi/2
        rx = float(np.arctan2(-r[1, 2], r[1, 1]))
        ry = float(np.arctan2(-r[2, 0], sy))
        rz = 0.0
    return np.array([rx, ry, rz], dtype=np.float64)


def jaka_rpy_to_mat(rpy: Sequence[float]) -> np.ndarray:
    """Convert JAKA extrinsic XYZ RPY ``[rx, ry, rz]`` (radians) to a 3x3 rotation matrix."""
    rx, ry, rz = (float(rpy[0]), float(rpy[1]), float(rpy[2]))
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    r_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    r_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    r_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return r_z @ r_y @ r_x


def meters_mat_to_jaka_cartesian(
    pos_m: Sequence[float],
    mat_3x3: np.ndarray,
) -> list[float]:
    """Convert ``(pos_meters, R_3x3)`` to JAKA SDK ``[x_mm, y_mm, z_mm, rx, ry, rz]``."""
    p = np.asarray(pos_m, dtype=np.float64).reshape(3) * 1000.0
    rpy = mat_to_jaka_rpy(mat_3x3)
    return [float(p[0]), float(p[1]), float(p[2]), float(rpy[0]), float(rpy[1]), float(rpy[2])]


def jaka_cartesian_to_meters_mat(pose_6d: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Convert JAKA SDK ``[x_mm, y_mm, z_mm, rx, ry, rz]`` to ``(pos_meters, R_3x3)``."""
    if len(pose_6d) != 6:
        raise ValueError(f"Expected 6D JAKA Cartesian pose, got length {len(pose_6d)}")
    pos_m = np.asarray(pose_6d[:3], dtype=np.float64) / 1000.0
    mat = jaka_rpy_to_mat(pose_6d[3:6])
    return pos_m, mat


@dataclass
class RobotState:
    """Unified robot + end-effector telemetry shared across simulation and real hardware."""

    qpos: np.ndarray
    qvel: np.ndarray
    tcp_pos: np.ndarray
    tcp_mat: np.ndarray
    gripper_close: float
    gripper_rot_rad: float
    timestamp: float


class GripperHardwareBackend(Protocol):
    """Pluggable hardware end-effector transport (e.g. RS485/Modbus/JAKA Cabinet IO)."""

    def send_command(self, close: float, rot_rad: float) -> None:
        """Send normalized closure ``[0, 1]`` and axial rotation angle ``rot_rad``."""

    def read_state(self) -> tuple[float, float]:
        """Return ``(close, rot_rad)`` feedback."""


class JakaCabinetIoGripperBackend:
    """Hardware gripper adapter using JAKA controller Analog/Digital Tool/Cabinet I/O.

    Maps normalized closure ``[0, 1]`` to an analog output channel (e.g. proportional
    pneumatic/tendon regulator) and axial rotation ``rot_rad`` to a second analog channel.
    """

    def __init__(
        self,
        rc_client: Any,
        *,
        io_type: int = 0,
        close_ao_index: int = 0,
        rot_ao_index: int = 1,
    ) -> None:
        self._rc = rc_client
        self._io_type = int(io_type)
        self._close_ao = int(close_ao_index)
        self._rot_ao = int(rot_ao_index)
        self._close = 0.0
        self._rot_rad = 0.0

    def send_command(self, close: float, rot_rad: float) -> None:
        self._close = float(np.clip(close, 0.0, 1.0))
        self._rot_rad = float(rot_rad)
        self._rc.set_analog_output(self._io_type, self._close_ao, self._close)
        self._rc.set_analog_output(self._io_type, self._rot_ao, self._rot_rad)

    def read_state(self) -> tuple[float, float]:
        return self._close, self._rot_rad


class JakaRobotDriver(ABC):
    """Abstract hardware interface shared across MuJoCo simulation and real JAKA Zu 5."""

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Whether the driver session is active and ready to accept motion commands."""

    @abstractmethod
    def connect(self) -> None:
        """Initialize communication, power/enable servos, and enter ready state."""

    @abstractmethod
    def disconnect(self) -> None:
        """Exit real-time streaming modes and release driver resources."""

    @abstractmethod
    def get_state(self) -> RobotState:
        """Read current joint positions/velocities, TCP pose, and gripper state."""

    @abstractmethod
    def servo_j(self, target_qpos: Sequence[float]) -> RobotState:
        """Execute one high-frequency joint-space servo step toward ``target_qpos`` (rad)."""

    @abstractmethod
    def move_j(
        self,
        target_qpos: Sequence[float],
        *,
        speed_rad_s: float = 1.0,
        tol_rad: float = 0.004,
        max_steps: int = 400,
    ) -> RobotState:
        """Move cleanly in joint space to ``target_qpos`` and wait until settled."""

    @abstractmethod
    def set_gripper(
        self,
        close: float | None = None,
        rot_rad: float | None = None,
    ) -> None:
        """Command normalized gripper closure ``[0, 1]`` and/or axial rotation ``rot_rad``."""

    @abstractmethod
    def step_cartesian(
        self,
        target_pos: Sequence[float],
        target_mat: np.ndarray | None = None,
        *,
        gripper_close: float | None = None,
        gripper_rot: float | None = None,
    ) -> RobotState:
        """Advance one control cycle toward Cartesian ``(target_pos, target_mat)``."""

    def move_cartesian(
        self,
        target_pos: Sequence[float],
        target_mat: np.ndarray | None = None,
        *,
        pos_tol: float = 0.004,
        rot_tol_deg: float = 1.5,
        max_steps: int = 320,
        gripper_close: float | None = None,
        gripper_rot: float | None = None,
        on_step: Callable[[], None] | None = None,
    ) -> RobotState:
        """Track Cartesian pose ``(target_pos, target_mat)`` until converged within tolerances."""
        target = np.asarray(target_pos, dtype=np.float64).reshape(3)
        settled = 0
        state = self.get_state()
        for _ in range(max_steps):
            state = self.step_cartesian(
                target_pos=target,
                target_mat=target_mat,
                gripper_close=gripper_close,
                gripper_rot=gripper_rot,
            )
            if on_step is not None:
                on_step()
            pos_err = float(np.linalg.norm(target - state.tcp_pos))
            rot_err_deg = (
                0.0
                if target_mat is None
                else float(
                    np.rad2deg(np.linalg.norm(rotation_error_world(state.tcp_mat, target_mat)))
                )
            )
            if pos_err <= pos_tol and rot_err_deg <= rot_tol_deg:
                settled += 1
                if settled >= 6:
                    break
            else:
                settled = 0
        return state

    def __enter__(self) -> JakaRobotDriver:
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.disconnect()


class SimJakaDriver(JakaRobotDriver):
    """MuJoCo-backed ``JakaRobotDriver`` powered by safety-constrained QP-IK."""

    def __init__(
        self,
        env: ArmSimEnv,
        *,
        use_qp_ik: bool = True,
        qp_constraints: QPIKConstraints | None = None,
        max_delta: float = 0.08,
        damping: float = 0.05,
        rot_weight: float = 0.5,
        n_substeps: int = 5,
        close_env_on_disconnect: bool = False,
    ) -> None:
        self.env = env
        self.use_qp_ik = bool(use_qp_ik)
        self.qp_constraints = (
            QPIKConstraints(nominal_qpos=np.asarray(JAKA_ZU5_HOME_QPOS, dtype=np.float64))
            if qp_constraints is None
            else qp_constraints
        )
        self.max_delta = float(max_delta)
        self.damping = float(damping)
        self.rot_weight = float(rot_weight)
        self.n_substeps = int(n_substeps)
        self._close_env = bool(close_env_on_disconnect)
        self._connected = False
        self._close_cmd = 0.0
        self._rot_cmd = 0.0

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False
        if self._close_env:
            self.env.close()

    def _ensure_connected(self) -> None:
        if not self._connected:
            raise RuntimeError("SimJakaDriver is not connected. Call connect() or use 'with'.")

    def set_gripper(
        self,
        close: float | None = None,
        rot_rad: float | None = None,
    ) -> None:
        self._ensure_connected()
        if close is not None:
            self._close_cmd = float(np.clip(close, 0.0, 1.0))
        if rot_rad is not None:
            self._rot_cmd = float(rot_rad)

        # Dispatch cleanly across 3-finger soft gripper, 2-finger parallel gripper, or bare arm
        if hasattr(self.env, "get_gripper_state"):
            self.env.set_gripper(close=close, rot_rad=rot_rad)  # type: ignore[attr-defined]
        elif hasattr(self.env, "get_gripper_width"):
            if close is not None:
                # JakaZu5GraspEnv uses opening in [0, 1] where 1.0 = open, 0.0 = closed
                self.env.set_gripper(1.0 - self._close_cmd)  # type: ignore[attr-defined]

    def get_state(self) -> RobotState:
        obs = self.env.get_obs()
        if "gripper" in obs and isinstance(obs["gripper"], dict):
            g = obs["gripper"]
            g_close = float(g["close_cmd"])
            g_rot = float(g["rot_rad"])
        else:
            g_close = self._close_cmd
            g_rot = self._rot_cmd

        return RobotState(
            qpos=obs["qpos"].copy(),
            qvel=obs["qvel"].copy(),
            tcp_pos=obs["ee_pos"].copy(),
            tcp_mat=obs["ee_mat"].copy(),
            gripper_close=g_close,
            gripper_rot_rad=g_rot,
            timestamp=float(self.env.data.time),
        )

    def servo_j(self, target_qpos: Sequence[float]) -> RobotState:
        self._ensure_connected()
        q_curr = self.env.get_qpos()
        q_des = np.asarray(target_qpos, dtype=np.float64).reshape(self.env.n_joints)
        dq = np.clip(q_des - q_curr, -self.max_delta, self.max_delta)
        self.env.step(q_curr + dq, n_substeps=self.n_substeps)
        return self.get_state()

    def move_j(
        self,
        target_qpos: Sequence[float],
        *,
        speed_rad_s: float = 1.0,
        tol_rad: float = 0.004,
        max_steps: int = 400,
    ) -> RobotState:
        self._ensure_connected()
        q_des = np.clip(
            np.asarray(target_qpos, dtype=np.float64).reshape(self.env.n_joints),
            self.env.joint_limits[:, 0],
            self.env.joint_limits[:, 1],
        )
        dt_ctrl = float(self.env.model.opt.timestep) * self.n_substeps
        step_cap = min(self.max_delta, max(1e-3, float(speed_rad_s) * dt_ctrl))
        settled = 0
        for _ in range(max_steps):
            q_curr = self.env.get_qpos()
            dq = np.clip(q_des - q_curr, -step_cap, step_cap)
            self.env.step(q_curr + dq, n_substeps=self.n_substeps)
            if float(np.max(np.abs(q_des - self.env.get_qpos()))) <= tol_rad:
                settled += 1
                if settled >= 6:
                    break
            else:
                settled = 0
        return self.get_state()

    def step_cartesian(
        self,
        target_pos: Sequence[float],
        target_mat: np.ndarray | None = None,
        *,
        gripper_close: float | None = None,
        gripper_rot: float | None = None,
    ) -> RobotState:
        self._ensure_connected()
        if gripper_close is not None or gripper_rot is not None:
            self.set_gripper(close=gripper_close, rot_rad=gripper_rot)

        if self.use_qp_ik:
            self.env.step_qp_pose_ik(
                target_pos=target_pos,
                target_mat=target_mat,
                rot_weight=self.rot_weight,
                damping=self.damping,
                max_delta=self.max_delta,
                n_substeps=self.n_substeps,
                constraints=self.qp_constraints,
            )
        else:
            self.env.step_pose_ik(
                target_pos=target_pos,
                target_mat=target_mat,
                rot_weight=self.rot_weight,
                damping=self.damping,
                max_delta=self.max_delta,
                n_substeps=self.n_substeps,
            )
        return self.get_state()


class HardwareJakaSdkDriver(JakaRobotDriver):
    """Physical JAKA Zu 5 robot adapter backed by JAKA's official ``jkrc`` Python SDK.

    Features:
      - Automatic ``login -> power_on -> enable_robot`` lifecycle management.
      - Seamless conversion between SI meters / 3x3 rotation matrices and JAKA controller
        millimeters / extrinsic XYZ RPY radians.
      - Software joint-limit and per-cycle step clamping before every ``servo_j`` packet.
      - Optional kinematic ``shadow_env`` enabling host-side constrained QP-IK (with virtual
        table floors and 3D obstacle avoidance) streamed to real hardware over ``servo_j``.
    """

    ABS_MOVE_MODE = 0

    def __init__(
        self,
        ip: str = "192.168.1.100",
        *,
        auto_power_enable: bool = True,
        max_servo_step_rad: float = 0.04,
        linear_speed_mm_s: float = 120.0,
        gripper_backend: GripperHardwareBackend | None = None,
        shadow_env: ArmSimEnv | None = None,
        qp_constraints: QPIKConstraints | None = None,
        rc_client: Any | None = None,
    ) -> None:
        if rc_client is None:
            try:
                import jkrc  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "JAKA official Python SDK 'jkrc' is required for HardwareJakaSdkDriver. "
                    "Add the JAKA SDK shared library directory (jkrc.so / jkrc.pyd) to PYTHONPATH."
                ) from exc
            self._rc = jkrc.RC(ip)
        else:
            self._rc = rc_client

        self.ip = ip
        self.auto_power_enable = bool(auto_power_enable)
        self.max_servo_step_rad = float(max_servo_step_rad)
        self.linear_speed_mm_s = float(linear_speed_mm_s)
        self._gripper = gripper_backend
        self._shadow_env = shadow_env
        self.qp_constraints = (
            QPIKConstraints(nominal_qpos=np.asarray(JAKA_ZU5_HOME_QPOS, dtype=np.float64))
            if qp_constraints is None
            else qp_constraints
        )

        self._connected = False
        self._servo_enabled = False
        self._close_cmd = 0.0
        self._rot_cmd = 0.0
        self._last_qpos: np.ndarray | None = None
        self._last_time: float = 0.0

    @property
    def is_connected(self) -> bool:
        return self._connected

    @staticmethod
    def _check_ret(ret: Any, action_name: str) -> Any:
        if isinstance(ret, tuple):
            code = int(ret[0])
            if code != 0:
                raise RuntimeError(f"JAKA SDK '{action_name}' failed with error code {code}: {ret}")
            return ret[1:]
        if int(ret) != 0:
            raise RuntimeError(f"JAKA SDK '{action_name}' failed with error code {ret}")
        return None

    def _set_servo_mode(self, enabled: bool) -> None:
        if self._servo_enabled == enabled:
            return
        self._check_ret(self._rc.servo_move_enable(bool(enabled)), "servo_move_enable")
        self._servo_enabled = enabled

    def connect(self) -> None:
        if self._connected:
            return
        self._check_ret(self._rc.login(), "login")
        if self.auto_power_enable:
            self._check_ret(self._rc.power_on(), "power_on")
            self._check_ret(self._rc.enable_robot(), "enable_robot")
        self._connected = True
        self._servo_enabled = False
        state = self.get_state()
        if self._shadow_env is not None:
            self._shadow_env.reset(qpos=state.qpos)

    def disconnect(self) -> None:
        if not self._connected:
            return
        try:
            if self._servo_enabled:
                self._rc.servo_move_enable(False)
                self._servo_enabled = False
        finally:
            self._connected = False
            self._rc.logout()

    def _ensure_connected(self) -> None:
        if not self._connected:
            raise RuntimeError("HardwareJakaSdkDriver is not connected. Call connect() first.")

    def get_state(self) -> RobotState:
        self._ensure_connected()
        now = time.time()
        (q_raw,) = self._check_ret(self._rc.get_joint_position(), "get_joint_position")
        (tcp_raw,) = self._check_ret(self._rc.get_tcp_position(), "get_tcp_position")

        qpos = np.asarray(q_raw, dtype=np.float64).reshape(6)
        if self._last_qpos is not None and (now - self._last_time) > 1e-4:
            qvel = (qpos - self._last_qpos) / (now - self._last_time)
        else:
            qvel = np.zeros(6, dtype=np.float64)
        self._last_qpos = qpos.copy()
        self._last_time = now

        tcp_pos, tcp_mat = jaka_cartesian_to_meters_mat(tcp_raw)
        if self._gripper is not None:
            g_close, g_rot = self._gripper.read_state()
        else:
            g_close, g_rot = self._close_cmd, self._rot_cmd

        return RobotState(
            qpos=qpos,
            qvel=qvel,
            tcp_pos=tcp_pos,
            tcp_mat=tcp_mat,
            gripper_close=float(g_close),
            gripper_rot_rad=float(g_rot),
            timestamp=now,
        )

    def set_gripper(
        self,
        close: float | None = None,
        rot_rad: float | None = None,
    ) -> None:
        self._ensure_connected()
        if close is not None:
            self._close_cmd = float(np.clip(close, 0.0, 1.0))
        if rot_rad is not None:
            self._rot_cmd = float(rot_rad)
        if self._gripper is not None:
            self._gripper.send_command(self._close_cmd, self._rot_cmd)

    def servo_j(self, target_qpos: Sequence[float]) -> RobotState:
        self._ensure_connected()
        state = self.get_state()
        q_des = np.asarray(target_qpos, dtype=np.float64).reshape(6)
        q_clamped = np.clip(q_des, JAKA_ZU5_JOINT_LIMITS[:, 0], JAKA_ZU5_JOINT_LIMITS[:, 1])
        dq = np.clip(q_clamped - state.qpos, -self.max_servo_step_rad, self.max_servo_step_rad)
        q_safe = state.qpos + dq

        self._set_servo_mode(True)
        self._check_ret(
            self._rc.servo_j(joint_pos=q_safe.tolist(), move_mode=self.ABS_MOVE_MODE),
            "servo_j",
        )
        return self.get_state()

    def move_j(
        self,
        target_qpos: Sequence[float],
        *,
        speed_rad_s: float = 1.0,
        tol_rad: float = 0.004,
        max_steps: int = 400,
    ) -> RobotState:
        del tol_rad, max_steps
        self._ensure_connected()
        self._set_servo_mode(False)
        q_safe = np.clip(
            np.asarray(target_qpos, dtype=np.float64).reshape(6),
            JAKA_ZU5_JOINT_LIMITS[:, 0],
            JAKA_ZU5_JOINT_LIMITS[:, 1],
        )
        self._check_ret(
            self._rc.joint_move(
                joint_pos=q_safe.tolist(),
                move_mode=self.ABS_MOVE_MODE,
                is_block=True,
                speed=float(speed_rad_s),
            ),
            "joint_move",
        )
        return self.get_state()

    def step_cartesian(
        self,
        target_pos: Sequence[float],
        target_mat: np.ndarray | None = None,
        *,
        gripper_close: float | None = None,
        gripper_rot: float | None = None,
    ) -> RobotState:
        self._ensure_connected()
        if gripper_close is not None or gripper_rot is not None:
            self.set_gripper(close=gripper_close, rot_rad=gripper_rot)

        # When a kinematic shadow model is attached, compute obstacle-aware QP-IK on the host
        # and stream safe joint increments over real-time servo_j!
        if self._shadow_env is not None:
            live = self.get_state()
            self._shadow_env.data.qpos[self._shadow_env.arm_qpos_ids] = live.qpos
            import mujoco

            mujoco.mj_forward(self._shadow_env.model, self._shadow_env.data)
            from robot_sim_lab.controllers import constrained_qp_pose_ik

            dq = constrained_qp_pose_ik(
                model=self._shadow_env.model,
                data=self._shadow_env.data,
                site_id=self._shadow_env.ee_site_id,
                qpos_ids=self._shadow_env.arm_qpos_ids,
                dof_ids=self._shadow_env.arm_dof_ids,
                joint_limits=self._shadow_env.joint_limits,
                target_pos=target_pos,
                target_mat=target_mat,
                max_delta=self.max_servo_step_rad,
                constraints=self.qp_constraints,
            )
            return self.servo_j(live.qpos + dq)

        # Otherwise delegate straight to JAKA controller's built-in linear_move interpolator
        self._set_servo_mode(False)
        live = self.get_state()
        mat = live.tcp_mat if target_mat is None else target_mat
        end_pose_jaka = meters_mat_to_jaka_cartesian(target_pos, mat)
        self._check_ret(
            self._rc.linear_move(
                end_pos=end_pose_jaka,
                move_mode=self.ABS_MOVE_MODE,
                is_block=True,
                speed=self.linear_speed_mm_s,
            ),
            "linear_move",
        )
        return self.get_state()
