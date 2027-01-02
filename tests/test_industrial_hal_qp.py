"""Tests for MjSpec modular composition, Constrained QP-IK, and Unified JAKA Sim-to-Real HAL."""

from __future__ import annotations

import builtins
import warnings

import mujoco
import numpy as np
import pytest

from robot_sim_lab import (
    HardwareJakaSdkDriver,
    JAKA_ZU5_D435_GRIPPER_MODEL_PATH,
    JAKA_ZU5_HOME_QPOS,
    JAKA_ZU5_MODEL_PATH,
    JAKA_ZU5_SOFT_GRIPPER_MODEL_PATH,
    JakaCabinetIoGripperBackend,
    JakaZu5Env,
    JakaZu5SoftGraspEnv,
    ObstacleSpec,
    QPIKConstraints,
    SimJakaDriver,
    compose_jaka_zu5_spec,
    jaka_cartesian_to_meters_mat,
    jaka_rpy_to_mat,
    mat_to_jaka_rpy,
    meters_mat_to_jaka_cartesian,
    rotation_error_world,
    top_down_flange_orientation,
)


def test_mjspec_composer_attaches_tools_with_zero_warnings() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bare = compose_jaka_zu5_spec(tool="none", with_arena=False).compile()
        par = compose_jaka_zu5_spec(tool="parallel", with_arena=False).compile()
        soft = compose_jaka_zu5_spec(
            tool="soft",
            with_arena=True,
            obstacles=[ObstacleSpec("pillar", pos=(0.55, 0.0, 0.12), size=(0.03, 0.12))],
        ).compile()

    assert len(caught) == 0, f"Unexpected MjSpec warnings: {[str(w.message) for w in caught]}"
    assert (bare.nq, bare.nu) == (6, 6)
    assert (par.nq, par.nu) == (8, 8)
    # 16 robot/gripper qpos + 7 freejoint qpos for target_fruit = 23
    assert (soft.nq, soft.nu, soft.ntendon) == (23, 8, 1)

    # Verify all static XML variants share identical 6-DOF JAKA link masses via shared includes
    m_static_bare = mujoco.MjModel.from_xml_path(str(JAKA_ZU5_MODEL_PATH))
    m_static_par = mujoco.MjModel.from_xml_path(str(JAKA_ZU5_D435_GRIPPER_MODEL_PATH))
    m_static_soft = mujoco.MjModel.from_xml_path(str(JAKA_ZU5_SOFT_GRIPPER_MODEL_PATH))
    for link_name in ("link0", "Link1", "Link2", "Link3", "Link4", "Link5"):
        masses = [
            m.body(link_name).mass[0]
            for m in (bare, m_static_bare, m_static_par, m_static_soft)
        ]
        assert np.allclose(masses, masses[0], atol=1e-7)


def test_qp_ik_virtual_z_floor_prevents_table_penetration() -> None:
    env = JakaZu5Env()
    env.reset()
    t_mat = top_down_flange_orientation(0.0)
    # Command an unsafe target 8 cm BELOW the z = 0 table surface, while enforcing min_tcp_z = 0.08 m
    unsafe_target = np.array([0.58, 0.05, -0.08], dtype=np.float64)
    constraints = QPIKConstraints(
        min_tcp_z=0.080,
        nominal_qpos=np.asarray(JAKA_ZU5_HOME_QPOS, dtype=np.float64),
    )

    obs = env.get_obs()
    for _ in range(200):
        obs = env.step_qp_pose_ik(
            target_pos=unsafe_target,
            target_mat=t_mat,
            constraints=constraints,
        )
        assert obs["ee_pos"][2] >= 0.077, f"Virtual Z-floor violated: z={obs['ee_pos'][2]:.4f}"

    # XY still tracks accurately right above the safety plane
    assert float(np.linalg.norm(obs["ee_pos"][:2] - unsafe_target[:2])) < 0.008
    env.close()


def test_qp_ik_geom_distance_deflects_around_obstacle_pillar() -> None:
    obstacle = ObstacleSpec("pillar", pos=(0.555, 0.00, 0.16), size=(0.040, 0.16))
    spec = compose_jaka_zu5_spec(
        tool="soft",
        tool_prefix="tool_",
        with_arena=True,
        include_fruit=False,
        obstacles=[obstacle],
    )
    env = JakaZu5SoftGraspEnv(model_path=spec, tool_prefix="tool_")
    t_mat = top_down_flange_orientation(0.0)

    start_pos = np.array([0.58, -0.20, 0.18], dtype=np.float64)
    goal_pos = np.array([0.58, 0.20, 0.18], dtype=np.float64)

    qp_cfg = QPIKConstraints(
        min_tcp_z=0.04,
        collision_pairs=[
            ("tool_palm_disc", "pillar"),
            ("tool_d435_housing", "pillar"),
        ],
        collision_safe_dist=0.035,
        collision_influence_dist=0.22,
        collision_gain=0.28,
        nominal_qpos=np.asarray(JAKA_ZU5_HOME_QPOS, dtype=np.float64),
    )

    for _ in range(180):
        env.step_qp_pose_ik(start_pos, t_mat, constraints=qp_cfg)

    pillar_gid = env.model.geom("pillar").id
    palm_gid = env.model.geom("tool_palm_disc").id
    fromto = np.zeros(6, dtype=np.float64)
    min_dist = float("inf")

    for k in range(220):
        alpha = min(1.0, (k + 1) / 140.0)
        wp = (1.0 - alpha) * start_pos + alpha * goal_pos
        obs = env.step_qp_pose_ik(wp, t_mat, constraints=qp_cfg)
        dist = float(mujoco.mj_geomDistance(env.model, env.data, palm_gid, pillar_gid, 0.5, fromto))
        min_dist = min(min_dist, dist)

    # Palm disc (radius 46 mm) + pillar (radius 40 mm) would overlap by -86 mm on a straight line,
    # yet QP-IK maintains >= 25 mm positive surface clearance and converges to the goal!
    assert min_dist > 0.025, f"Collision damper failed: min surface clearance = {min_dist*1000:.1f} mm"
    assert float(np.linalg.norm(obs["ee_pos"] - goal_pos)) < 0.006
    env.close()


@pytest.mark.parametrize("yaw", [-1.1, -0.35, 0.0, 0.72, 1.57])
def test_jaka_rpy_and_cartesian_conversions_roundtrip(yaw: float) -> None:
    pos_m = np.array([0.562, -0.143, 0.215], dtype=np.float64)
    mat = top_down_flange_orientation(yaw=yaw)

    rpy = mat_to_jaka_rpy(mat)
    mat_rec = jaka_rpy_to_mat(rpy)
    np.testing.assert_allclose(mat_rec, mat, atol=1e-6)

    pose_jaka = meters_mat_to_jaka_cartesian(pos_m, mat)
    assert pose_jaka[0] == pytest.approx(562.0)
    pos_rec, mat_rec2 = jaka_cartesian_to_meters_mat(pose_jaka)
    np.testing.assert_allclose(pos_rec, pos_m, atol=1e-7)
    np.testing.assert_allclose(mat_rec2, mat, atol=1e-6)


class _FakeJkrcClient:
    """Deterministic in-memory mock of JAKA's official ``jkrc.RC`` controller client."""

    def __init__(self) -> None:
        self.logged_in = False
        self.powered = False
        self.enabled = False
        self.servo_mode = False
        self.qpos = list(JAKA_ZU5_HOME_QPOS)
        self.tcp = meters_mat_to_jaka_cartesian([0.617, 0.114, 0.345], top_down_flange_orientation(0.0))
        self.ao: dict[tuple[int, int], float] = {}

    def login(self) -> tuple[int]:
        self.logged_in = True
        return (0,)

    def logout(self) -> tuple[int]:
        self.logged_in = False
        return (0,)

    def power_on(self) -> tuple[int]:
        self.powered = True
        return (0,)

    def enable_robot(self) -> tuple[int]:
        self.enabled = True
        return (0,)

    def servo_move_enable(self, flag: bool) -> tuple[int]:
        self.servo_mode = bool(flag)
        return (0,)

    def get_joint_position(self) -> tuple[int, list[float]]:
        return (0, list(self.qpos))

    def get_tcp_position(self) -> tuple[int, list[float]]:
        return (0, list(self.tcp))

    def servo_j(self, joint_pos: list[float], move_mode: int) -> tuple[int]:
        assert self.servo_mode is True and move_mode == 0
        self.qpos = list(joint_pos)
        return (0,)

    def joint_move(self, joint_pos: list[float], move_mode: int, is_block: bool, speed: float) -> tuple[int]:
        assert self.servo_mode is False and move_mode == 0 and is_block is True and speed > 0
        self.qpos = list(joint_pos)
        return (0,)

    def linear_move(self, end_pos: list[float], move_mode: int, is_block: bool, speed: float) -> tuple[int]:
        assert self.servo_mode is False and move_mode == 0 and is_block is True and speed > 0
        self.tcp = list(end_pos)
        return (0,)

    def set_analog_output(self, io_type: int, index: int, value: float) -> tuple[int]:
        self.ao[(io_type, index)] = float(value)
        return (0,)


def test_hardware_jaka_sdk_driver_requires_jkrc_when_no_client(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def blocked_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "jkrc":
            raise ImportError("No module named 'jkrc'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(ImportError, match="jkrc"):
        HardwareJakaSdkDriver(ip="192.168.1.100")


def test_sim_and_hardware_jaka_drivers_hal_parity_and_safety_clamping() -> None:
    # 1. SimJakaDriver over MjSpec soft-gripper environment
    env = JakaZu5SoftGraspEnv(compose_jaka_zu5_spec(tool="soft", tool_prefix="tool_"), tool_prefix="tool_")
    with SimJakaDriver(env, close_env_on_disconnect=True) as sim_drv:
        assert sim_drv.is_connected
        target_p = np.array([0.56, -0.10, 0.24])
        target_m = top_down_flange_orientation(0.0)
        st = sim_drv.move_cartesian(target_p, target_m, gripper_close=0.65, gripper_rot=0.8)
        assert float(np.linalg.norm(st.tcp_pos - target_p)) < 0.005
        assert float(np.rad2deg(np.linalg.norm(rotation_error_world(st.tcp_mat, target_m)))) < 1.5
        assert st.gripper_close == pytest.approx(0.65)
        assert abs(st.gripper_rot_rad - 0.8) < 0.05

    # 2. HardwareJakaSdkDriver over FakeJkrcClient + JakaCabinetIoGripperBackend
    fake_rc = _FakeJkrcClient()
    io_gripper = JakaCabinetIoGripperBackend(fake_rc)
    with HardwareJakaSdkDriver(
        rc_client=fake_rc,
        gripper_backend=io_gripper,
        max_servo_step_rad=0.04,
    ) as hw_drv:
        assert fake_rc.logged_in and fake_rc.powered and fake_rc.enabled
        s0 = hw_drv.get_state()

        # Command an unsafe +5.0 rad jump on joint_1: driver must clamp step to max_servo_step_rad (0.04 rad)!
        s1 = hw_drv.servo_j(s0.qpos + np.array([5.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
        assert (s1.qpos[0] - s0.qpos[0]) == pytest.approx(0.04, abs=1e-7)
        assert fake_rc.servo_mode is True

        # Cartesian linear_move automatically exits servo_j mode and converts meters -> mm
        s2 = hw_drv.step_cartesian(
            [0.54, 0.12, 0.22],
            top_down_flange_orientation(0.2),
            gripper_close=0.85,
            gripper_rot=1.2,
        )
        assert fake_rc.servo_mode is False
        np.testing.assert_allclose(s2.tcp_pos, [0.54, 0.12, 0.22], atol=1e-6)
        assert fake_rc.ao[(0, 0)] == pytest.approx(0.85)
        assert fake_rc.ao[(0, 1)] == pytest.approx(1.2)

    assert fake_rc.logged_in is False
