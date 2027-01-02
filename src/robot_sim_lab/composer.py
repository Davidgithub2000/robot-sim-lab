"""MuJoCo MjSpec dynamic modular composer for JAKA Zu 5 + end-effectors + industrial cells."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import mujoco

JAKA_ZU5_DIR = Path(__file__).resolve().parents[2] / "models" / "jaka_zu5"
BARE_ARM_XML_PATH = JAKA_ZU5_DIR / "jaka_zu5.xml"
TOOL_PARALLEL_XML_PATH = JAKA_ZU5_DIR / "tools" / "d435_parallel_gripper.xml"
TOOL_SOFT_XML_PATH = JAKA_ZU5_DIR / "tools" / "d435_soft_gripper.xml"

ToolKind = Literal["none", "parallel", "soft"]


@dataclass(frozen=True)
class ObstacleSpec:
    """Static collision obstacle specification in JAKA base coordinates (meters)."""

    name: str
    pos: tuple[float, float, float]
    size: tuple[float, ...]
    geom_type: Literal["cylinder", "box", "sphere"] = "cylinder"
    rgba: tuple[float, float, float, float] = (0.85, 0.42, 0.15, 0.90)


def _add_lab_arena(
    spec: mujoco.MjSpec,
    obstacles: Sequence[ObstacleSpec],
    include_fruit: bool,
) -> None:
    """Populate floor, mounting pedestal, worktable, cameras, and optional obstacles."""
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    wb = spec.worldbody

    light1 = wb.add_light()
    light1.pos = [0.6, -0.6, 1.8]
    light1.dir = [-0.25, 0.25, -1.0]
    light1.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    light1.diffuse = [0.85, 0.85, 0.85]

    floor = wb.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.pos = [0.0, 0.0, -0.75]
    floor.size = [3.0, 3.0, 0.05]
    floor.rgba = [0.20, 0.25, 0.31, 1.0]

    pedestal = wb.add_body()
    pedestal.name = "pedestal"
    pedestal.pos = [0.0, 0.0, -0.375]
    ped_geom = pedestal.add_geom()
    ped_geom.name = "pedestal_column"
    ped_geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    ped_geom.size = [0.11, 0.375, 0.0]
    ped_geom.rgba = [0.20, 0.23, 0.27, 1.0]
    ped_geom.contype = 0
    ped_geom.conaffinity = 0

    table = wb.add_body()
    table.name = "worktable"
    table.pos = [0.58, 0.0, -0.025]
    top = table.add_geom()
    top.name = "table_top"
    top.type = mujoco.mjtGeom.mjGEOM_BOX
    top.size = [0.34, 0.50, 0.025]
    top.rgba = [0.88, 0.86, 0.82, 1.0]
    top.condim = 6
    top.friction = [1.0, 0.02, 0.015]

    tray = table.add_geom()
    tray.name = "place_zone_pad"
    tray.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    tray.pos = [0.0, 0.16, 0.0265]
    tray.size = [0.055, 0.0015, 0.0]
    tray.rgba = [0.24, 0.32, 0.38, 1.0]
    tray.contype = 0
    tray.conaffinity = 0

    marker = wb.add_body()
    marker.name = "target_marker"
    marker.mocap = True
    marker.pos = [0.58, 0.10, 0.32]
    m_geom = marker.add_geom()
    m_geom.name = "target_sphere"
    m_geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
    m_geom.size = [0.016, 0.0, 0.0]
    m_geom.rgba = [0.15, 0.85, 0.45, 0.55]
    m_geom.contype = 0
    m_geom.conaffinity = 0

    if include_fruit:
        fruit = wb.add_body()
        fruit.name = "target_fruit"
        fruit.pos = [0.58, -0.16, 0.028]
        fj = fruit.add_freejoint()
        fj.name = "fruit_free"
        fg = fruit.add_geom()
        fg.name = "fruit_body"
        fg.type = mujoco.mjtGeom.mjGEOM_SPHERE
        fg.size = [0.028, 0.0, 0.0]
        fg.mass = 0.085
        fg.rgba = [0.90, 0.24, 0.18, 1.0]
        fg.condim = 6
        fg.friction = [1.4, 0.03, 0.015]
        fg.solref = [0.012, 1.0]
        fg.solimp = [0.88, 0.98, 0.002, 0.5, 2.0]

        calyx = fruit.add_geom()
        calyx.name = "fruit_calyx"
        calyx.type = mujoco.mjtGeom.mjGEOM_BOX
        calyx.size = [0.016, 0.0035, 0.0025]
        calyx.pos = [0.005, 0.0, 0.0275]
        calyx.rgba = [0.18, 0.68, 0.24, 1.0]
        calyx.contype = 0
        calyx.conaffinity = 0
        calyx.mass = 0.0

    geom_type_map = {
        "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
        "box": mujoco.mjtGeom.mjGEOM_BOX,
        "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    }
    for obs in obstacles:
        ob_body = wb.add_body()
        ob_body.name = f"{obs.name}_body"
        ob_body.pos = list(obs.pos)
        ob_geom = ob_body.add_geom()
        ob_geom.name = obs.name
        ob_geom.type = geom_type_map[obs.geom_type]
        padded_size = list(obs.size) + [0.0] * (3 - len(obs.size))
        ob_geom.size = padded_size[:3]
        ob_geom.rgba = list(obs.rgba)

    import numpy as np

    def _xyaxes_to_quat(xy: list[float]) -> list[float]:
        x_ax = np.asarray(xy[:3], dtype=np.float64)
        x_ax /= np.linalg.norm(x_ax)
        y_ax = np.asarray(xy[3:], dtype=np.float64)
        y_ax = y_ax - np.dot(y_ax, x_ax) * x_ax
        y_ax /= np.linalg.norm(y_ax)
        z_ax = np.cross(x_ax, y_ax)
        mat = np.column_stack([x_ax, y_ax, z_ax]).reshape(9)
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, mat)
        return quat.tolist()

    cam_over = wb.add_camera()
    cam_over.name = "overview_cam"
    cam_over.pos = [1.28, -1.05, 0.78]
    cam_over.quat = _xyaxes_to_quat([0.64, 0.77, 0.0, -0.33, 0.28, 0.90])

    cam_close = wb.add_camera()
    cam_close.name = "closeup_cam"
    cam_close.pos = [1.00, -0.52, 0.35]
    cam_close.quat = _xyaxes_to_quat([0.67, 0.74, 0.0, -0.28, 0.25, 0.93])


def compose_jaka_zu5_spec(
    tool: ToolKind = "soft",
    *,
    tool_prefix: str = "tool_",
    with_arena: bool = True,
    include_fruit: bool = True,
    obstacles: Sequence[ObstacleSpec] = (),
) -> mujoco.MjSpec:
    """Dynamically compose bare JAKA Zu 5 + modular end-effector + arena via ``MjSpec``.

    Eliminates XML arm duplication: loads the single authoritative 6-DOF arm from
    ``models/jaka_zu5/jaka_zu5.xml`` and attaches standalone end-effector modules
    (``tools/d435_parallel_gripper.xml`` or ``tools/d435_soft_gripper.xml``) onto
    ``flange_site``.

    Args:
        tool: End-effector module to mount (``"none"``, ``"parallel"``, or ``"soft"``).
        tool_prefix: Non-empty prefix applied to attached tool elements (e.g. ``"tool_"``).
        with_arena: Whether to populate worktable, pedestal, target marker, and cameras.
        include_fruit: Whether to add ``target_fruit`` on the worktable when ``with_arena`` is True.
        obstacles: Optional static collision obstacles to inject into the workcell.

    Returns:
        Ready-to-compile ``mujoco.MjSpec`` instance (call ``spec.compile()`` or pass directly
        to ``ArmSimEnv`` / ``SimJakaDriver``).
    """
    arm_spec = mujoco.MjSpec.from_file(str(BARE_ARM_XML_PATH))
    arm_spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    arm_spec.option.impratio = 5.0

    # Clear bare-arm 6-DOF keyframe before adding extra DOFs from grippers/freejoints
    for key in list(arm_spec.keys):
        arm_spec.delete(key)

    if tool != "none":
        if not tool_prefix:
            raise ValueError("tool_prefix must be non-empty for clean MjSpec attachment.")
        tool_path = (
            TOOL_PARALLEL_XML_PATH if tool == "parallel" else TOOL_SOFT_XML_PATH
        )
        tool_spec = mujoco.MjSpec.from_file(str(tool_path))
        flange_site = arm_spec.site("flange_site")
        arm_spec.attach(tool_spec, site=flange_site, prefix=tool_prefix, suffix="")

        # Exclude flange-adjacent contact pairs between Link6 and attached gripper bodies
        if tool == "parallel":
            for child in ("gripper_base", "left_finger", "right_finger"):
                ex = arm_spec.add_exclude()
                ex.bodyname1 = "Link6"
                ex.bodyname2 = f"{tool_prefix}{child}"
        elif tool == "soft":
            ex = arm_spec.add_exclude()
            ex.bodyname1 = "Link6"
            ex.bodyname2 = f"{tool_prefix}gripper_palm"

    if with_arena:
        _add_lab_arena(arm_spec, obstacles=obstacles, include_fruit=include_fruit)

    return arm_spec
