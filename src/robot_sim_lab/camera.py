"""Unified RGB-D camera interfaces and Eye-in-Hand coordinate utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import time

import mujoco
import numpy as np


def make_transform(rot: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Build a 4x4 homogeneous rigid transform matrix from 3x3 rotation and 3D translation."""
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    mat[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    return mat


def invert_transform(transform: np.ndarray) -> np.ndarray:
    """Return the exact inverse of a 4x4 SE(3) rigid transform."""
    tf = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    rot_t = tf[:3, :3].T
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = rot_t
    inv[:3, 3] = -rot_t @ tf[:3, 3]
    return inv


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Apply a 4x4 rigid transform to an ``(N, 3)`` point cloud."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    tf = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    return pts @ tf[:3, :3].T + tf[:3, 3]


def mujoco_camera_pose_to_optical(
    cam_xpos: np.ndarray,
    cam_xmat: np.ndarray,
) -> np.ndarray:
    """Convert a MuJoCo OpenGL camera pose to the standard OpenCV/RealSense optical frame.

    MuJoCo cameras use ``+X`` right, ``+Y`` up, ``-Z`` forward into the scene.
    RealSense / OpenCV optical coordinates use ``+X`` right, ``+Y`` down, ``+Z`` forward.
    """
    r_mj = np.asarray(cam_xmat, dtype=np.float64).reshape(3, 3)
    r_opt = r_mj @ np.diag([1.0, -1.0, -1.0])
    return make_transform(r_opt, cam_xpos)


def compute_world_to_camera_eye_in_hand(
    t_world_flange: np.ndarray,
    t_flange_cam: np.ndarray,
) -> np.ndarray:
    """Compute world-to-optical-camera transform for an Eye-in-Hand calibrated camera."""
    return np.asarray(t_world_flange, dtype=np.float64).reshape(4, 4) @ np.asarray(
        t_flange_cam, dtype=np.float64
    ).reshape(4, 4)


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole RGB-D camera intrinsics using the OpenCV/RealSense optical convention."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @property
    def matrix(self) -> np.ndarray:
        """Return the 3x3 intrinsic matrix ``K``."""
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_mujoco_camera(
        cls,
        model: mujoco.MjModel,
        cam_id: int,
        width: int,
        height: int,
    ) -> CameraIntrinsics:
        """Derive pinhole intrinsics from a MuJoCo camera's vertical FOV."""
        fovy_rad = float(np.deg2rad(model.cam_fovy[cam_id]))
        fy = (height / 2.0) / float(np.tan(fovy_rad / 2.0))
        fx = fy
        cx = (width - 1.0) / 2.0
        cy = (height - 1.0) / 2.0
        return cls(width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy)

    def unproject(
        self,
        depth: np.ndarray,
        mask: np.ndarray | None = None,
        min_depth: float = 0.105,
        max_depth: float = 3.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Unproject depth pixels into 3D points in the optical camera frame.

        Returns:
            Tuple ``(points_cam, uv)`` where ``points_cam`` has shape ``(N, 3)`` in
            meters and ``uv`` has shape ``(N, 2)`` integer pixel coordinates ``(u, v)``.
        """
        depth_arr = np.asarray(depth, dtype=np.float64)
        if depth_arr.shape != (self.height, self.width):
            raise ValueError(
                f"Expected depth shape {(self.height, self.width)}, got {depth_arr.shape}"
            )

        valid = np.isfinite(depth_arr) & (depth_arr >= min_depth) & (depth_arr <= max_depth)
        if mask is not None:
            mask_arr = np.asarray(mask, dtype=bool)
            if mask_arr.shape != (self.height, self.width):
                raise ValueError(
                    f"Expected mask shape {(self.height, self.width)}, got {mask_arr.shape}"
                )
            valid &= mask_arr

        v, u = np.nonzero(valid)
        if len(u) == 0:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 2), dtype=np.int32)

        z = depth_arr[v, u]
        x = (u.astype(np.float64) - self.cx) * z / self.fx
        y = (v.astype(np.float64) - self.cy) * z / self.fy
        points_cam = np.column_stack([x, y, z])
        uv = np.column_stack([u, v]).astype(np.int32)
        return points_cam, uv


@dataclass
class RGBDFrame:
    """Aligned RGB and metric depth frame."""

    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: CameraIntrinsics
    timestamp: float


class RGBDCamera(ABC):
    """Abstract RGB-D camera interface shared across simulation and hardware RealSense."""

    @property
    @abstractmethod
    def intrinsics(self) -> CameraIntrinsics:
        """Camera pinhole intrinsics."""

    @abstractmethod
    def get_frame(self) -> RGBDFrame:
        """Capture an aligned RGB-D frame with depth in meters."""

    def close(self) -> None:
        """Release camera resources."""

    def __enter__(self) -> RGBDCamera:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class SimRealSenseD435(RGBDCamera):
    """MuJoCo simulated Intel RealSense D435 RGB-D camera."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        camera_name: str = "d435_cam",
        width: int = 640,
        height: int = 480,
        min_depth: float = 0.105,
        max_depth: float = 3.0,
        depth_noise_scale: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.model = model
        self.data = data
        self.camera_name = camera_name
        self.width = int(width)
        self.height = int(height)
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self.depth_noise_scale = float(depth_noise_scale)
        self._rng = np.random.default_rng(seed)

        self.cam_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name
        )
        if self.cam_id < 0:
            raise ValueError(f"Camera '{camera_name}' not found in MuJoCo model.")

        self._intrinsics = CameraIntrinsics.from_mujoco_camera(
            self.model, self.cam_id, self.width, self.height
        )
        self._renderer: mujoco.Renderer | None = None

    @property
    def intrinsics(self) -> CameraIntrinsics:
        return self._intrinsics

    def _ensure_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=self.height, width=self.width
            )
        return self._renderer

    def get_world_pose(self) -> np.ndarray:
        """Return the ground-truth 4x4 ``T_world_cam_opt`` pose from MuJoCo kinematics."""
        mujoco.mj_kinematics(self.model, self.data)
        return mujoco_camera_pose_to_optical(
            self.data.cam_xpos[self.cam_id],
            self.data.cam_xmat[self.cam_id],
        )

    def get_flange_to_camera_extrinsics(self, flange_site_id: int) -> np.ndarray:
        """Return the rigid ``T_flange_cam_opt`` Eye-in-Hand extrinsics matrix."""
        mujoco.mj_kinematics(self.model, self.data)
        t_world_flange = make_transform(
            self.data.site_xmat[flange_site_id],
            self.data.site_xpos[flange_site_id],
        )
        t_world_cam = self.get_world_pose()
        return invert_transform(t_world_flange) @ t_world_cam

    def get_frame(self) -> RGBDFrame:
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        renderer = self._ensure_renderer()

        renderer.disable_depth_rendering()
        renderer.update_scene(self.data, camera=self.camera_name)
        rgb = renderer.render().copy()

        renderer.enable_depth_rendering()
        try:
            renderer.update_scene(self.data, camera=self.camera_name)
            depth = renderer.render().copy().astype(np.float32)
        finally:
            renderer.disable_depth_rendering()

        valid = np.isfinite(depth) & (depth >= self.min_depth) & (depth <= self.max_depth)
        depth = np.where(valid, depth, np.float32(0.0))

        if self.depth_noise_scale > 0.0:
            sigma = self.depth_noise_scale * (depth.astype(np.float64) ** 2)
            noise = self._rng.normal(0.0, 1.0, size=depth.shape) * sigma
            noisy = np.where(valid, depth + noise, 0.0)
            depth = np.where(
                valid & (noisy >= self.min_depth) & (noisy <= self.max_depth),
                noisy,
                0.0,
            ).astype(np.float32)

        return RGBDFrame(
            rgb=rgb,
            depth=depth,
            intrinsics=self._intrinsics,
            timestamp=float(self.data.time),
        )

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class HardwareRealSenseD435(RGBDCamera):
    """RealSense D435 hardware camera adapter backed by ``pyrealsense2``."""

    def __init__(
        self,
        serial_number: str | None = None,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        min_depth: float = 0.105,
        max_depth: float = 3.0,
        warmup_frames: int = 15,
    ) -> None:
        try:
            import pyrealsense2 as rs  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "pyrealsense2 is required for HardwareRealSenseD435. "
                "Install it with: pip install pyrealsense2"
            ) from exc

        self._rs = rs
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self._pipeline = rs.pipeline()
        config = rs.config()
        if serial_number:
            config.enable_device(serial_number)
        config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)

        profile = self._pipeline.start(config)
        self._align = rs.align(rs.stream.color)

        depth_sensor = profile.get_device().first_depth_sensor()
        self._depth_scale = float(depth_sensor.get_depth_scale())

        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_profile.get_intrinsics()
        self._intrinsics = CameraIntrinsics(
            width=int(intr.width),
            height=int(intr.height),
            fx=float(intr.fx),
            fy=float(intr.fy),
            cx=float(intr.ppx),
            cy=float(intr.ppy),
        )

        for _ in range(max(0, warmup_frames)):
            self._pipeline.wait_for_frames()

    @property
    def intrinsics(self) -> CameraIntrinsics:
        return self._intrinsics

    def get_frame(self) -> RGBDFrame:
        frames = self._pipeline.wait_for_frames()
        aligned = self._align.process(frames)
        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("Failed to read aligned RGB-D frames from RealSense D435.")

        rgb = np.asanyarray(color_frame.get_data()).copy()
        raw_depth = np.asanyarray(depth_frame.get_data()).astype(np.float32)
        depth = raw_depth * np.float32(self._depth_scale)
        valid = (depth >= self.min_depth) & (depth <= self.max_depth)
        depth = np.where(valid, depth, np.float32(0.0))

        return RGBDFrame(
            rgb=rgb,
            depth=depth,
            intrinsics=self._intrinsics,
            timestamp=time.time(),
        )

    def close(self) -> None:
        if hasattr(self, "_pipeline") and self._pipeline is not None:
            try:
                self._pipeline.stop()
            finally:
                self._pipeline = None
