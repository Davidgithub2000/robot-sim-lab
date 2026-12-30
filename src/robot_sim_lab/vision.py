"""RGB-D vision perception and 4-DOF tabletop grasp pose estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from robot_sim_lab.camera import RGBDFrame, transform_points


@dataclass
class GraspCandidate:
    """Estimated 4-DOF top-down tabletop grasp pose in world coordinates."""

    position_world: np.ndarray
    yaw: float
    extent_xy: tuple[float, float]
    pixel_center: tuple[float, float]
    num_points: int
    mask: np.ndarray


def wrap_yaw_symmetric(yaw: float) -> float:
    """Wrap a gripper yaw angle into ``[-pi/2, pi/2]`` for a symmetric 2-finger gripper."""
    return float(((yaw + 0.5 * np.pi) % np.pi) - 0.5 * np.pi)


def segment_red_object(rgb: np.ndarray) -> np.ndarray:
    """Segment red tabletop workpieces from an RGB image without external CV libraries."""
    rgb_i = np.asarray(rgb, dtype=np.int16)
    r = rgb_i[..., 0]
    g = rgb_i[..., 1]
    b = rgb_i[..., 2]
    return (r > 110) & ((r - g) > 45) & ((r - b) > 45)


def detect_target_grasp_pose(
    frame: RGBDFrame,
    t_world_cam: np.ndarray,
    table_z: float = 0.0,
    min_height: float = 0.006,
    max_height: float = 0.25,
    mask_fn: Callable[[np.ndarray], np.ndarray] = segment_red_object,
    min_points: int = 40,
) -> GraspCandidate | None:
    """Estimate a 4-DOF top-down grasp pose ``(x, y, z, yaw)`` from an RGB-D frame.

    The returned ``yaw`` (radians, in ``[-pi/2, pi/2]``) aligns the gripper closing axis
    (``flange +X``) with the object's minor horizontal axis computed by 2D PCA on its
    top surface point cloud.
    """
    mask = np.asarray(mask_fn(frame.rgb), dtype=bool)
    pts_cam, uv = frame.intrinsics.unproject(frame.depth, mask=mask)
    if len(pts_cam) < min_points:
        return None

    pts_world = transform_points(pts_cam, t_world_cam)
    height_mask = (pts_world[:, 2] >= table_z + min_height) & (
        pts_world[:, 2] <= table_z + max_height
    )
    pts_world = pts_world[height_mask]
    uv = uv[height_mask]
    if len(pts_world) < min_points:
        return None

    # Robust XY outlier rejection around median
    med_xy = np.median(pts_world[:, :2], axis=0)
    dists = np.linalg.norm(pts_world[:, :2] - med_xy, axis=1)
    mad = float(np.median(dists))
    radius_thresh = max(0.08, 4.0 * mad)
    inlier_mask = dists <= radius_thresh
    pts_world = pts_world[inlier_mask]
    uv = uv[inlier_mask]
    if len(pts_world) < min_points:
        return None

    # Isolate top surface points to prevent side-wall perspective from shifting centroid/PCA
    z_top = float(np.percentile(pts_world[:, 2], 95))
    top_mask = pts_world[:, 2] >= (z_top - 0.008)
    top_pts = (
        pts_world[top_mask]
        if int(np.sum(top_mask)) >= max(15, min_points // 3)
        else pts_world
    )

    xy = top_pts[:, :2]
    mean_xy = np.mean(xy, axis=0)
    centered = xy - mean_xy
    cov = np.cov(centered, rowvar=False)
    if cov.ndim == 0:
        return None

    _, eigvecs = np.linalg.eigh(cov)
    # eigh returns ascending eigenvalues: col 0 = minor axis (closing axis), col 1 = major axis
    v_minor = eigvecs[:, 0]
    v_major = eigvecs[:, 1]
    if np.linalg.det(np.column_stack([v_major, v_minor])) < 0.0:
        v_minor = -v_minor

    proj_major = centered @ v_major
    proj_minor = centered @ v_minor
    major_min, major_max = float(np.min(proj_major)), float(np.max(proj_major))
    minor_min, minor_max = float(np.min(proj_minor)), float(np.max(proj_minor))

    extent_major = major_max - major_min
    extent_minor = minor_max - minor_min

    # Oriented bounding box center corrects residual perspective bias on the top face
    obb_offset = 0.5 * (major_min + major_max) * v_major + 0.5 * (
        minor_min + minor_max
    ) * v_minor
    center_xy = mean_xy + obb_offset
    center_z = 0.5 * (z_top + table_z)
    position_world = np.array([center_xy[0], center_xy[1], center_z], dtype=np.float64)

    yaw = wrap_yaw_symmetric(float(np.arctan2(v_minor[1], v_minor[0])))
    pixel_center = (float(np.mean(uv[:, 0])), float(np.mean(uv[:, 1])))

    return GraspCandidate(
        position_world=position_world,
        yaw=yaw,
        extent_xy=(extent_major, extent_minor),
        pixel_center=pixel_center,
        num_points=int(len(pts_world)),
        mask=mask,
    )
