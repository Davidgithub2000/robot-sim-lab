"""RGB-D tabletop perception for parallel and three-finger grippers."""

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


@dataclass
class FruitEstimate:
    """Sphere fitted to visible fruit pixels. All distances are in meters."""

    position_world: np.ndarray
    radius: float
    fit_rmse: float
    mask: np.ndarray


def detect_fruit_center(
    frame: RGBDFrame,
    t_world_cam: np.ndarray,
    table_z: float = 0.0,
    mask_fn: Callable[[np.ndarray], np.ndarray] = segment_red_object,
) -> FruitEstimate | None:
    """Locate one red, approximately spherical fruit resting on the table.

    Fit the visible cap, not its centroid. Reject missing or inconsistent depth
    and require a sphere that fits the three-finger gripper and touches the table.
    """
    mask = mask_fn(frame.rgb)
    points, uv = frame.intrinsics.unproject(frame.depth, mask=mask)
    points = transform_points(points, t_world_cam)
    above = (points[:, 2] > table_z + 0.004) & (points[:, 2] < table_z + 0.09)
    points, uv = points[above], uv[above]
    if len(points) < 80:
        return None

    # Reject isolated color matches, then trim depth discontinuities at the rim.
    near = np.linalg.norm(points - np.median(points, axis=0), axis=1) < 0.08
    for iteration in range(2):
        xyz = points[near]
        if len(xyz) < max(80, 0.65 * len(points)):
            return None
        origin = xyz.mean(axis=0)
        p = xyz - origin
        # 2 p.c + (r² - c.c) = p.p for a sphere centered at c relative to origin.
        system = np.column_stack((2 * p, np.ones(len(p))))
        fit, _, rank, _ = np.linalg.lstsq(system, np.sum(p * p, axis=1), rcond=None)
        radius_sq = fit[3] + fit[:3] @ fit[:3]
        if rank < 4 or radius_sq <= 0:
            return None
        center = origin + fit[:3]
        radius = float(np.sqrt(radius_sq))
        residual = np.linalg.norm(points - center, axis=1) - radius
        if iteration == 0:
            near = np.abs(residual) < 0.0025

    rmse = float(np.sqrt(np.mean(residual[near] ** 2)))
    if not 0.020 <= radius <= 0.036 or rmse > 0.0015:
        return None
    if abs(center[2] - table_z - radius) > 0.004:
        return None
    if np.min(np.ptp(xyz[:, :2], axis=0)) < 1.2 * radius:
        return None
    inliers = np.zeros(frame.depth.shape, dtype=bool)
    inliers[uv[near, 1], uv[near, 0]] = True
    return FruitEstimate(center, radius, rmse, inliers)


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
