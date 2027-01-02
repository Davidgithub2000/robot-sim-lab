"""Shared JAKA wrist camera and top-down positioning for both grippers."""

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
from robot_sim_lab.jaka_zu5 import JakaZu5Env, top_down_flange_orientation


class JakaZu5D435Env(JakaZu5Env):
    """Rigid D435 mount on the flange, independent of the selected tool TCP."""

    def __init__(
        self,
        model_path: str | Path | mujoco.MjSpec | mujoco.MjModel,
        *,
        ee_site_name: str,
        flange_site_name: str,
        gravity_compensation: bool,
        camera_width: int,
        camera_height: int,
        depth_noise_scale: float,
        seed: int | None,
        camera_name: str = "d435_cam",
    ) -> None:
        super().__init__(
            model_path=model_path,
            ee_site_name=ee_site_name,
            gravity_compensation=gravity_compensation,
        )
        self.flange_site_id = self.model.site(flange_site_name).id
        self.camera = SimRealSenseD435(
            model=self.model,
            data=self.data,
            camera_name=camera_name,
            width=camera_width,
            height=camera_height,
            depth_noise_scale=depth_noise_scale,
            seed=seed,
        )
        self._t_flange_cam = self.camera.get_flange_to_camera_extrinsics(self.flange_site_id)

    def get_flange_pose(self) -> np.ndarray:
        """Return 4x4 ``T_world_flange`` transform from robot forward kinematics."""
        mujoco.mj_fwdPosition(self.model, self.data)
        return make_transform(
            self.data.site_xmat[self.flange_site_id],
            self.data.site_xpos[self.flange_site_id],
        )

    def get_eye_in_hand_extrinsics(self) -> np.ndarray:
        """Return calibrated rigid 4x4 ``T_flange_cam_opt`` extrinsics."""
        return self._t_flange_cam.copy()

    def get_camera_world_pose_from_fk(self) -> np.ndarray:
        """Compute 4x4 ``T_world_cam_opt`` via flange FK and calibrated extrinsics."""
        return compute_world_to_camera_eye_in_hand(self.get_flange_pose(), self._t_flange_cam)

    def capture_rgbd(self) -> RGBDFrame:
        """Capture an aligned RGB-D frame from the wrist-mounted D435 camera."""
        # Synchronize site and camera poses with the last integrated joint state.
        mujoco.mj_fwdPosition(self.model, self.data)
        return self.camera.get_frame()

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
        """Move the configured TCP smoothly to top-down ``(target_pos, yaw)`` using 6-DOF Pose IK."""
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

    def close(self) -> None:
        self.camera.close()
        super().close()
