#!/usr/bin/env python3
"""Closed-loop 3D waypoint trajectory tracking demo on the 6-DOF MuJoCo arm."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from robot_sim_lab import ArmSimEnv

WAYPOINTS = np.array(
    [
        [0.34, 0.14, 0.72],
        [0.40, -0.12, 0.66],
        [0.38, -0.10, 0.54],
        [0.30, 0.16, 0.64],
    ],
    dtype=np.float64,
)


def run_demo(steps_per_waypoint: int = 120, save_plot: Path | None = None) -> None:
    env = ArmSimEnv()
    obs = env.reset()
    print(f"Initial EE position (m): {np.round(obs['ee_pos'], 4)}")
    print("-" * 62)

    ee_history: list[np.ndarray] = []
    target_history: list[np.ndarray] = []

    for idx, target in enumerate(WAYPOINTS, start=1):
        for _ in range(steps_per_waypoint):
            obs = env.step_ik(target, damping=0.05, max_delta=0.10, n_substeps=5)
            ee_history.append(obs["ee_pos"])
            target_history.append(target.copy())

        err_mm = float(np.linalg.norm(target - obs["ee_pos"]) * 1000.0)
        print(
            f"Waypoint {idx}: target={np.round(target, 3)} | "
            f"actual={np.round(obs['ee_pos'], 3)} | error={err_mm:.2f} mm"
        )

    if save_plot is not None:
        import matplotlib.pyplot as plt

        ee_arr = np.vstack(ee_history)
        tgt_arr = np.vstack(target_history)
        dt = env.model.opt.timestep * 5
        t = np.arange(len(ee_arr)) * dt

        fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
        labels = ("X (m)", "Y (m)", "Z (m)")
        for axis_idx, ax in enumerate(axes):
            ax.plot(t, tgt_arr[:, axis_idx], "--", label="Target", linewidth=1.6)
            ax.plot(t, ee_arr[:, axis_idx], "-", label="Actual EE", linewidth=1.8)
            ax.set_ylabel(labels[axis_idx])
            ax.grid(True, alpha=0.3)
        axes[0].set_title("6-DOF Arm Closed-Loop IK Waypoint Tracking (MuJoCo)")
        axes[0].legend(loc="upper right")
        axes[-1].set_xlabel("Simulation Time (s)")
        fig.tight_layout()

        save_plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_plot, dpi=150)
        plt.close(fig)
        print("-" * 62)
        print(f"Saved trajectory plot to: {save_plot}")

    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps",
        type=int,
        default=120,
        help="Control steps per waypoint (default: 120).",
    )
    parser.add_argument(
        "--save-plot",
        type=Path,
        default=None,
        help="Optional path to save XYZ tracking curve PNG (e.g. outputs/ik_tracking.png).",
    )
    args = parser.parse_args()
    run_demo(steps_per_waypoint=args.steps, save_plot=args.save_plot)


if __name__ == "__main__":
    main()
