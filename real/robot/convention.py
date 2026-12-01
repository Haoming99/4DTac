"""State and action conventions of the twin datasets (and therefore of the real-robot checkpoints).

STATE (8-D, UR controller base frame). The pinch point is the twin's `rq_pinch` site: tool0 + 163.8 mm along tool0 +z,
pinch frame = tool0 rotated -90 deg about z (pinch x = tool0 -y, pinch y = tool0 +x).

    state = [p_pinch + p_off, rotvec(R_pinch @ R_fix), +0.042 * open_frac, -0.042 * open_frac]

with p_off / R_fix from the run's `state_convention.json`. open_frac is the MEASURED opening: the Robotiq position
register is mapped to the pad gap (robot.json `gripper.count_to_gap`), the gap to the twin's command through the twin's
free-air gap table (state_convention.json), and open_frac = 1 - ctrl / 255. The rotation vector is kept on the branch
closest to the previous one (episode start: the dataset mean), as in the training data.

ACTIONS (20 Hz, raw units, [T, 7]): a[:3] * 0.05 m and a[3:6] * 0.5 rad move the COMMANDED pinch target (base frame,
rotation left-multiplied); a[6] is the commanded open fraction (never thresholded), sent to the gripper as the
register round(255 * (1 - a6)).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

PINCH_Z = 0.1638                                        # tool0 -> pinch along tool0 +z
R_TOOL0_PINCH = Rotation.from_euler("z", -90, degrees=True).as_matrix()
OPEN_HALF = 0.042


def pose6_to_T(pose6) -> np.ndarray:
    """UR pose [x, y, z, rx, ry, rz] -> 4x4."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(np.asarray(pose6[3:6], float)).as_matrix()
    T[:3, 3] = np.asarray(pose6[:3], float)
    return T


def T_to_pose6(T) -> list:
    T = np.asarray(T, float)
    return [*T[:3, 3].tolist(), *Rotation.from_matrix(T[:3, :3]).as_rotvec().tolist()]


def pinch_from_tool0(T_tool0) -> tuple[np.ndarray, np.ndarray]:
    T = np.asarray(T_tool0, float)
    return T[:3, 3] + T[:3, :3] @ np.array([0.0, 0.0, PINCH_Z]), T[:3, :3] @ R_TOOL0_PINCH


def tool0_from_pinch(p_pinch, R_pinch) -> np.ndarray:
    R_tool0 = np.asarray(R_pinch, float) @ R_TOOL0_PINCH.T
    T = np.eye(4)
    T[:3, :3] = R_tool0
    T[:3, 3] = np.asarray(p_pinch, float) - R_tool0 @ np.array([0.0, 0.0, PINCH_Z])
    return T


def continuous_rotvec(R, ref) -> np.ndarray:
    """Rotation vector of R on the branch closest to `ref` (axis * (theta + 2 pi k), k = -1, 0, 1)."""
    rv = Rotation.from_matrix(np.asarray(R, float)).as_rotvec()
    theta = float(np.linalg.norm(rv))
    if theta < 1e-9:
        return rv
    axis = rv / theta
    return min((axis * (theta + 2.0 * np.pi * k) for k in (-1, 0, 1)), key=lambda c: float(np.linalg.norm(c - ref)))


class TwinConvention:
    def __init__(self, run_dir, gripper_cfg: dict):
        run_dir = Path(run_dir)
        sc = json.loads((run_dir / "state_convention.json").read_text())
        if not sc.get("enabled", False):
            raise ValueError(f"{run_dir}/state_convention.json is not enabled")
        self.p_off = np.asarray(sc["p_off"], float).reshape(3)
        self.R_fix = np.asarray(sc["R_fix"], float).reshape(3, 3)
        act = sc["action"]
        self.pos_scale, self.rot_scale = float(act["pos_scale_m"]), float(act["rot_scale_rad"])
        self.gap_table = self._twin_gap_table(sc)
        stats = json.loads((run_dir / "dataset_stats.json").read_text())
        self.rv_ref0 = np.asarray(stats["state"]["default"]["global_mean"], float)[3:6]
        self.rv_ref = self.rv_ref0.copy()
        counts = np.asarray(gripper_cfg["count_to_gap"]["counts"], float)
        gaps = np.asarray(gripper_cfg["count_to_gap"]["gap_m"], float)
        if not (np.all(np.diff(counts) > 0) and np.all(np.diff(gaps) < 0)):
            raise ValueError("gripper.count_to_gap must be strictly increasing in counts, decreasing in gap")
        self.counts, self.gaps = counts, gaps

    @staticmethod
    def _twin_gap_table(sc: dict):
        """(ctrl [n], pad gap m [n]) of the twin's 2F-85 command in free air, ctrl increasing, gap decreasing."""
        for task in sc.get("tasks", {}).values():
            g = (task.get("meta") or {}).get("gripper")
            if isinstance(g, dict) and "gap_table_ctrl" in g:
                ctrl, gap = np.asarray(g["gap_table_ctrl"], float), np.asarray(g["gap_table_mm"], float) / 1000.0
                if not (ctrl[0] == 0 and ctrl[-1] == 255 and np.all(np.diff(ctrl) > 0) and np.all(np.diff(gap) < 0)):
                    raise ValueError("twin gap table must be monotonic over ctrl 0..255")
                return ctrl, gap
        raise ValueError("state_convention.json has no twin gripper gap table")

    def reset(self):
        self.rv_ref = self.rv_ref0.copy()

    def gap_from_count(self, count: float) -> float:
        return float(np.interp(float(count), self.counts, self.gaps))

    def open_frac(self, count: float) -> float:
        gap = self.gap_from_count(count)
        ctrl, gap_m = self.gap_table
        return float(np.clip(1.0 - np.interp(gap, gap_m[::-1], ctrl[::-1]) / 255.0, 0.0, 1.0))

    def state8(self, p_pinch, R_pinch, gripper_count: float, update: bool = True) -> np.ndarray:
        rv = continuous_rotvec(np.asarray(R_pinch, float) @ self.R_fix, self.rv_ref)
        if update:
            self.rv_ref = rv
        g = self.open_frac(gripper_count)
        return np.concatenate([np.asarray(p_pinch, float) + self.p_off, rv, [OPEN_HALF * g, -OPEN_HALF * g]])

    def step_target(self, p, R, a7):
        """Integrate one action into the commanded pinch target."""
        a = np.clip(np.asarray(a7, float)[:6], -1.0, 1.0)
        p = np.asarray(p, float) + self.pos_scale * a[:3]
        R = Rotation.from_rotvec(self.rot_scale * a[3:6]).as_matrix() @ np.asarray(R, float)
        return p, R

    @staticmethod
    def gripper_register(a6: float) -> int:
        g = float(np.clip(a6, 0.0, 1.0))
        return int(np.clip(round(255.0 * (1.0 - g)), 0, 255))
