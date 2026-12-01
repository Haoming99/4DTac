"""Damped-least-squares IK on the rq_pinch site with capture-branch guards."""
from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from . import constants as C


class IKSolver:
    def __init__(self, model: mujoco.MjModel, pinch_site: int):
        self.model = model
        self.site = pinch_site
        self.data = mujoco.MjData(model)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def branch_ok(self, q: np.ndarray) -> bool:
        """Reject IK solutions off the capture branch.

        Windows: pan +-PAN_WINDOW, shoulder lift +-SHOULDER_WINDOW (excludes the
        elbow-down fold with the forearm inside the robot pillar), elbow in
        [-pi+0.05, -ELBOW_MIN], wrist 1 +-WRIST1_WINDOW, wrist 2 +-WRIST2_WINDOW.
        Top-down (blocks/cups) poses stay within 0.9 / 1.5 rad of capture on q1 /
        q3, so the two new windows cannot affect them."""
        cap = C.CAPTURE_QPOS_ARM
        if abs(q[0] - cap[0]) > C.PAN_WINDOW:
            return False
        if abs(q[1] - cap[1]) > C.SHOULDER_WINDOW:
            return False
        if not (-np.pi + 0.05 <= q[2] <= -C.ELBOW_MIN):
            return False
        if abs(q[3] - cap[3]) > C.WRIST1_WINDOW:
            return False
        if abs(q[4] - cap[4]) > C.WRIST2_WINDOW:
            return False
        return True

    def solve(self, target_pos, target_R, q_init):
        """Returns (q, converged, pos_err, rot_err)."""
        d = self.data
        # arm joints only; object free-joint quats keep their model defaults
        d.qpos[C.ARM_Q] = q_init
        q = np.array(q_init, dtype=np.float64)
        for _ in range(C.IK_MAX_ITERS):
            d.qpos[C.ARM_Q] = q
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            p = d.site_xpos[self.site]
            Rm = d.site_xmat[self.site].reshape(3, 3)
            e_pos = target_pos - p
            e_rot = R.from_matrix(target_R @ Rm.T).as_rotvec()
            if np.linalg.norm(e_pos) < C.IK_POS_TOL and np.linalg.norm(e_rot) < C.IK_ROT_TOL:
                return q, self.branch_ok(q), float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot))
            mujoco.mj_jacSite(self.model, d, self._jacp, self._jacr, self.site)
            J = np.vstack([self._jacp[:, :6], self._jacr[:, :6]])
            e = np.concatenate([e_pos, e_rot])
            JJt = J @ J.T + (C.IK_DAMP ** 2) * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, e)
            # nullspace bias toward the capture configuration
            Jpinv = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), np.eye(6))
            N = np.eye(6) - Jpinv @ J
            dq = dq + C.IK_NULL_GAIN * (N @ (C.CAPTURE_QPOS_ARM - q))
            step = np.linalg.norm(dq)
            if step > C.IK_STEP_CLAMP:
                dq *= C.IK_STEP_CLAMP / step
            q = q + dq
        d.qpos[C.ARM_Q] = q
        mujoco.mj_kinematics(self.model, d)
        p = d.site_xpos[self.site]
        Rm = d.site_xmat[self.site].reshape(3, 3)
        e_pos = float(np.linalg.norm(target_pos - p))
        e_rot = float(np.linalg.norm(R.from_matrix(target_R @ Rm.T).as_rotvec()))
        ok = e_pos < C.IK_POS_TOL and e_rot < C.IK_ROT_TOL and self.branch_ok(q)
        return q, ok, e_pos, e_rot
