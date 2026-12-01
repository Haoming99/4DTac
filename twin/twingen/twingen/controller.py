"""DeltaEEController: 7-D normalized delta actions -> joint-servo ctrl.

The expert records exactly the actions this controller consumes, so replaying
the recorded actions regenerates the identical ctrl stream (gate G1).

Gripper channel: continuous commanded open fraction a[6] in [0, 1]
(1 = open, 0 = closed); ctrl[6] = 255 * (1 - clip(a[6], 0, 1)).  The binary
1.0 / 0.0 values of the StackBlock port map to exactly the same 0.0 / 255.0
ctrl values as stackgen, so the blocks regression is bit-identical.
"""
from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from . import constants as C
from .ik import IKSolver
from .scene import SceneInfo, hold_arm


class DeltaEEController:
    def __init__(self, model, data, info: SceneInfo, solver: IKSolver,
                 contact_cb=None):
        self.model, self.data, self.info = model, data, info
        self.solver = solver
        self.contact_cb = contact_cb  # called after every substep
        p = data.site_xpos[info.pinch_site].copy()
        Rm = data.site_xmat[info.pinch_site].reshape(3, 3).copy()
        self.target_p, self.target_R = p, Rm   # float32-integrated command target
        self.q_prev = data.qpos[C.ARM_Q].copy()
        self.grip_frac = 1.0                    # last commanded open fraction
        self.ik_fail = False
        self.substeps = C.substeps_for(model)   # 25 for the V4 twin (2 ms), 50 for the plastic-cups twin (1 ms)

    @staticmethod
    def normalize(dpos, drot, grip_frac):
        """Normalised float32 action from a world-frame delta and an open fraction."""
        a = np.empty(7, dtype=np.float32)
        a[:3] = np.clip(np.asarray(dpos, dtype=np.float64) / C.POS_SCALE, -C.ACTION_CLIP, C.ACTION_CLIP)
        a[3:6] = np.clip(np.asarray(drot, dtype=np.float64) / C.ROT_SCALE, -C.ACTION_CLIP, C.ACTION_CLIP)
        a[6] = np.clip(float(grip_frac), 0.0, 1.0)
        return a

    @staticmethod
    def grip_ctrl(open_frac) -> float:
        return C.GRIP_CTRL_MAX * (1.0 - float(np.clip(open_frac, 0.0, 1.0)))

    def step(self, action: np.ndarray) -> bool:
        """Apply one 7-D normalized action over SUBSTEPS. Returns IK success."""
        dpos = np.asarray(action[:3], dtype=np.float64) * C.POS_SCALE
        drot = np.asarray(action[3:6], dtype=np.float64) * C.ROT_SCALE
        grip = float(np.clip(action[6], 0.0, 1.0))
        self.target_p = self.target_p + dpos
        self.target_R = R.from_rotvec(drot).as_matrix() @ self.target_R
        q_new, ok, _, _ = self.solver.solve(self.target_p, self.target_R, self.q_prev)
        if not ok:
            self.ik_fail = True
            q_new = self.q_prev  # freeze rather than jump
        grip_ctrl = C.GRIP_CTRL_MAX * (1.0 - grip)
        for k in range(1, self.substeps + 1):
            alpha = k / self.substeps
            self.data.ctrl[:6] = self.q_prev + alpha * (q_new - self.q_prev)
            self.data.ctrl[6] = grip_ctrl
            hold_arm(self.data)
            mujoco.mj_step(self.model, self.data)
            if self.contact_cb is not None:
                self.contact_cb(self.data)
        self.q_prev = q_new
        self.grip_frac = grip
        return ok
