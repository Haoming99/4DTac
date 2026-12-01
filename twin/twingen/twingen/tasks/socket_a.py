"""Socket Plugging variant A (dataset Socket1000_A / SocketCups2000_A): identical task, layout randomisation,
outlet, prompt and expert to `socket`, except that the charger is grasped with a MORE UPRIGHT tool
(58 deg from vertical instead of 60 deg) and a 2.5 mm higher pinch, so that the wrist-camera mount on the
flange stays farther above the table at the grasp.  Because the hand-in-charger transform is fixed for the
episode, the hand at the outlet is correspondingly flatter (tool axis 58 deg below the horizontal).

Chosen from a feasibility scan: the grasp tilt and the insertion pitch are
the same angle, and below ~57 deg the UR5 forearm/wrist-2 collision geoms touch at the seated pose (0 margin at
55-56 deg, infeasible IK at <= 50 deg).  58 deg keeps a 2.2 mm self-collision margin (V4: 5.4 mm) and gives,
at the grasp: mount plate ~17 mm (V4 8.7), camera housing ~32 mm (V4 25), closed pads ~5.7 mm (V4 3.9).
"""
from __future__ import annotations

import numpy as np

from .base import register
from .socket import SocketTask


@register("socket_a")
class SocketATask(SocketTask):
    name = "socket_a"
    seed_salt = "socket1000a"
    ALPHA_DEG = 58.0
    ZC_M = 0.018

    def _layout_side_ok(self, x, y, yaw, sdx, sdy, sdyaw=0.0) -> bool:
        """Charger always on the fixed-camera side of the strip: every charger hull/blade point must lie beyond
        the strip's near edge (the rbound-inflated strip AABB, shifted by the strip's y jitter), i.e. at smaller y
        than the strip (the fixed camera sits at y = -1.02 m, the robot base at y = 0)."""
        lo, _ = self._o["strip_aabb"]
        pts = self._charger_pts_world(x, y, yaw)
        return bool(np.all(pts[:, 1] < lo[1] + sdy))

    def meta(self) -> dict:
        d = super().meta()
        d["variant"] = ("A: more upright grasp so the wrist-camera mount clears the table: grasp tilt "
                        f"{self.ALPHA_DEG:g} deg from vertical (V4: 60), pinch {self.ZC_M*1e3:g} mm above the charger "
                        "centre (V4: 15.5); outlet top_0, prompt and strip perturbation as in SocketCups2000_V4")
        d["charger_side"] = ("always on the fixed-camera side of the strip (whole charger at smaller y than the strip's "
                             "near edge, y < -0.524 m + strip jitter); position and yaw randomised within that region "
                             "under the same both-camera visibility, reach and IK/collision pre-checks")
        return d
