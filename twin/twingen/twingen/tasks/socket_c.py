"""Socket Plugging variant C (dataset Socket1000_C / SocketCups2000_C): Socket1000_A's task (58 deg grasp tilt, charger
on the fixed-camera side of the strip, outlet top_0, prompt, expert, physics, success) with two changes.

1. Lower grasp.  The pinch height in the charger frame is drawn per episode, zc ~ U(17.29 - 0.5, 17.29 + 0.5) mm, so
   that the lowest point of the gripper (the finger pads; the next lowest hand part is ~7 mm higher) is
   5.0 +- 0.5 mm above the table at the grasp.  Socket1000_A used zc = 18.0 mm and measured 5.71 mm in all 1000
   episodes (runs/socketcups2000_a/clearance_socket_a.json); the charger lies flat on the table, so the pad
   clearance moves 1:1 with zc.  zc is stored in the layout and re-applied in apply_layout (Phase B, G1).
2. Strip pose randomised about its stored V4 pose: x, y ~ U(-25, +25) mm and yaw ~ U(-5, +5) deg about world z
   through the strip origin (V4 / A: +-5 mm, +-2 deg).  The whole strip shell must project inside both initial
   camera views (12 px margin) and clear of the rendered hand masks.  The strip / cord exclusion boxes and the
   camera-side rule are evaluated in the strip's rotated frame (V4 / A: translation only).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .. import constants as C
from .base import register
from .socket import hand_in_charger
from .socket_a import SocketATask

PAD_CLEARANCE_A_MM = 5.71      # Socket1000_A lowest pad point above the table at the grasp (zc 18.0 mm)
ZC_A_M = 0.018


@register("socket_c")
class SocketCTask(SocketATask):
    name = "socket_c"
    seed_salt = "socket1000c"
    STRIP_DXY = 0.025
    STRIP_DYAW_DEG = 5.0
    STRIP_HOLD_TRIES = 200     # strip pose drawn uniformly, then up to 200 charger tries for it before a redraw:
                               # joint redraws weight strip poses by charger acceptance (S2: y-offset bins 118..282)
    ZC_NOM = ZC_A_M - (PAD_CLEARANCE_A_MM - 5.0) * 1e-3     # 0.01729
    ZC_JIT = 0.0005
    ZC_M = ZC_NOM                                          # until a layout sets the episode's value

    def _set_zc(self, zc: float) -> None:
        self.ZC_M = float(zc)
        self.R_HC, self.P_HC = hand_in_charger(self.ALPHA_DEG, self.ZC_M)

    @staticmethod
    def pad_clearance_mm(zc: float) -> float:
        return PAD_CLEARANCE_A_MM + (float(zc) - ZC_A_M) * 1e3

    # -- layout -------------------------------------------------------------------
    def sample_layout(self, rng, model, data, info, solver) -> Optional[dict]:
        zc = float(self.ZC_NOM + rng.uniform(-self.ZC_JIT, self.ZC_JIT))
        self._set_zc(zc)            # the IK / collision pre-check uses this episode's grasp
        lay = super().sample_layout(rng, model, data, info, solver)
        if lay is not None:
            lay["zc"] = zc
            lay["pad_clearance_mm_nominal"] = round(self.pad_clearance_mm(zc), 3)
            lay["strip_draws"] = (int(lay["tries"]) - 1) // self.STRIP_HOLD_TRIES + 1
        return lay

    def apply_layout(self, model, data, info, layout: dict, model_only: bool = False) -> None:
        if "zc" in layout:
            self._set_zc(layout["zc"])
        super().apply_layout(model, data, info, layout, model_only=model_only)

    def _strip_frame_xy(self, pts_xy, sdx, sdy, sdyaw):
        """World xy (..., 2) -> where they lie relative to the strip moved back to its stored pose (inverse of the
        strip perturbation: translation by (sdx, sdy) and rotation by sdyaw about world z through the strip origin)."""
        p0 = self._o["strip_pos0"][:2]
        rel = np.asarray(pts_xy, float) - (p0 + np.array([sdx, sdy]))
        c, s = np.cos(sdyaw), np.sin(sdyaw)
        return p0 + np.stack([c * rel[..., 0] + s * rel[..., 1], -s * rel[..., 0] + c * rel[..., 1]], axis=-1)

    def _in_strip_box(self, x, y, sdx, sdy, sdyaw) -> bool:
        lo, hi = self._o["strip_aabb"]
        xs, ys = self._strip_frame_xy(np.array([x, y]), sdx, sdy, sdyaw)
        return bool(lo[0] <= xs <= hi[0] and lo[1] <= ys <= hi[1])

    def _in_cord_box(self, x, y, sdx, sdy, sdyaw) -> bool:
        o = self._o
        if o["cord_aabb"] is None:
            return False
        clo, chi = o["cord_aabb"]
        r = o["charger_radius"]
        xs, ys = self._strip_frame_xy(np.array([x, y]), sdx, sdy, sdyaw)
        return bool(clo[0] - r <= xs <= chi[0] + r and clo[1] - r <= ys <= chi[1] + r)

    def _layout_side_ok(self, x, y, yaw, sdx, sdy, sdyaw=0.0) -> bool:
        """Charger on the fixed-camera side of the strip: every charger hull/blade point beyond the near edge of the
        rotated, rbound-inflated strip AABB."""
        lo, _ = self._o["strip_aabb"]
        pts = self._charger_pts_world(x, y, yaw)
        ys = self._strip_frame_xy(pts[:, :2], sdx, sdy, sdyaw)[:, 1]
        return bool(np.all(ys < lo[1]))

    def _strip_view_reject(self, strip_pos, strip_R, info, cams) -> Optional[str]:
        shell = self._o["strip_shell_body"]
        assert shell is not None, "socket_strip_visual mesh missing"
        pts = shell @ strip_R.T + strip_pos
        for name in (C.CAM_FIXED, C.CAM_WRIST):
            if not self._visible(pts, cams[name]):
                return f"strip_vis_{name}"
            if self._hand_occluded(pts, info, name, cams[name]):
                return f"strip_handmask_{name}"
        return None

    # -- bookkeeping ----------------------------------------------------------------
    def caption(self, layout: dict, settled: dict, n_frames: int) -> str:
        s = super().caption(layout, settled, n_frames).replace("socket |", "socket C |", 1)
        if "zc" in layout:
            s += f" | pads {self.pad_clearance_mm(layout['zc']):.2f} mm above table at grasp"
        return s

    def meta(self) -> dict:
        d = super().meta()
        d["variant"] = ("C: Socket1000_A's task (grasp tilt 58 deg from vertical, charger on the fixed-camera side of the "
                        "strip, outlet top_0, prompt, expert, physics) with a lower grasp (lowest gripper point = finger "
                        "pads 5.0 +- 0.5 mm above the table, A: 5.71 mm) and a randomised strip pose (+-25 mm in x and y, "
                        "+-5 deg yaw about its stored V4 pose; A: +-5 mm, +-2 deg) that keeps the whole strip in both "
                        "initial camera views")
        d["grasp_height"] = {"zc_m": {"law": "uniform", "nominal": self.ZC_NOM, "half_width": self.ZC_JIT},
                             "pad_clearance_mm": {"nominal": 5.0, "range": [4.5, 5.5]},
                             "reference": f"Socket1000_A: zc {ZC_A_M * 1e3:g} mm -> pads {PAD_CLEARANCE_A_MM} mm "
                                            "above the table in all 1000 episodes; slope 1"}
        d["strip_randomisation"] = {"x_m": [-self.STRIP_DXY, self.STRIP_DXY], "y_m": [-self.STRIP_DXY, self.STRIP_DXY],
                                    "yaw_deg": [-self.STRIP_DYAW_DEG, self.STRIP_DYAW_DEG],
                                    "law": f"uniform; each strip draw is kept for up to {self.STRIP_HOLD_TRIES} charger tries "
                                           "(redrawn if none passes), so strip poses are uniform over the feasible set",
                                    "about": "stored V4 strip pose (origin (0, -0.44958) m, identity rotation); yaw about "
                                             "world z through the strip origin",
                                    "visibility": "whole strip shell inside both initial camera views (12 px margin) "
                                                  "and clear of the rendered hand masks"}
        d["nominal_entry_world"] = "per episode (settled.entry_pos): the strip pose is randomised"
        d["charger_side"] = ("always on the fixed-camera side of the strip: every charger hull/blade point beyond the near "
                             "edge of the rotated, rbound-inflated strip AABB")
        return d
