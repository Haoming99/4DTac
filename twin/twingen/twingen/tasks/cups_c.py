"""Paper Cup Stacking variant C (dataset Cups1000_C / SocketCups2000_C): the SocketCups2000_V4 paper-cup task with its
nesting release (the held cup is lowered over the stack until it seats, then the gripper opens over 0.6 s with xy
re-centring; not the Cups1000_A free-fall drop) and the V4 grasp recipe, prompt, physics, contact rules and success
criteria, with two changes.

1. Layout.  The V4 sample box (x -0.25..0.06 m, y -0.57..-0.35 m: the table area the initial wrist camera sees) is
   split at one third of its depth from the robot side, y_div = -0.35 - 0.22/3 = -0.4233 m.  The base cup (the cup
   the other two are stacked on; layout index 0) is drawn in the third nearer the robot base, the other two in the
   remaining two thirds, and every cup centre keeps 2 cm from the outer border of the box:
       base   x ~ U(-0.23, 0.04), y ~ U(-0.4233, -0.37)
       others x ~ U(-0.23, 0.04), y ~ U(-0.55, -0.4233)
   All V4 checks still apply (every cup completely inside both camera views with 12 px margin, hand masks, centre
   distance >= 12.5 cm, projected hull overlap <= 10 %, the 2-stack top visible in both cameras, IK pre-check); the
   stack-top rule leaves the base cup y <= ~-0.385 m.  The stacking rule (base = largest y, then by distance) picks
   cup index 0 as the base in every layout.
2. Gripper openness while holding a cup: commanded open fraction a6 ~ U(0.639, 0.641) per episode (V4 / A: 0.64).
"""
from __future__ import annotations

import numpy as np

from .base import register
from .cups import CupsExpert, CupsTask, REGION_X, REGION_Y, gap_mm


class CupsCExpert(CupsExpert):
    """V4 CupsExpert; the holding open fraction is drawn after all V4 draws (so their stream is unchanged)."""

    def __init__(self, rng, model, info, settled, task, cycles=(0, 1)):
        super().__init__(rng, model, info, settled, task, cycles=cycles)
        self.a6 = float(np.clip(task.A6_GRASP + rng.uniform(-task.A6_JIT, task.A6_JIT), *task.A6_RANGE))


@register("cups_c")
class CupsCTask(CupsTask):
    name = "cups_c"
    seed_salt = "cups1000c"
    BORDER_M = 0.02
    Y_DIV = REGION_Y[1] - (REGION_Y[1] - REGION_Y[0]) / 3.0     # -0.42333: one third of the box depth from the robot side
    A6_JIT = 0.001

    def _cup_bounds(self):
        (x0, x1), (y0, y1), b = self.REGION_X, self.REGION_Y, self.BORDER_M
        xlo, xhi = np.full(3, x0 + b), np.full(3, x1 - b)
        ylo = np.array([self.Y_DIV, y0 + b, y0 + b])
        yhi = np.array([y1 - b, self.Y_DIV, self.Y_DIV])
        return xlo, xhi, ylo, yhi

    def make_expert(self, rng, model, data, info, settled: dict, cycles=(0, 1)) -> CupsCExpert:
        self._order = [int(v) for v in settled["order"]]
        self._settled = settled
        self._stats = self._fresh_stats()
        self._expert = CupsCExpert(rng, model, info, settled, self, cycles=cycles)
        return self._expert

    def episode_stats(self) -> dict:
        ex = self._expert
        if ex is None:
            return {}
        return {"a6": float(ex.a6), "pad_gap_mm": round(gap_mm(ex.a6), 3), "h_g": float(ex.h_g),
                "psi_deg": float(np.degrees(ex.psi))}

    def meta(self) -> dict:
        d = super().meta()
        xlo, xhi, ylo, yhi = self._cup_bounds()
        d["variant"] = ("C: SocketCups2000_V4 paper-cup nesting (lower the held cup until seated, 0.6 s open with "
                        "re-centring) with the base cup drawn in the third of the sample box nearest the robot base and "
                        "the other two in the remaining two thirds (2 cm from the outer border), and the holding open "
                        "fraction a6 ~ U(0.639, 0.641) per episode (V4: 0.64). Grasp height, tool yaw, timing jitter, "
                        "prompt, physics, contact rules and success criteria as in SocketCups2000_V4 / Cups1000_A.")
        d["region"] = dict(d["region"], border_inset_m=self.BORDER_M, y_div_m=round(self.Y_DIV, 5),
                           base_cup={"x": [float(xlo[0]), float(xhi[0])], "y": [float(ylo[0]), float(yhi[0])]},
                           other_cups={"x": [float(xlo[1]), float(xhi[1])], "y": [float(ylo[1]), float(yhi[1])]},
                           note="base = layout index 0 (largest y); the 2-stack-top visibility rule leaves base y <= ~-0.385 m")
        d["grasp"] = dict(d["grasp"], commanded_open_fraction={"law": "uniform", "nominal": self.A6_GRASP,
                                                               "half_width": self.A6_JIT},
                          pad_gap_mm_at_a6=[round(gap_mm(self.A6_GRASP + self.A6_JIT), 2),
                                            round(gap_mm(self.A6_GRASP - self.A6_JIT), 2)])
        return d
