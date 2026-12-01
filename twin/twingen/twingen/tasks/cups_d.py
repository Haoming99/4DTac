"""Paper Cup Stacking variant D (dataset Cups1000_D / SocketCups2000_D): Cups1000_C's task, rules and seeds, generated
in the wrist-aligned V4 twin (twin/scene, entry scene scene_paper_cups.xml).

Same paper cups, V4 nesting release, base cup in the third of the V4 sample box nearest the robot and the other two
in the remaining two thirds, 2 cm inset, every cup fully visible, a6 = 0.64 +- 0.001, cups physics overrides.  The
visibility / hand-mask checks run in the new cameras (wrist extrinsics moved ~10 mm / 3 deg); the sample box is
kept so the layout laws stay identical, and views that lose a cup reject the layout.  Seed salt = cups_c's.
"""
from __future__ import annotations

from .. import constants as C
from .base import register
from .cups_c import CupsCTask


@register("cups_d")
class CupsDTask(CupsCTask):
    name = "cups_d"
    seed_salt = "cups1000c"            # = cups_c (controlled comparison: same draws, new twin)
    twin_root = C.TWIN_ROOT_V4A
    twin_scene = "scene_paper_cups.xml"

    def meta(self) -> dict:
        m = super().meta()
        m["twin"] = {"root": str(self.twin_root), "scene": self.twin_scene, "revision": "wrist-aligned",
                     "seed_salt_shared_with": "cups_c"}
        return m
