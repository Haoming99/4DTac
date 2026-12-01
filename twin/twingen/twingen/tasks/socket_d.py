"""Socket Plugging variant D (dataset Socket1000_D / SocketCups2000_D): Socket1000_C's task, rules and seeds, generated
in the wrist-aligned V4 twin (twin/scene, entry scene scene_socket.xml).

Twin changes (camera intrinsics, robot, gripper, table and task assets are identical): new fixed / wrist camera
extrinsics (wrist pose with the single-image registration correction), the exact wrist-mount STL with 116 convex
collision pieces (a child body of tool0, so its pieces are hand geoms for every contact rule), the D435 housing
~14 mm further down the tool axis, a new USB harness (visual).  The sampler's visibility, hand-mask and collision
checks run against the new model, so the same layout laws (58 deg grasp, pads 5.0 +- 0.5 mm above the table, strip
+-25 mm / +-5 deg, strip visible in both views, charger on the camera side) are enforced in the new cameras; the seed
salt is socket_c's, so D and C draw the same layout stream and differ only where the twin does.
"""
from __future__ import annotations

from .. import constants as C
from .base import register
from .socket_c import SocketCTask


@register("socket_d")
class SocketDTask(SocketCTask):
    name = "socket_d"
    seed_salt = "socket1000c"          # = socket_c (controlled comparison: same draws, new twin)
    twin_root = C.TWIN_ROOT_V4A
    twin_scene = "scene_socket.xml"

    def meta(self) -> dict:
        m = super().meta()
        m["twin"] = {"root": str(self.twin_root), "scene": self.twin_scene, "revision": "wrist-aligned",
                     "seed_salt_shared_with": "socket_c"}
        return m
