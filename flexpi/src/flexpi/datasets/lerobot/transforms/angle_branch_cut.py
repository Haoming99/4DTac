"""Re-wrap rotvec state dims away from the +-pi branch cut.

Used by the UniVTAC task configs on both train and val splits. The deploy server
applies the same re-wrap to live state
(univtac_policy/FlexPiTactile/flexpi_server.py, `state_wraps`).
"""
import logging
import math
from typing import Any, Dict, Sequence

import torch

logger = logging.getLogger(__name__)


class WrapAngleBranchCut:
    """Re-wrap selected state dims onto `[center - pi, center + pi)`.

    Args:
        dims: indices into the state vector's last axis to re-wrap.
        center: centre of the new branch. The cut lands at `center + pi`.
        state_key: which entry of `batch["state"]` to act on.
        guard_rad: if any sample lands within this many radians of the NEW cut,
            log a warning once -- that means this centre is no longer a safe
            choice for the data and the discontinuity has come back.
    """

    def __init__(
        self,
        dims: Sequence[int] = (3,),
        center: float = math.pi,
        state_key: str = "default",
        guard_rad: float = 0.3,
    ) -> None:
        self.dims = tuple(int(d) for d in dims)
        self.center = float(center)
        self.state_key = str(state_key)
        self.guard_rad = float(guard_rad)
        self._warned = False

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        state = batch.get("state")
        if not isinstance(state, dict) or self.state_key not in state:
            return batch

        s = state[self.state_key]
        if not torch.is_tensor(s):
            return batch

        s = s.clone()
        two_pi = 2.0 * math.pi
        for d in self.dims:
            if d >= s.shape[-1]:
                raise IndexError(
                    f"WrapAngleBranchCut: dim {d} out of range for state of width "
                    f"{s.shape[-1]} (key {self.state_key!r})"
                )
            theta = s[..., d]
            # wrap (theta - center) into [-pi, pi), then shift back
            rewrapped = torch.remainder(theta - self.center + math.pi, two_pi) - math.pi
            if not self._warned and rewrapped.numel():
                # distance to the new cut, which sits at +/-pi in the shifted frame
                near = (math.pi - rewrapped.abs()).min().item()
                if near < self.guard_rad:
                    logger.warning(
                        "WrapAngleBranchCut: a sample sits %.3f rad from the new "
                        "branch cut on state dim %d (centre=%.3f). The "
                        "discontinuity this transform exists to remove may be "
                        "back; re-check the angle distribution.",
                        near, d, self.center,
                    )
                    self._warned = True
            s[..., d] = rewrapped + self.center
        batch["state"] = {**state, self.state_key: s}
        return batch

    def backward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        # State is an input only and actions are body-frame deltas: nothing to undo.
        return batch
