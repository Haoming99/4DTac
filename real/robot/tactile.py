"""Robot-side pseudo-tactile inputs for flex-pi + 4DTac (twin/twingen/scripts/twin_tactile_online.py).

One trial = one episode: `observe(state8)` once per executed 20 Hz tick from the start, and `build()` at each re-plan
with the MoGe-3 depths of that capture -> (tactile_vis [2, 392, 7], tactile_cond [26]) float32. The head-camera depth
scale is the training dataset's value for the task (`<run>/tactile/moge_scale.json`, key "<task>_d").
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BUILDER = REPO / "twin" / "twingen" / "scripts" / "twin_tactile_online.py"


class PseudoTactile:
    def __init__(self, run_dir, task_key: str):
        run_dir = Path(run_dir)
        spec = importlib.util.spec_from_file_location("twin_tactile_online", BUILDER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        scales = json.loads((run_dir / "tactile" / "moge_scale.json").read_text())
        self.head_scale = float(scales[f"{task_key}_d"])
        self.tb = mod.TwinTactileOnline(run_dir / "tactile" / "tactile_kin.npz", run_dir / "camera_intrinsics.json",
                                        head_scale=self.head_scale)

    @property
    def n(self) -> int:
        return len(self.tb.hist)

    def reset(self):
        self.tb.reset()

    def observe(self, state8):
        self.tb.observe(np.asarray(state8, float))

    def build(self, depth_high_mm, depth_wrist_mm):
        x = self.tb.build(depth_high_mm, depth_wrist_mm)
        vis = np.ascontiguousarray(np.asarray(x["tactile_vis"], np.float32).reshape(2, 392, 7))
        cond = np.ascontiguousarray(np.asarray(x["tactile_cond"], np.float32).reshape(26))
        if not (np.isfinite(vis).all() and np.isfinite(cond).all()):
            raise RuntimeError("non-finite pseudo-tactile inputs")
        return vis, cond
