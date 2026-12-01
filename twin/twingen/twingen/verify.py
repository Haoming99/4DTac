"""Gates G1 (bit-exact replay) and G2 (action-integration fidelity)."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

from . import constants as C
from . import scene as S
from .controller import DeltaEEController
from .simulate import load_trace, worker_state


def replay_gate(trace_path, task=None) -> dict:
    """G1: reset with the trace's layout (model mods re-applied), feed the
    recorded actions through a fresh controller and compare qpos every frame
    (and flexvert_xpos at the last frame for flex scenes) to 1e-9."""
    tr = load_trace(trace_path)
    w = worker_state(task if task is not None else tr.get("task"))
    task, model, info = w["task"], w["model"], w["info"]
    data, solver = w["data"], w["solver"]
    S.reset_episode(model, data, info, task, tr["layout"])
    ctrl = DeltaEEController(model, data, info, solver)
    qpos_ref = tr["qpos"]
    n = qpos_ref.shape[0]
    max_dev = 0.0
    for t in range(n):
        max_dev = max(max_dev, float(np.max(np.abs(data.qpos - qpos_ref[t]))))
        if t < n - 1:
            ctrl.step(tr["action"][t])
    res = {"max_qpos_dev": max_dev, "n_frames": int(n)}
    if model.nflex > 0 and "flexvert_last" in tr:
        fv = float(np.max(np.abs(data.flexvert_xpos - tr["flexvert_last"])))
        res["max_flexvert_dev"] = fv
        max_dev = max(max_dev, fv)
    res["ok"] = max_dev < C.G1_QPOS_TOL
    return res


def integration_gate(trace_path) -> dict:
    """G2: cumulative commanded deltas vs the measured pinch path."""
    tr = load_trace(trace_path)
    act = tr["action"].astype(np.float64)
    raw = tr["state_raw"].astype(np.float64)
    n = act.shape[0]
    p = raw[0, :3].copy()
    Rm = R.from_rotvec(raw[0, 3:6]).as_matrix()
    pos_err = np.zeros(n)
    rot_err = np.zeros(n)
    for t in range(n):
        pos_err[t] = np.linalg.norm(p - raw[t, :3])
        R_meas = R.from_rotvec(raw[t, 3:6]).as_matrix()
        rot_err[t] = np.degrees(np.linalg.norm(R.from_matrix(Rm @ R_meas.T).as_rotvec()))
        if t < n - 1:
            p = p + act[t, :3] * C.POS_SCALE
            Rm = R.from_rotvec(act[t, 3:6] * C.ROT_SCALE).as_matrix() @ Rm
    res = {
        "pos_mean_mm": float(pos_err.mean() * 1000),
        "pos_max_mm": float(pos_err.max() * 1000),
        "rot_max_deg": float(rot_err.max()),
    }
    res["ok"] = (res["pos_mean_mm"] <= C.G2_MEAN_MM and
                 res["pos_max_mm"] <= C.G2_MAX_MM and
                 res["rot_max_deg"] <= C.G2_ROT_DEG)
    return res
