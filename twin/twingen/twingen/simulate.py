"""Phase A: run one scripted attempt -> trace (dict) or a failure record.

Loop (per 20 Hz control frame t, frame 0 = settled scene at the capture pose):
    record qpos / state / extras of frame t
    cmd = expert.step(t+1, model, data, info, ctrl.target_p, ctrl.target_R)
    a   = normalize(cmd.target_p - ctrl.target_p,
                    rotvec(cmd.target_R @ ctrl.target_R.T), cmd.grip)      (float32)
    record a as action[t]; ctrl.step(a) (ContactMonitor runs every substep);
    core frame checks + task.frame_rule; cmd.done -> frame t+1 is the last
    frame (recorded with a zero-delta action); t+1 >= task.max_frames -> 'timeout'.
Then task.success(...).

`stackgen_exact` mode (task.stackgen_exact = True and the expert provides
open_loop_delta(t)): the delta is taken from the open-loop stream in float64
exactly as stackgen/simulate.py did (stream[t+1]-stream[t], quaternion
product), so the blocks regression (CP1) is bit-comparable.

Plugins may raise filters.FilterViolation(reason) anywhere (sampler, expert,
make_expert) to fail the attempt with that reason.
"""
from __future__ import annotations

import hashlib
import json
import os
import traceback
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from . import constants as C
from . import filters as F
from . import scene as S
from .controller import DeltaEEController
from .ik import IKSolver
from .tasks.base import get_task

_WORKER: dict = {}


def seed_from_string(seed_str: str) -> int:
    h = hashlib.sha256(seed_str.encode()).hexdigest()
    return int(h[:8], 16) & 0x7FFFFFFF


def attempt_seed(task, k: int) -> tuple[str, int]:
    s = task.seed_string(int(k), C.BASE_SEED)
    return s, seed_from_string(s)


def _init_worker(task):
    """Pool initializer.  `task` is a TaskSpec instance or a task name."""
    try:
        os.nice(C.NICE)
    except OSError:
        pass
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    if isinstance(task, str):
        task = get_task(task)
    model = S.load_model(task)
    info = S.analyze(model, task)
    try:
        from . import layout as L
        info.hand_masks = L.get_masks(task)
    except FileNotFoundError:
        info.hand_masks = {}
    _WORKER.clear()
    _WORKER.update(task=task, task_name=task.name, model=model, info=info,
                   data=mujoco.MjData(model), solver=IKSolver(model, info.pinch_site))
    return _WORKER


def worker_state(task=None) -> dict:
    """model/info/data/solver/task of this process (initialising if needed)."""
    name = task if isinstance(task, str) else getattr(task, "name", None)
    if "model" not in _WORKER or (name is not None and _WORKER.get("task_name") != name):
        _init_worker(task if task is not None else _WORKER.get("task_name"))
    return _WORKER


def run_attempt_k(k: int) -> dict:
    """Pool entry point: attempt k for the task this worker was initialised with."""
    return run_attempt(_WORKER["task"], k)


def run_attempt(task, k: int) -> dict:
    """Returns {'k','seed','seed_string','task','task_index','scene_hash','status',
    'reason'?, 'layout'?, 'settled'?, 'n_frames'?, 'clip_count'?, 'meta'?, 'trace'?}.

    `task` may be a TaskSpec or a task name; the per-process instance created by
    the worker initialiser is used (so ids cached by task.analyze survive)."""
    w = worker_state(task)
    task, model, info = w["task"], w["model"], w["info"]
    data, solver = w["data"], w["solver"]
    seed_str, seed = attempt_seed(task, k)
    rng = np.random.default_rng(seed)
    out = {"k": int(k), "seed": seed, "seed_string": seed_str, "task": task.name,
           "task_index": int(task.task_index), "scene_hash": info.scene_hash}
    stats: dict = {}
    try:
        layout = task.sample_layout(rng, model, data, info, solver)
        if layout is None:
            raise F.FilterViolation("layout_fail")
        out["layout"] = layout
        S.reset_episode(model, data, info, task, layout)
        settled = task.settled_layout(model, data, info, layout)
        out["settled"] = settled
        expert = task.make_expert(rng, model, data, info, settled)
        exact = bool(getattr(task, "stackgen_exact", False)) and hasattr(expert, "open_loop_delta")

        monitor = F.ContactMonitor(model, info, task)
        ctrl = DeltaEEController(model, data, info, solver, contact_cb=monitor)
        max_frames = int(task.max_frames)
        qpos_tr = np.empty((max_frames, model.nq))
        act_tr = np.empty((max_frames, 7), dtype=np.float32)
        st_tr = np.empty((max_frames, 8), dtype=np.float32)
        st_raw_tr = np.empty((max_frames, 8), dtype=np.float32)
        grip_tr = np.empty(max_frames, dtype=np.float32)
        phase_tr = np.zeros(max_frames, dtype=np.uint8)
        extras: dict = {}
        clip_count = 0
        prev_rv = None
        t = 0
        cmd = None
        while True:
            qpos_tr[t] = data.qpos
            st_tr[t], st_raw_tr[t], prev_rv = S.ee_state(data, info, prev_rv)
            ex = task.record_extra(model, data, info)
            if ex:
                for kx, v in ex.items():
                    extras.setdefault(kx, []).append(np.array(v, dtype=np.float64, copy=True))
            if cmd is not None and cmd.done:
                act_tr[t] = DeltaEEController.normalize(np.zeros(3), np.zeros(3), cmd.grip)
                grip_tr[t] = act_tr[t, 6]
                phase_tr[t] = int(cmd.phase)
                n = t + 1
                break
            if t + 1 >= max_frames:
                raise F.FilterViolation("timeout")
            cmd = expert.step(t + 1, model, data, info, ctrl.target_p, ctrl.target_R)
            if getattr(cmd, "fail", None):
                raise F.FilterViolation(str(cmd.fail))
            if exact:
                dpos, drot = expert.open_loop_delta(t + 1)
            else:
                dpos = np.asarray(cmd.target_p, dtype=np.float64) - ctrl.target_p
                drot = R.from_matrix(np.asarray(cmd.target_R, dtype=np.float64) @ ctrl.target_R.T).as_rotvec()
            if np.any(np.abs(dpos / C.POS_SCALE) > C.ACTION_CLIP) or \
               np.any(np.abs(drot / C.ROT_SCALE) > C.ACTION_CLIP):
                clip_count += 1
            a = DeltaEEController.normalize(dpos, drot, cmd.grip)
            act_tr[t] = a
            grip_tr[t] = a[6]
            if t == 0:
                phase_tr[0] = int(cmd.phase)
            phase_tr[t + 1] = int(cmd.phase)
            monitor.phase = int(cmd.phase)
            monitor.t = t + 1
            ok = ctrl.step(a)
            if not ok:
                raise F.FilterViolation("ik_fail")
            F.frame_checks(model, data, info, int(cmd.phase), t + 1, stats, task)
            t += 1

        trace = dict(qpos=qpos_tr[:n].copy(), action=act_tr[:n].copy(), state=st_tr[:n].copy(),
                     state_raw=st_raw_tr[:n].copy(), grip=grip_tr[:n].copy(),
                     phase=phase_tr[:n].copy(),
                     extras={kx: np.stack(v).astype(np.float32) for kx, v in extras.items()})
        if model.nflex > 0:
            trace["flexvert_last"] = data.flexvert_xpos.copy()
        trace_view = dict(trace, layout=layout, settled=settled)
        reason = task.success(model, data, info, trace_view, settled)
        if reason is not None:
            raise F.FilterViolation(f"success:{reason}")
    except F.FilterViolation as v:
        out.update(status="fail", reason=str(v.reason))
        return out
    except Exception:  # plugin / numerical error: record, do not kill the pool
        out.update(status="error", reason="exception", traceback=traceback.format_exc()[-4000:])
        return out

    meta = {k2: float(v) for k2, v in stats.items()}
    meta.update({k2: float(v) for k2, v in monitor.stats.items()})
    ep_stats = getattr(task, "episode_stats", None)
    if callable(ep_stats):   # optional plugin hook: per-episode expert/contact maxima for the ledger
        try:
            extra = ep_stats()
            if isinstance(extra, dict):
                meta.update({str(k2): v for k2, v in extra.items()})
        except Exception as e:  # never fail a keeper on bookkeeping
            meta["episode_stats_error"] = f"{type(e).__name__}: {e}"
    out.update(status="ok", n_frames=int(n), clip_count=int(clip_count), meta=meta)
    out["trace"] = trace
    return out


# ── Trace files ──────────────────────────────────────────────────────────────
_HEADER_KEYS = ("k", "seed", "seed_string", "task", "task_index", "scene_hash",
                "layout", "settled", "n_frames", "clip_count", "meta", "status")


def save_trace(path, out: dict) -> None:
    """npz: qpos f64, action/state/state_raw/grip f32, phase u8, extra__<name>
    arrays, flexvert_last (flex tasks), plus `header` / `layout` JSON strings."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tr = out["trace"]
    header = {k: out[k] for k in _HEADER_KEYS if k in out}
    arrays = {k: v for k, v in tr.items() if k != "extras"}
    for name, arr in tr.get("extras", {}).items():
        arrays[f"extra__{name}"] = arr
    np.savez_compressed(path, header=np.array(json.dumps(header)),
                        layout=np.array(json.dumps(out["layout"])), **arrays)


def load_trace(path) -> dict:
    """Inverse of save_trace: arrays + 'extras' dict + parsed header fields
    ('layout' and 'settled' are dicts, 'header' the full header dict)."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    header = json.loads(d.pop("header").item()) if "header" in d else {}
    d["layout"] = json.loads(d["layout"].item()) if "layout" in d else header.get("layout")
    extras = {k[len("extra__"):]: d.pop(k) for k in list(d) if k.startswith("extra__")}
    d["extras"] = extras
    for k, v in header.items():
        d.setdefault(k, v)
    d["header"] = header
    return d
