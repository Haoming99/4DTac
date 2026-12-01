"""Generic expert building blocks.

* `_minjerk`, `_seg_duration`, `segments_to_stream`: the stackgen min-jerk
  segment -> 20 Hz stream machinery (float-for-float identical to stackgen's
  build_stream loop, so the blocks regression stays bit-exact).
* `StreamExpert`: adapts a precomputed open-loop stream to the
  tasks.base.Expert protocol.  It also exposes `open_loop_delta(t)` which the
  simulate loop uses in `stackgen_exact` mode (delta taken from the stream in
  float64 instead of from the controller's float32-integrated target).
* `ClosedLoopServo`: per-step rate-limited approach of a target (helper for
  task experts that mix open-loop segments with closed-loop phases).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

from . import constants as C
from .tasks.base import Command


def _minjerk(s):
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def _seg_duration(nominal_s, dist_m, jitter, speed_cap=C.EE_SPEED_CAP):
    t_speed = C.MINJERK_PEAK * dist_m / speed_cap
    return max(nominal_s, t_speed) * jitter


def segments_to_stream(segs, start_pos, start_R, start_grip, start_phase):
    """segs: list of (duration_s, end_pos(3,), end_R(3,3), grip, phase).

    Returns dict pos[N,3], quat[N,4] (xyzw), grip[N] (object array of whatever
    the caller passed: bool closed for blocks, float open fraction otherwise),
    phase[N] uint8.  Sample 0 is the start pose.  Identical arithmetic to
    stackgen.expert.build_stream."""
    p0 = np.asarray(start_pos, float)
    pos_list = [p0]
    quat_list = [R.from_matrix(start_R).as_quat()]
    grip_list = [start_grip]
    phase_list = [start_phase]
    cur_p, cur_R = p0, R.from_matrix(start_R)
    for dur, p_to, R_to, grip, phase in segs:
        n = max(1, int(round(dur * C.FPS)))
        R_to = R.from_matrix(R_to)
        slerp = Slerp([0, 1], R.concatenate([cur_R, R_to]))
        for k in range(1, n + 1):
            s = _minjerk(k / n)
            pos_list.append(cur_p + s * (p_to - cur_p))
            quat_list.append(slerp([s])[0].as_quat())
            grip_list.append(grip)
            phase_list.append(phase)
        cur_p, cur_R = np.asarray(p_to, float), R_to
    return dict(
        pos=np.asarray(pos_list),
        quat=np.asarray(quat_list),
        grip=np.asarray(grip_list),
        phase=np.asarray(phase_list, dtype=np.uint8),
    )


class StreamExpert:
    """Open-loop expert over a precomputed stream (pos, quat xyzw, grip, phase).

    `grip` entries are open fractions in [0, 1] unless `grip_is_closed_bool`
    (stackgen convention: True = closed -> 0.0, False = open -> 1.0)."""

    def __init__(self, stream: dict, grip_is_closed_bool: bool = False):
        self.pos = np.asarray(stream["pos"], dtype=np.float64)
        self.quat = np.asarray(stream["quat"], dtype=np.float64)
        self.phase = np.asarray(stream["phase"])
        g = np.asarray(stream["grip"])
        if grip_is_closed_bool:
            self.grip = np.where(g.astype(bool), C.GRIP_CLOSE, C.GRIP_OPEN).astype(np.float64)
        else:
            self.grip = g.astype(np.float64)
        self.n = len(self.pos)

    def __len__(self):
        return self.n

    def step(self, t: int, model, data, info, cmd_p, cmd_R) -> Command:
        t = min(int(t), self.n - 1)
        return Command(target_p=self.pos[t].copy(),
                       target_R=R.from_quat(self.quat[t]).as_matrix(),
                       grip=float(self.grip[t]),
                       phase=int(self.phase[t]),
                       done=(t >= self.n - 1))

    def open_loop_delta(self, t: int):
        """(dpos, drot) from stream sample t-1 to t, float64, exactly as
        stackgen/simulate.py computed them."""
        t = min(int(t), self.n - 1)
        dpos = self.pos[t] - self.pos[t - 1]
        drot = (R.from_quat(self.quat[t]) * R.from_quat(self.quat[t - 1]).inv()).as_rotvec()
        return dpos, drot


class ClosedLoopServo:
    """Rate-limited servo toward a goal: next = cur + clip(gain*(goal-cur), +-vmax/FPS)."""

    def __init__(self, gain: float, vmax_m_s: float, wmax_rad_s: float):
        self.gain = gain
        self.dp_max = vmax_m_s / C.FPS
        self.dr_max = wmax_rad_s / C.FPS

    def next_pose(self, cmd_p, cmd_R, goal_p, goal_R):
        dp = self.gain * (np.asarray(goal_p) - np.asarray(cmd_p))
        n = np.linalg.norm(dp)
        if n > self.dp_max:
            dp *= self.dp_max / n
        rv = self.gain * R.from_matrix(np.asarray(goal_R) @ np.asarray(cmd_R).T).as_rotvec()
        m = np.linalg.norm(rv)
        if m > self.dr_max:
            rv *= self.dr_max / m
        return np.asarray(cmd_p) + dp, R.from_rotvec(rv).as_matrix() @ np.asarray(cmd_R)
