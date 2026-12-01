"""Socket Plugging task plugin: pick up the charger, flip it, plug it into the top_0 outlet.

Every number below is the verified value (angular-rate cap 0.7 rad/s on APPROACH/TRANSPORT, slow-down-only jitter U(1.0, 1.15),
MAX_FRAMES 650, charger yaw +-90 deg, gripper command a6 = 0 for the charger, 60 deg tool
pitch, closed-loop ALIGN/INSERT with lead clamp / stall / retry).

Frames: charger body frame = +Y plug axis, +X blade pair, +Z up when lying.  rq_pinch frame
= local +Y closing axis, local +X 22 mm pad width (wrist-camera side), local +Z tool axis.
"""
from __future__ import annotations

from typing import Callable, Optional

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from .. import constants as C
from .base import Command, ContactVerdict, SegTarget, TaskSpec, register

# ── phases (recorded per frame as uint8) ─────────────────────────────────────
(PH_SETTLE, PH_APPROACH, PH_DESCEND, PH_CLOSE, PH_LIFT, PH_TRANSPORT, PH_TO_HOVER,
 PH_ALIGN, PH_INSERT, PH_RETRY, PH_SEATHOLD, PH_OPEN, PH_RETREAT_UP, PH_RETREAT_BACK,
 PH_HOLD) = range(15)
PHASE_NAMES = ["settle", "approach", "descend", "close", "lift", "transport", "to_hover",
               "align", "insert", "retry", "seathold", "open", "retreat_up", "retreat_back",
               "hold"]
CARRY_PHASES = frozenset({PH_LIFT, PH_TRANSPORT, PH_TO_HOVER, PH_ALIGN, PH_INSERT, PH_RETRY,
                          PH_SEATHOLD})
# contact-rule phase sets
CW_ALLOWED = frozenset({PH_SETTLE, PH_APPROACH, PH_DESCEND, PH_CLOSE, PH_LIFT})
CS_ALLOWED = frozenset({PH_INSERT, PH_RETRY, PH_SEATHOLD, PH_OPEN, PH_RETREAT_UP,
                        PH_RETREAT_BACK, PH_HOLD})
UPRIGHT_PHASES = frozenset({PH_TO_HOVER, PH_ALIGN, PH_INSERT, PH_RETRY, PH_SEATHOLD, PH_OPEN})
PITCH_PHASES = frozenset({PH_ALIGN, PH_INSERT, PH_RETRY, PH_SEATHOLD, PH_OPEN})

# ── fixed task constants ─────────────────────────────────────────────────────
TASK_STRING = "pick up the charger and plug it into the power strip"
TARGET_OUTLET = "top_0"
ENTRY_SITE = "socket_top_0_entry"
MAX_FRAMES = 650
TABLE_Z = C.TABLETOP_Z
CHARGER_HALF_H = 0.013
CHARGER_REST_Z = TABLE_Z + CHARGER_HALF_H + 0.0004
CHARGER_Q = slice(14, 21)          # free joint: 3 pos + 4 quat (nq = 21)

# hand-in-charger transform (measured; design section 2)
ALPHA_DEG_DEFAULT = 60.0           # tool pitch from vertical at the grasp (= pitch below horizontal at insertion)
ALPHA = np.deg2rad(ALPHA_DEG_DEFAULT)
GY = 0.018                         # pad-plane centre behind the charger centre
ZC = 0.0155                        # pinch height in the charger frame (closed pads 4 mm above table)
PAD_C = 0.01435                    # pad centre behind the pinch along the tool axis


def hand_in_charger(alpha_deg: float, zc: float = ZC, gy: float = GY):
    """(R_HC, P_HC) for a grasp tilt of alpha_deg from vertical: pinch +Y = charger -X (closing axis on the
    +-X faces), tool axis tilted alpha from vertical toward +Y_charger, pad centre fixed at (0, -gy, zc)."""
    a = np.deg2rad(float(alpha_deg))
    c, s = np.cos(a), np.sin(a)
    R_hc = np.array([[0.0, -1.0, 0.0], [-c, 0.0, s], [-s, 0.0, -c]])
    p_hc = np.array([0.0, -gy + PAD_C * s, zc - PAD_C * c])
    return R_hc, p_hc


_c, _s = np.cos(ALPHA), np.sin(ALPHA)
R_HC, P_HC = hand_in_charger(ALPHA_DEG_DEFAULT)   # socket (V4) values
SEAT_STANDOFF = 0.021              # charger centre above the entry when seated (face on the strip top)
HOVER_STANDOFF = 0.036             # + this: blade tips 20 mm above the entry

# motion parameters (verified)
APPROACH_MIN_S = 3.2
ROT_RATE_CAP = 0.7                 # rad/s peak (APPROACH, TRANSPORT)
POS_RATE_CAP = 0.25                # m/s peak
MINJERK_PEAK = 1.875
APPROACH_HEIGHT = 0.05
LIFT_HEIGHT = 0.12
ABOVE_HOVER = 0.10
JITTER_RANGE = (1.0, 1.15)         # slow-down only
N_SETTLE, N_DESCEND, N_CLOSE_RAMP, N_CLOSE_HOLD, N_LIFT = 10, 20, 14, 6, 26
N_TO_HOVER, N_ALIGN_MAX, N_INSERT_MAX = 24, 40, 160
N_SEATHOLD, N_OPEN, N_RETREAT_UP, N_RETREAT_BACK, N_HOLD = 6, 12, 20, 30, 60
GRIP_CHARGER = 0.0                 # commanded open fraction while holding the charger

# closed-loop gains / limits
ALIGN_GAIN, ALIGN_POS_CLIP, ALIGN_ROT_CLIP = 0.7, 0.003, 0.02
ALIGN_LAT_TOL, ALIGN_ROT_TOL_DEG, ALIGN_GOOD_FRAMES = 0.00015, 0.3, 3
INSERT_V_FAST, INSERT_V_SLOW, INSERT_SLOW_BELOW = 0.020, 0.008, 0.003
INSERT_GAIN, INSERT_POS_CLIP, INSERT_ROT_CLIP = 0.5, 0.0003, 0.01
LEAD_CLAMP = 0.002
STALL_WINDOW, STALL_DZ, STALL_TIP_Z, STALL_COUNT = 8, 0.0002, 0.002, 4
RETRY_BACK_FRAMES, RETRY_BACK_STEP, RETRY_ALIGN_FRAMES, MAX_RETRIES = 6, 0.0008, 8, 2
SEAT_FACE_TOL, SEAT_DZ_TOL = 0.0008, 0.00005

# contact / frame rules
PAD_FORCE_MAX = 80.0               # N per pad-charger contact normal
STRIP_FORCE_MAX = 25.0             # N per charger-strip contact normal
CHARGER_NET_FORCE_MAX = 40.0       # N, vector sum of all contact forces on the charger
UPRIGHT_TOL_DEG = 3.0
HAND_PITCH_DEG, HAND_PITCH_TOL_DEG = 60.0, 8.0   # tool axis below the horizontal plane (design 'pitch')

# success (final 60 frames)
SUCC_TIPS_BELOW = 0.010
SUCC_LAT_TOL = 0.001
SUCC_SPEED_TOL = 0.005
SUCC_DRIFT_TOL = 0.001
SUCC_DRIVER_Q = 0.05
SUCC_PINCH_DIST = 0.04

# layout sampler
LAYOUT_X_RANGE = (-0.32, 0.13)
LAYOUT_Y_RANGE = (-0.62, -0.19)
YAW_RANGE_DEG = (-90.0, 90.0)
STRIP_DXY = 0.005
STRIP_DYAW_DEG = 2.0
REACH_R_RANGE = (0.28, 0.62)
VIS_MARGIN_PX = 12.0
MAX_SAMPLE_TRIES = 20000
# extended IK windows (plan: ik.py gets these; checked locally too so the sampler is robust)
LIFT_WINDOW, WRIST1_WINDOW = 1.6, 2.4
# fallback wrist-camera finger shadow on the table plane (verifier measurement) used only when
# the core provides no rendered hand mask: x-intervals x y-interval
HAND_SHADOW_BOXES = (((-0.339, -0.283), (-0.302, -0.158)), ((0.056, 0.152), (-0.302, -0.158)))

# contact classes
CLS_A, CLS_H, CLS_P, CLS_C, CLS_S, CLS_W = 0, 1, 2, 3, 4, 5
CLS_NAME = "AHPCSW"


def _minjerk(s):
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def _rotvec(Rm):
    return R.from_matrix(Rm).as_rotvec()


def _exp(rv):
    return R.from_rotvec(rv).as_matrix()


def _quat_wxyz(Rm):
    return R.from_matrix(Rm).as_quat(scalar_first=True)


def _R_from_quat_wxyz(q):
    return R.from_quat(q, scalar_first=True).as_matrix()


def r_des_from_entry(Re):
    """Seated charger orientation for a top outlet (validate_socket: R_entry @ Rx(-90 deg)),
    with the tool pointing away from the robot (charger +Z -> world +Y)."""
    Rd = Re @ R.from_euler("x", -np.pi / 2).as_matrix()
    if Rd[:, 2] @ np.array([0.0, 1.0, 0.0]) < 0:
        Rd = Rd @ R.from_euler("y", np.pi).as_matrix()
    return Rd


def pinch_for(c_des, Rd, T_pc):
    """Pinch pose that puts the charger at (c_des, Rd) given the in-hand transform
    T_pc = (p_c_in_pinch, R_c_in_pinch)."""
    pR = Rd @ T_pc[1].T
    return c_des - pR @ T_pc[0], pR


def nominal_T_pc(R_hc=None, p_hc=None):
    R_hc = R_HC if R_hc is None else R_hc
    p_hc = P_HC if p_hc is None else p_hc
    return (R_hc.T @ (-p_hc), R_hc.T.copy())


class _Seg:
    """Open-loop min-jerk segment from the controller's integrated target at segment start."""

    def __init__(self, p0, R0, p1, R1, n, grip0, grip1, grip_ramp_frames=None):
        self.p0, self.p1 = np.asarray(p0, float).copy(), np.asarray(p1, float).copy()
        self.R0 = np.asarray(R0, float).copy()
        self.rel = _rotvec(np.asarray(R1, float) @ self.R0.T)
        self.n = max(1, int(n))
        self.g0, self.g1 = float(grip0), float(grip1)
        self.ramp = self.n if grip_ramp_frames is None else int(grip_ramp_frames)
        self.k = 0

    def sample(self):
        self.k += 1
        s = _minjerk(min(self.k, self.n) / self.n)
        p = self.p0 + s * (self.p1 - self.p0)
        Rm = _exp(s * self.rel) @ self.R0
        u = min(self.k, self.ramp) / self.ramp
        g = self.g0 + (self.g1 - self.g0) * u
        return p, Rm, g

    @property
    def finished(self):
        return self.k >= self.n


class SocketExpert:
    """Phase machine; open-loop segments are planned from cmd_p/cmd_R at segment start,
    closed-loop phases (ALIGN/INSERT/RETRY) servo on ground truth relative to cmd_p/cmd_R."""

    def __init__(self, task, rng, model, data, info, settled):
        self.task, self.info = task, info
        self.o = info.objects
        self.phase = PH_SETTLE
        self.seg: Optional[_Seg] = None
        self.k = 0                     # frames spent in the current phase
        self.fail: Optional[str] = None
        self.retries = 0
        self.grip = 1.0
        self.done_flag = False
        self.jit_app = float(rng.uniform(*JITTER_RANGE))
        self.jit_tr = float(rng.uniform(*JITTER_RANGE))
        c = np.asarray(settled["charger_pos"], float)
        Rc = _R_from_quat_wxyz(np.asarray(settled["charger_quat"], float))
        self.R_grasp = Rc @ task.R_HC
        self.p_grasp = c + Rc @ task.P_HC
        self.R0 = np.asarray(info.pinch_R0, float).copy()
        self.T_pc = None
        self.T_pc2 = None
        self.slip_mm = 0.0
        self.slip_deg = 0.0
        self.approach_rot_deg = 0.0
        self.transport_rot_deg = 0.0
        self.align_frames = 0
        self.insert_frames = 0
        self.pre_align = (0.0, 0.0)
        self.align_good = 0
        self.fz_hist = []
        self.stall = 0
        self.retry_k = 0
        self.seated = False
        self.hover_p = None
        self.hover_R = None
        self.phase_frames = {}
        self.max_qvel = 0.0

    # ── ground truth helpers ─────────────────────────────────────────────────
    def _charger(self, data):
        return data.xpos[self.o["charger_body"]].copy(), data.xmat[self.o["charger_body"]].reshape(3, 3).copy()

    def _pinch(self, data):
        return (data.site_xpos[self.info.pinch_site].copy(),
                data.site_xmat[self.info.pinch_site].reshape(3, 3).copy())

    def _entry(self, data):
        e = data.site_xpos[self.o["entry_site"]].copy()
        Re = data.site_xmat[self.o["entry_site"]].reshape(3, 3).copy()
        return e, Re

    def _measure_T_pc(self, data):
        pp, pR = self._pinch(data)
        c, Rc = self._charger(data)
        return (pR.T @ (c - pp), pR.T @ Rc)

    def _err(self, data):
        e, Re = self._entry(data)
        tips = 0.5 * (data.site_xpos[self.o["tip_sites"][0]] + data.site_xpos[self.o["tip_sites"][1]])
        le = Re.T @ (tips - e)
        c, Rc = self._charger(data)
        rv = _rotvec(r_des_from_entry(Re) @ Rc.T)
        fz = float((Re.T @ (data.site_xpos[self.o["face_site"]] - e))[2])
        return le, rv, fz, e, Re

    # ── phase transitions ────────────────────────────────────────────────────
    def _enter(self, phase, data, cmd_p, cmd_R):
        self.phase, self.k, self.seg = phase, 0, None
        n = self.info
        if phase == PH_SETTLE:
            self.seg = _Seg(cmd_p, cmd_R, cmd_p, cmd_R, N_SETTLE, 1.0, 1.0)
        elif phase == PH_APPROACH:
            p1 = self.p_grasp + np.array([0, 0, APPROACH_HEIGHT])
            rot = np.linalg.norm(_rotvec(self.R_grasp @ cmd_R.T))
            self.approach_rot_deg = float(np.degrees(rot))
            dist = np.linalg.norm(p1 - cmd_p)
            dur = max(APPROACH_MIN_S, MINJERK_PEAK * rot / ROT_RATE_CAP,
                      MINJERK_PEAK * dist / POS_RATE_CAP) * self.jit_app
            self.seg = _Seg(cmd_p, cmd_R, p1, self.R_grasp, round(dur * C.FPS), 1.0, 1.0)
        elif phase == PH_DESCEND:
            self.seg = _Seg(cmd_p, cmd_R, self.p_grasp, self.R_grasp, N_DESCEND, 1.0, 1.0)
        elif phase == PH_CLOSE:
            self.seg = _Seg(cmd_p, cmd_R, cmd_p, cmd_R, N_CLOSE_RAMP + N_CLOSE_HOLD, 1.0,
                            GRIP_CHARGER, grip_ramp_frames=N_CLOSE_RAMP)
        elif phase == PH_LIFT:
            self.seg = _Seg(cmd_p, cmd_R, cmd_p + np.array([0, 0, LIFT_HEIGHT]), cmd_R, N_LIFT,
                            GRIP_CHARGER, GRIP_CHARGER)
        elif phase == PH_TRANSPORT:
            self.T_pc = self._measure_T_pc(data)
            e, Re = self._entry(data)
            Rd = r_des_from_entry(Re)
            nrm = Re[:, 2]
            hover_c = e + (SEAT_STANDOFF + HOVER_STANDOFF) * nrm
            pp_h, pR_h = pinch_for(hover_c, Rd, self.T_pc)
            above = pp_h + np.array([0, 0, ABOVE_HOVER])
            ang = np.linalg.norm(_rotvec(pR_h @ cmd_R.T))
            self.transport_rot_deg = float(np.degrees(ang))
            dist = np.linalg.norm(above - cmd_p)
            dur = max(2.5, MINJERK_PEAK * dist / POS_RATE_CAP, MINJERK_PEAK * ang / ROT_RATE_CAP) * self.jit_tr
            self.seg = _Seg(cmd_p, cmd_R, above, pR_h, round(dur * C.FPS), GRIP_CHARGER, GRIP_CHARGER)
        elif phase == PH_TO_HOVER:
            self.T_pc2 = self._measure_T_pc(data)
            self.slip_mm = float(np.linalg.norm(self.T_pc2[0] - self.T_pc[0]) * 1e3)
            self.slip_deg = float(np.degrees(np.linalg.norm(_rotvec(self.T_pc2[1] @ self.T_pc[1].T))))
            e, Re = self._entry(data)
            Rd = r_des_from_entry(Re)
            hover_c = e + (SEAT_STANDOFF + HOVER_STANDOFF) * Re[:, 2]
            self.hover_p, self.hover_R = pinch_for(hover_c, Rd, self.T_pc2)
            self.seg = _Seg(cmd_p, cmd_R, self.hover_p, self.hover_R, N_TO_HOVER, GRIP_CHARGER, GRIP_CHARGER)
        elif phase == PH_ALIGN:
            le, rv, fz, _, _ = self._err(data)
            self.pre_align = (float(np.linalg.norm(le[:2]) * 1e3), float(np.degrees(np.linalg.norm(rv))))
            self.align_good = 0
        elif phase == PH_INSERT:
            self.fz_hist = []
            self.stall = 0
        elif phase == PH_RETRY:
            self.retry_k = 0
        elif phase == PH_SEATHOLD:
            self.seg = _Seg(cmd_p, cmd_R, cmd_p, cmd_R, N_SEATHOLD, GRIP_CHARGER, GRIP_CHARGER)
        elif phase == PH_OPEN:
            self.seg = _Seg(cmd_p, cmd_R, cmd_p, cmd_R, N_OPEN, GRIP_CHARGER, 1.0)
        elif phase == PH_RETREAT_UP:
            self.seg = _Seg(cmd_p, cmd_R, cmd_p + np.array([0, 0, 0.06]), cmd_R, N_RETREAT_UP, 1.0, 1.0)
        elif phase == PH_RETREAT_BACK:
            R_back = _exp(0.5 * _rotvec(self.R0 @ cmd_R.T)) @ cmd_R
            self.seg = _Seg(cmd_p, cmd_R, cmd_p + np.array([0, 0.05, 0.06]), R_back, N_RETREAT_BACK, 1.0, 1.0)
        elif phase == PH_HOLD:
            self.seg = _Seg(cmd_p, cmd_R, cmd_p, cmd_R, N_HOLD, 1.0, 1.0)

    def _grasp_confirmed(self, data):
        """>= 1 pad-charger contact on each pad side, driver q stopped by the body."""
        o = self.o
        ncon = data.ncon
        if ncon == 0:
            return False
        g = data.contact.geom[:ncon]
        cls = o["geom_cls"]
        c1, c2 = cls[g[:, 0]], cls[g[:, 1]]
        pc = ((c1 == CLS_P) & (c2 == CLS_C)) | ((c1 == CLS_C) & (c2 == CLS_P))
        if not np.any(pc):
            return False
        pads = np.where(c1[pc] == CLS_P, g[pc, 0], g[pc, 1])
        left = np.isin(pads, o["left_pad_geoms"]).sum()
        right = np.isin(pads, o["right_pad_geoms"]).sum()
        q = float(data.qpos[self.info.left_driver_qadr])
        return left >= 1 and right >= 1 and 0.30 <= q <= 0.60

    # ── main step ────────────────────────────────────────────────────────────
    def step(self, t, model, data, info, cmd_p, cmd_R) -> Command:
        cmd_p = np.asarray(cmd_p, float)
        cmd_R = np.asarray(cmd_R, float)
        if self.seg is None and self.phase == PH_SETTLE and self.k == 0:
            self._enter(PH_SETTLE, data, cmd_p, cmd_R)

        # advance finished open-loop phases
        if self.seg is not None and self.seg.finished:
            ph = self.phase
            if ph == PH_CLOSE and not self._grasp_confirmed(data):
                self.fail = "grasp_failed"
            nxt = {PH_SETTLE: PH_APPROACH, PH_APPROACH: PH_DESCEND, PH_DESCEND: PH_CLOSE,
                   PH_CLOSE: PH_LIFT, PH_LIFT: PH_TRANSPORT, PH_TRANSPORT: PH_TO_HOVER,
                   PH_TO_HOVER: PH_ALIGN, PH_SEATHOLD: PH_OPEN, PH_OPEN: PH_RETREAT_UP,
                   PH_RETREAT_UP: PH_RETREAT_BACK, PH_RETREAT_BACK: PH_HOLD}[ph]
            self._enter(nxt, data, cmd_p, cmd_R)

        self.k += 1
        self.phase_frames[self.phase] = self.phase_frames.get(self.phase, 0) + 1
        ph = self.phase

        if ph == PH_ALIGN:
            le, rv, fz, e, Re = self._err(data)
            lat = np.linalg.norm(le[:2])
            if lat < ALIGN_LAT_TOL and np.linalg.norm(rv) < np.deg2rad(ALIGN_ROT_TOL_DEG):
                self.align_good += 1
            else:
                self.align_good = 0
            if self.align_good >= ALIGN_GOOD_FRAMES or self.k > N_ALIGN_MAX:
                self.align_frames = self.k - 1
                self._enter(PH_INSERT, data, cmd_p, cmd_R)
                self.k = 1
                ph = PH_INSERT
            else:
                pos_err = -(Re[:, :2] @ le[:2])
                p = cmd_p + np.clip(ALIGN_GAIN * pos_err, -ALIGN_POS_CLIP, ALIGN_POS_CLIP)
                Rm = _exp(np.clip(ALIGN_GAIN * rv, -ALIGN_ROT_CLIP, ALIGN_ROT_CLIP)) @ cmd_R
                self.grip = GRIP_CHARGER
                return Command(p, Rm, self.grip, PH_ALIGN)

        if ph == PH_RETRY:
            le, rv, fz, e, Re = self._err(data)
            nrm = Re[:, 2]
            self.retry_k += 1
            self.grip = GRIP_CHARGER
            if self.retry_k <= RETRY_BACK_FRAMES:
                return Command(cmd_p + nrm * RETRY_BACK_STEP, cmd_R, self.grip, PH_RETRY)
            if self.retry_k <= RETRY_BACK_FRAMES + RETRY_ALIGN_FRAMES:
                pos_err = -(Re[:, :2] @ le[:2])
                p = cmd_p + np.clip(ALIGN_GAIN * pos_err, -0.002, 0.002)
                Rm = _exp(np.clip(ALIGN_GAIN * rv, -ALIGN_ROT_CLIP, ALIGN_ROT_CLIP)) @ cmd_R
                return Command(p, Rm, self.grip, PH_RETRY)
            self._enter(PH_INSERT, data, cmd_p, cmd_R)
            self.k = 1
            ph = PH_INSERT

        if ph == PH_INSERT:
            le, rv, fz, e, Re = self._err(data)
            nrm = Re[:, 2]
            self.fz_hist.append(fz)
            self.insert_frames += 1
            h = self.fz_hist
            if fz < SEAT_FACE_TOL and len(h) > 3 and abs(h[-1] - h[-4]) < SEAT_DZ_TOL:
                self.seated = True
                self._enter(PH_SEATHOLD, data, cmd_p, cmd_R)
                p, Rm, g = self.seg.sample()
                self.grip = g
                return Command(p, Rm, g, PH_SEATHOLD)
            if self.insert_frames > N_INSERT_MAX:
                self.fail = "insert_timeout"
            tipz = le[2]
            if len(h) > STALL_WINDOW and (h[-1 - STALL_WINDOW] - h[-1]) < STALL_DZ and tipz < STALL_TIP_Z:
                self.stall += 1
            else:
                self.stall = 0
            if self.stall >= STALL_COUNT:
                self.retries += 1
                self.stall = 0
                if self.retries > MAX_RETRIES:
                    self.fail = "insert_jam"
                else:
                    self._enter(PH_RETRY, data, cmd_p, cmd_R)
                    self.retry_k = 1
                    self.grip = GRIP_CHARGER
                    return Command(cmd_p + nrm * RETRY_BACK_STEP, cmd_R, self.grip, PH_RETRY)
            v = INSERT_V_FAST if tipz > INSERT_SLOW_BELOW else INSERT_V_SLOW
            pp, _ = self._pinch(data)
            lead = float(np.dot(cmd_p - pp, -nrm))
            adv = (v / C.FPS) if lead < LEAD_CLAMP else 0.0
            pos_err = -(Re[:, :2] @ le[:2])
            p = cmd_p + (-nrm) * adv + np.clip(INSERT_GAIN * pos_err, -INSERT_POS_CLIP, INSERT_POS_CLIP)
            Rm = _exp(np.clip(INSERT_GAIN * rv, -INSERT_ROT_CLIP, INSERT_ROT_CLIP)) @ cmd_R
            self.grip = GRIP_CHARGER
            return Command(p, Rm, self.grip, PH_INSERT)

        # open-loop phases
        p, Rm, g = self.seg.sample()
        self.grip = g
        done = (ph == PH_HOLD and self.seg.finished)
        self.done_flag = done
        return Command(p, Rm, g, ph, done=done)


@register("socket")
class SocketTask(TaskSpec):
    name = "socket"
    task_index = 0
    task_string = TASK_STRING
    seed_salt = "socket1000v4"
    max_frames = MAX_FRAMES
    includes = ("tasks/socket/object_assets.xml", "tasks/socket/objects.xml")
    option_overrides: dict = {}
    settle_steps = 150
    carry_phases = CARRY_PHASES

    ALPHA_DEG = ALPHA_DEG_DEFAULT      # grasp tilt from vertical; variants (socket_a) override
    ZC_M = ZC                          # pinch height in the charger frame; variants may raise it
    STRIP_DXY = STRIP_DXY              # strip pose perturbation about its stored pose: x, y ~ U(-dxy, dxy) and
    STRIP_DYAW_DEG = STRIP_DYAW_DEG    # yaw ~ U(-dyaw, dyaw) about world z; variants (socket_c) widen it
    STRIP_HOLD_TRIES = 1               # charger tries per strip draw (1 = joint redraw every try, V4); > 1 keeps the
                                       # strip pose for that many charger tries, so the strip pose stays ~uniform

    def __init__(self):
        self._expert: Optional[SocketExpert] = None
        self._scratch = None
        self._mask_cache = None
        self._stats = {}
        self._f6 = np.zeros(6)
        self.R_HC, self.P_HC = hand_in_charger(self.ALPHA_DEG, self.ZC_M)
        self.HAND_PITCH_DEG = float(self.ALPHA_DEG)   # tool axis below the horizontal at hover/insert

    # ── meta ────────────────────────────────────────────────────────────────
    def meta(self) -> dict:
        return {
            "target_outlet": TARGET_OUTLET,
            "alias": "top-front-left (front row = nearer the fixed camera, left = image-left = world -X)",
            "entry_site": ENTRY_SITE,
            "nominal_entry_world": [-0.028, -0.47308, -0.14744],
            "charger_yaw_range_deg": list(YAW_RANGE_DEG),
            "charger_xy_box_m": {"x": list(LAYOUT_X_RANGE), "y": list(LAYOUT_Y_RANGE)},
            "strip_jitter": {"dxy_m": self.STRIP_DXY, "dyaw_deg": self.STRIP_DYAW_DEG},
            "hand_pitch_deg": float(self.ALPHA_DEG),
            "hand_pitch_note": f"tool axis {self.ALPHA_DEG:g} deg below the horizontal at hover/insert ({90 - self.ALPHA_DEG:g} deg from -Z); "
                               f"grasp tilt {self.ALPHA_DEG:g} deg from vertical",
            "gripper": "continuous commanded open fraction in [0,1], 1 = open; the charger is grasped with "
                       "a6 = 0.0 (ramped 1 -> 0 over CLOSE, 0 -> 1 over OPEN); any a6 <= 0.40 is a physical full close",
            "state_note": "the 60 deg tilted phases push the LIBERO-mapped state rotvec beyond LIBERO's support "
                          "(clamped at +-5 sigma); documented deviation, see PLAN.md",
            "phases": PHASE_NAMES,
        }

    # ── analyze ─────────────────────────────────────────────────────────────
    def analyze(self, model, info) -> None:
        B, G, S, J = (mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM,
                      mujoco.mjtObj.mjOBJ_SITE, mujoco.mjtObj.mjOBJ_JOINT)
        o = info.objects
        o["strip_body"] = mujoco.mj_name2id(model, B, "socket_strip")
        o["charger_body"] = mujoco.mj_name2id(model, B, "socket_charger")
        assert o["strip_body"] >= 0 and o["charger_body"] >= 0
        jid = mujoco.mj_name2id(model, J, "socket_charger_free")
        adr = int(model.jnt_qposadr[jid])
        assert adr == CHARGER_Q.start and model.nq == 21, (adr, model.nq)
        o["charger_qpos"] = (adr, adr + 7)
        o["charger_dofadr"] = int(model.jnt_dofadr[jid])
        o["entry_site"] = mujoco.mj_name2id(model, S, ENTRY_SITE)
        o["face_site"] = mujoco.mj_name2id(model, S, "socket_charger_prong_face")
        o["tip_sites"] = (mujoco.mj_name2id(model, S, "socket_blade_0_tip"),
                          mujoco.mj_name2id(model, S, "socket_blade_1_tip"))
        assert min(o["entry_site"], o["face_site"], *o["tip_sites"]) >= 0
        # strip subtree
        sub = {o["strip_body"]}
        for b in range(model.nbody):
            p = b
            while p > 0 and p not in sub:
                p = model.body_parentid[p]
            if p in sub:
                sub.add(b)
        o["strip_bodies"] = sorted(sub)
        strip_coll = [g for g in range(model.ngeom)
                      if model.geom_bodyid[g] in sub and (model.geom_contype[g] or model.geom_conaffinity[g])]
        o["strip_geoms"] = frozenset(strip_coll)
        charger_coll = [g for g in range(model.ngeom)
                        if model.geom_bodyid[g] == o["charger_body"] and (model.geom_contype[g] or model.geom_conaffinity[g])]
        o["charger_geoms"] = frozenset(charger_coll)
        # geom class table (vectorised contact checks)
        cls = np.full(model.ngeom, CLS_W, dtype=np.int8)
        for g in info.arm_geoms:
            cls[g] = CLS_A
        for g in info.hand_geoms:
            cls[g] = CLS_H
        for g in info.pad_geoms:
            cls[g] = CLS_P
        for g in charger_coll:
            cls[g] = CLS_C
        for g in strip_coll:
            cls[g] = CLS_S
        o["geom_cls"] = cls
        lp = mujoco.mj_name2id(model, B, "rq_left_pad")
        rp = mujoco.mj_name2id(model, B, "rq_right_pad")
        o["left_pad_geoms"] = np.array([g for g in info.pad_geoms if model.geom_bodyid[g] == lp])
        o["right_pad_geoms"] = np.array([g for g in info.pad_geoms if model.geom_bodyid[g] == rp])
        assert len(o["left_pad_geoms"]) and len(o["right_pad_geoms"])
        o["table_geom"] = info.table_geom
        o["pillar_geom"] = mujoco.mj_name2id(model, G, "robot_pillar_collision")
        # charger hull vertices + blade box corners in the charger BODY frame
        hull = [g for g in charger_coll if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH][0]
        mid = model.geom_dataid[hull]
        v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        Rg = _R_from_quat_wxyz(model.geom_quat[hull])
        hull_body = v @ Rg.T + model.geom_pos[hull]
        blades = []
        for g in charger_coll:
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                s = model.geom_size[g]
                corners = np.array([[sx, sy, sz] for sx in (-s[0], s[0]) for sy in (-s[1], s[1]) for sz in (-s[2], s[2])])
                blades.append(corners @ _R_from_quat_wxyz(model.geom_quat[g]).T + model.geom_pos[g])
        o["charger_hull_body"] = hull_body
        o["charger_pts_body"] = np.vstack([hull_body] + blades)
        o["charger_radius"] = float(np.max(np.linalg.norm(o["charger_pts_body"], axis=1)))
        # strip shell (visual mesh) vertices in the strip body frame, for the seg hull
        shell = mujoco.mj_name2id(model, G, "socket_strip_visual")
        if shell >= 0 and model.geom_type[shell] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[shell]
            v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
            Rg = _R_from_quat_wxyz(model.geom_quat[shell])
            o["strip_shell_body"] = v @ Rg.T + model.geom_pos[shell]
        else:
            o["strip_shell_body"] = None
        # stored strip pose (unperturbed) + rbound-inflated AABB of the strip collision subtree
        # and the cord (visual capsules) extents, computed from the model at the stored pose
        o["strip_pos0"] = model.body_pos[o["strip_body"]].copy()
        o["strip_quat0"] = model.body_quat[o["strip_body"]].copy()
        d = mujoco.MjData(model)
        d.qpos[:6] = C.CAPTURE_QPOS_ARM
        d.qpos[6:14] = 0.0
        d.ctrl[:6] = C.CAPTURE_QPOS_ARM
        d.ctrl[6] = 0.0
        mujoco.mj_forward(model, d)
        lo = np.full(3, np.inf)
        hi = np.full(3, -np.inf)
        for g in strip_coll:
            rb = model.geom_rbound[g]
            lo = np.minimum(lo, d.geom_xpos[g] - rb)
            hi = np.maximum(hi, d.geom_xpos[g] + rb)
        o["strip_aabb"] = (lo.copy(), hi.copy())
        clo = np.full(3, np.inf)
        chi = np.full(3, -np.inf)
        ncord = 0
        for g in range(model.ngeom):
            nm = mujoco.mj_id2name(model, G, g) or ""
            if model.geom_bodyid[g] in sub and ("cord" in nm or "wall" in nm or "plug" in nm) and "socket_" in nm:
                ncord += 1
                c0 = d.geom_xpos[g]
                Rg = d.geom_xmat[g].reshape(3, 3)
                if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                    r, hl = model.geom_size[g][0], model.geom_size[g][1]
                    ends = np.array([c0 + Rg[:, 2] * hl, c0 - Rg[:, 2] * hl])
                    clo = np.minimum(clo, ends.min(0) - r)
                    chi = np.maximum(chi, ends.max(0) + r)
                else:
                    rb = model.geom_rbound[g]
                    clo = np.minimum(clo, c0 - rb)
                    chi = np.maximum(chi, c0 + rb)
        o["cord_aabb"] = (clo.copy(), chi.copy()) if ncord else None
        # cameras at the capture pose (fixed camera is static; wrist camera moves with the arm)
        cams = {}
        for name, cid in ((C.CAM_FIXED, info.cam_fixed), (C.CAM_WRIST, info.cam_wrist)):
            cams[name] = (d.cam_xpos[cid].copy(), (d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])).copy(),
                          C.K_NATIVE[name])
        o["cams0"] = cams
        self._scratch = d

    # ── layout ──────────────────────────────────────────────────────────────
    def _charger_pts_world(self, x, y, yaw):
        o = self._o
        Rz = R.from_euler("z", yaw).as_matrix()
        return o["charger_pts_body"] @ Rz.T + np.array([x, y, CHARGER_REST_Z])

    @staticmethod
    def _visible(points_w, cam, margin=VIS_MARGIN_PX):
        cpos, Ropt, K = cam
        Xc = (points_w - cpos) @ Ropt
        if np.any(Xc[:, 2] < 0.10):
            return False
        u = K["fx"] * Xc[:, 0] / Xc[:, 2]
        v = K["fy"] * Xc[:, 1] / Xc[:, 2]
        half = C.SQUARE_SRC / 2 - margin
        return bool(np.all(np.abs(u) <= half) and np.all(np.abs(v) <= half))

    @staticmethod
    def _project_512(points_w, cam):
        cpos, Ropt, K = cam
        Xc = (points_w - cpos) @ Ropt
        s = C.OUT_SIZE / C.SQUARE_SRC
        u = K["fx"] * Xc[:, 0] / Xc[:, 2] * s + C.OUT_SIZE / 2
        v = K["fy"] * Xc[:, 1] / Xc[:, 2] * s + C.OUT_SIZE / 2
        return np.stack([u, v], axis=1)

    def _hulls_overlap_512(self, pa_w, pb_w, cam):
        import cv2
        pa = self._project_512(pa_w, cam).astype(np.float32)
        pb = self._project_512(pb_w, cam).astype(np.float32)
        ca = np.zeros((C.OUT_SIZE, C.OUT_SIZE), np.uint8)
        cb = np.zeros((C.OUT_SIZE, C.OUT_SIZE), np.uint8)
        cv2.fillConvexPoly(ca, cv2.convexHull(pa).astype(np.int32), 1)
        cv2.fillConvexPoly(cb, cv2.convexHull(pb).astype(np.int32), 1)
        return bool(np.any(ca & cb))

    def _masks(self, info):
        """Rendered hand masks {cam: bool 512x512}: core twingen.layout.get_masks(task) (built by
        the orchestrator parent with EGL), else info.hand_masks, else None (fallback boxes)."""
        if self._mask_cache is None:
            masks = getattr(info, "hand_masks", None)       # core fills this in the workers
            if not masks:
                try:
                    from .. import layout as L
                    masks = L.get_masks(self)
                except (ImportError, AttributeError, FileNotFoundError, OSError):
                    masks = None
            self._mask_cache = masks if masks else {}
        return self._mask_cache

    def _hand_occluded(self, pts_w, info, cam_name, cam):
        """Rendered hand mask when available, else the measured table-plane finger shadow boxes
        (wrist camera only)."""
        masks = self._masks(info)
        if masks and cam_name in masks:
            import cv2
            uv = self._project_512(pts_w, cam).astype(np.float32)
            canvas = np.zeros((C.OUT_SIZE, C.OUT_SIZE), np.uint8)
            cv2.fillConvexPoly(canvas, cv2.convexHull(uv).astype(np.int32), 1)
            return bool(np.any(canvas.astype(bool) & masks[cam_name]))
        if cam_name == C.CAM_WRIST:
            for (x0, x1), (y0, y1) in HAND_SHADOW_BOXES:
                if np.any((pts_w[:, 0] >= x0) & (pts_w[:, 0] <= x1) & (pts_w[:, 1] >= y0) & (pts_w[:, 1] <= y1)):
                    return True
        return False

    def _layout_side_ok(self, x, y, yaw, sdx, sdy, sdyaw=0.0) -> bool:
        """Hook for variants that restrict which side of the strip the charger starts on (default: any)."""
        return True

    def _in_strip_box(self, x, y, sdx, sdy, sdyaw) -> bool:
        """Charger centre inside the rbound-inflated strip AABB moved with the strip.  Default (V4): translation only,
        the +-2 deg yaw jitter is ignored.  Variants with a larger strip yaw (socket_c) test in the strip's rotated frame."""
        lo, hi = self._o["strip_aabb"]
        return bool(lo[0] + sdx <= x <= hi[0] + sdx and lo[1] + sdy <= y <= hi[1] + sdy)

    def _in_cord_box(self, x, y, sdx, sdy, sdyaw) -> bool:
        """Charger centre within one charger radius of the cord box moved with the strip (default: translation only)."""
        o = self._o
        if o["cord_aabb"] is None:
            return False
        clo, chi = o["cord_aabb"]
        r = o["charger_radius"]
        return bool(clo[0] - r + sdx <= x <= chi[0] + r + sdx and clo[1] - r + sdy <= y <= chi[1] + r + sdy)

    def _strip_view_reject(self, strip_pos, strip_R, info, cams) -> Optional[str]:
        """Hook: rejection reason if the perturbed strip is not visible enough at frame 0, else None.  Default: no
        test here (the frame-0 seg target checks the strip after rendering)."""
        return None

    def _ext_ok(self, q):
        cap = C.CAPTURE_QPOS_ARM
        return abs(q[1] - cap[1]) <= LIFT_WINDOW and abs(q[3] - cap[3]) <= WRIST1_WINDOW

    def _solve(self, solver, p, Rm, q):
        q2, ok, _, _ = solver.solve(p, Rm, q)
        return q2, bool(ok and self._ext_ok(q2))

    def _bad_kinematic_contacts(self, model, d, q, charger_pos, charger_R):
        """mj_forward at arm q (gripper open) with the charger placed; True if any arm contact or
        hand/pad contact with static geometry or the strip."""
        d.qpos[:6] = q
        d.qpos[6:14] = 0.0
        d.qpos[CHARGER_Q][:3] = charger_pos
        d.qpos[CHARGER_Q][3:] = _quat_wxyz(charger_R)
        d.qvel[:] = 0
        mujoco.mj_forward(model, d)
        n = d.ncon
        if n == 0:
            return False
        cls = self._o["geom_cls"]
        g = d.contact.geom[:n]
        c1, c2 = cls[g[:, 0]], cls[g[:, 1]]
        if np.any((c1 == CLS_A) | (c2 == CLS_A)):
            return True
        hand = np.isin(c1, (CLS_H, CLS_P)) | np.isin(c2, (CLS_H, CLS_P))
        stat = np.isin(c1, (CLS_W, CLS_S)) | np.isin(c2, (CLS_W, CLS_S))
        return bool(np.any(hand & stat))

    def precheck(self, model, solver, x, y, yaw, sdx, sdy, sdyaw, strip_pos, strip_quat):
        """IK + kinematic collision pre-check of one candidate. Returns (ok, reason, detail)."""
        o = self._o
        d = self._scratch
        sb = o["strip_body"]
        pos_save, quat_save = model.body_pos[sb].copy(), model.body_quat[sb].copy()
        model.body_pos[sb] = strip_pos
        model.body_quat[sb] = strip_quat
        try:
            Rc = R.from_euler("z", yaw).as_matrix()
            c = np.array([x, y, CHARGER_REST_Z])
            Rg = Rc @ self.R_HC
            pg = c + Rc @ self.P_HC
            cap = C.CAPTURE_QPOS_ARM
            q_app, ok1 = self._solve(solver, pg + [0, 0, APPROACH_HEIGHT], Rg, cap)
            if not ok1:
                return False, "ik_approach", None
            q_g, ok2 = self._solve(solver, pg, Rg, q_app)
            if not ok2:
                return False, "ik_grasp", None
            q_l, ok3 = self._solve(solver, pg + [0, 0, LIFT_HEIGHT], Rg, q_g)
            if not ok3:
                return False, "ik_lift", None
            # entry pose with the perturbed strip
            d.qpos[:6] = cap
            d.qpos[6:14] = 0.0
            d.qpos[CHARGER_Q][:3] = c
            d.qpos[CHARGER_Q][3:] = _quat_wxyz(Rc)
            mujoco.mj_forward(model, d)
            e = d.site_xpos[o["entry_site"]].copy()
            Re = d.site_xmat[o["entry_site"]].reshape(3, 3).copy()
            Rd = r_des_from_entry(Re)
            nrm = Re[:, 2]
            T = nominal_T_pc(self.R_HC, self.P_HC)
            hover_c = e + (SEAT_STANDOFF + HOVER_STANDOFF) * nrm
            seat_c = e + SEAT_STANDOFF * nrm
            pp_h, pR_h = pinch_for(hover_c, Rd, T)
            pp_s, _ = pinch_for(seat_c, Rd, T)
            above = pp_h + [0, 0, ABOVE_HOVER]
            p0 = pg + [0, 0, LIFT_HEIGHT]
            rel = _rotvec(pR_h @ Rg.T)
            q = q_l
            for s in np.linspace(0, 1, 31)[1:]:
                m = _minjerk(s)
                q, ok = self._solve(solver, p0 + (above - p0) * m, _exp(m * rel) @ Rg, q)
                if not ok:
                    return False, "ik_transport", None
            for s in np.linspace(0, 1, 11)[1:]:
                q, ok = self._solve(solver, above + (pp_h - above) * s, pR_h, q)
                if not ok:
                    return False, "ik_to_hover", None
            q_h = q
            for s in np.linspace(0, 1, 6)[1:]:
                q, ok = self._solve(solver, pp_h + (pp_s - pp_h) * s, pR_h, q)
                if not ok:
                    return False, "ik_seat", None
            q_s = q
            # kinematic collision checks
            if self._bad_kinematic_contacts(model, d, q_app, c, Rc):
                return False, "col_approach", None
            if self._bad_kinematic_contacts(model, d, q_g, c, Rc):
                return False, "col_grasp", None
            if self._bad_kinematic_contacts(model, d, q_h, hover_c, Rd):
                return False, "col_hover", None
            if self._bad_kinematic_contacts(model, d, q_s, seat_c, Rd):
                return False, "col_seat", None
            detail = {"q_grasp": q_g.tolist(), "q_seat": q_s.tolist(),
                      "approach_rot_deg": float(np.degrees(np.linalg.norm(_rotvec(Rg @ self._info.pinch_R0.T)))),
                      "transport_rot_deg": float(np.degrees(np.linalg.norm(rel)))}
            return True, "ok", detail
        finally:
            model.body_pos[sb] = pos_save
            model.body_quat[sb] = quat_save

    def sample_layout(self, rng, model, data, info, solver) -> Optional[dict]:
        self._info = info
        self._o = info.objects
        o = self._o
        cams = o["cams0"]
        rej = {}
        for tries in range(1, MAX_SAMPLE_TRIES + 1):
            x = float(rng.uniform(*LAYOUT_X_RANGE))
            y = float(rng.uniform(*LAYOUT_Y_RANGE))
            yaw = float(np.deg2rad(rng.uniform(*YAW_RANGE_DEG)))
            if self.STRIP_HOLD_TRIES <= 1 or (tries - 1) % self.STRIP_HOLD_TRIES == 0:
                sdx, sdy = (float(v) for v in rng.uniform(-self.STRIP_DXY, self.STRIP_DXY, size=2))
                sdyaw = float(np.deg2rad(rng.uniform(-self.STRIP_DYAW_DEG, self.STRIP_DYAW_DEG)))
                strip_pos = o["strip_pos0"] + np.array([sdx, sdy, 0.0])
                strip_R = _R_from_quat_wxyz(o["strip_quat0"]) @ R.from_euler("z", sdyaw).as_matrix()
                strip_quat = _quat_wxyz(strip_R)

            def reject(reason):
                rej[reason] = rej.get(reason, 0) + 1

            if self._in_strip_box(x, y, sdx, sdy, sdyaw):
                reject("strip_aabb"); continue
            if self._in_cord_box(x, y, sdx, sdy, sdyaw):
                reject("cord_box"); continue
            if not self._layout_side_ok(x, y, yaw, sdx, sdy, sdyaw):
                reject("wrong_side"); continue
            rr = np.hypot(x, y)
            if not (REACH_R_RANGE[0] <= rr <= REACH_R_RANGE[1]):
                reject("reach"); continue
            pts = self._charger_pts_world(x, y, yaw)
            vis_ok = True
            for name in (C.CAM_FIXED, C.CAM_WRIST):
                if not self._visible(pts, cams[name]):
                    vis_ok = False
                    reject(f"vis_{name}")
                    break
                if self._hand_occluded(pts, info, name, cams[name]):
                    vis_ok = False
                    reject(f"handmask_{name}")
                    break
            if not vis_ok:
                continue
            why = self._strip_view_reject(strip_pos, strip_R, info, cams)
            if why is not None:
                reject(why); continue
            # charger partly hidden behind the strip in the fixed camera (strip is always nearer)
            if o["strip_shell_body"] is not None and y > o["strip_pos0"][1]:
                shell_w = o["strip_shell_body"] @ strip_R.T + strip_pos
                if self._hulls_overlap_512(pts, shell_w, cams[C.CAM_FIXED]):
                    reject("strip_occludes_fixed"); continue
            ok, reason, detail = self.precheck(model, solver, x, y, yaw, sdx, sdy, sdyaw, strip_pos, strip_quat)
            if not ok:
                reject(reason); continue
            return {
                "task": self.name, "target_outlet": TARGET_OUTLET,
                "charger": {"x": x, "y": y, "z": float(CHARGER_REST_Z), "yaw": yaw,
                            "quat": [float(v) for v in _quat_wxyz(R.from_euler("z", yaw).as_matrix())]},
                "strip": {"dx": sdx, "dy": sdy, "dyaw": sdyaw,
                          "pos": [float(v) for v in strip_pos], "quat": [float(v) for v in strip_quat]},
                "tries": int(tries), "rejections": {k: int(v) for k, v in rej.items()},
                "approach_rot_deg": detail["approach_rot_deg"], "transport_rot_deg": detail["transport_rot_deg"],
            }
        return None

    def apply_layout(self, model, data, info, layout: dict, model_only: bool = False) -> None:
        o = info.objects
        sb = o["strip_body"]
        model.body_pos[sb] = np.asarray(layout["strip"]["pos"], float)
        model.body_quat[sb] = np.asarray(layout["strip"]["quat"], float)
        if not model_only:
            ch = layout["charger"]
            data.qpos[CHARGER_Q][:3] = [ch["x"], ch["y"], ch["z"]]
            data.qpos[CHARGER_Q][3:] = np.asarray(ch["quat"], float)
            data.qvel[o["charger_dofadr"]:o["charger_dofadr"] + 6] = 0.0

    def settled_layout(self, model, data, info, layout: dict) -> dict:
        o = info.objects
        pos = data.qpos[CHARGER_Q][:3].copy()
        quat = data.qpos[CHARGER_Q][3:].copy()
        yaw = float(R.from_quat(quat, scalar_first=True).as_euler("zyx")[0])
        e = data.site_xpos[o["entry_site"]].copy()
        return {"charger_pos": pos.tolist(), "charger_quat": quat.tolist(), "charger_yaw": yaw,
                "entry_pos": e.tolist()}

    # ── expert ──────────────────────────────────────────────────────────────
    def make_expert(self, rng, model, data, info, settled: dict):
        self._info = info
        self._o = info.objects
        self._stats = {"max_pad_force": 0.0, "max_strip_force": 0.0, "max_charger_force": 0.0,
                       "hand_charger_contacts": 0, "max_upright_dev_deg": 0.0, "max_pitch_dev_deg": 0.0}
        self._expert = SocketExpert(self, rng, model, data, info, settled)
        return self._expert

    # ── contact rules (per substep, vectorised) ─────────────────────────────
    def contact_check(self, model, data, info, phase: int, t: int, force_fn: Callable[[int], float]) -> ContactVerdict:
        st = self._stats
        n = data.ncon
        if n == 0:
            return ContactVerdict(None, st)
        cls = info.objects["geom_cls"]
        g = data.contact.geom[:n]
        c1, c2 = cls[g[:, 0]], cls[g[:, 1]]
        lo = np.minimum(c1, c2)
        hi = np.maximum(c1, c2)
        if np.any(lo == CLS_A):
            return ContactVerdict("arm_contact", st)
        hand = (lo == CLS_H) | (lo == CLS_P)
        if np.any(hand & (hi == CLS_W)):
            return ContactVerdict("hand_static", st)
        if np.any(hand & (hi == CLS_S)):
            return ContactVerdict("hand_strip", st)
        cw = (lo == CLS_C) & (hi == CLS_W)
        if np.any(cw) and phase not in CW_ALLOWED:
            return ContactVerdict("charger_dropped", st)
        cs = (lo == CLS_C) & (hi == CLS_S)
        if np.any(cs) and phase not in CS_ALLOWED:
            return ContactVerdict("early_strip_contact", st)
        hc = (lo == CLS_H) & (hi == CLS_C)
        if np.any(hc):
            st["hand_charger_contacts"] += int(hc.sum())
        pc = (lo == CLS_P) & (hi == CLS_C)
        for i in np.flatnonzero(pc):
            f = abs(float(force_fn(int(i))))
            if f > st["max_pad_force"]:
                st["max_pad_force"] = f
            if f > PAD_FORCE_MAX:
                return ContactVerdict("pad_force", st)
        for i in np.flatnonzero(cs):
            f = abs(float(force_fn(int(i))))
            if f > st["max_strip_force"]:
                st["max_strip_force"] = f
            if f > STRIP_FORCE_MAX:
                return ContactVerdict("strip_force", st)
        # net external contact force on the charger (vector sum; a balanced squeeze nets ~0)
        inv = (c1 == CLS_C) | (c2 == CLS_C)
        if np.any(inv):
            net = np.zeros(3)
            frames = data.contact.frame[:n]
            for i in np.flatnonzero(inv):
                mujoco.mj_contactForce(model, data, int(i), self._f6)
                fw = frames[i].reshape(3, 3).T @ self._f6[:3]
                net += fw if c2[i] == CLS_C else -fw
            fn = float(np.linalg.norm(net))
            if fn > st["max_charger_force"]:
                st["max_charger_force"] = fn
            if fn > CHARGER_NET_FORCE_MAX:
                return ContactVerdict("charger_force", st)
        return ContactVerdict(None, st)

    # ── per-frame rules ─────────────────────────────────────────────────────
    def frame_rule(self, model, data, info, phase: int, t: int) -> Optional[str]:
        ex = self._expert
        if ex is not None and ex.fail:
            return ex.fail
        o = info.objects
        st = self._stats
        if phase in UPRIGHT_PHASES:
            Rc = data.xmat[o["charger_body"]].reshape(3, 3)
            dev = float(np.degrees(np.arccos(np.clip(-Rc[2, 1], -1.0, 1.0))))   # plug axis (+Y_c) vs -Z
            st["max_upright_dev_deg"] = max(st["max_upright_dev_deg"], dev)
            if dev > UPRIGHT_TOL_DEG:
                return "charger_tilt"
        if phase in PITCH_PHASES:
            tz = data.site_xmat[info.pinch_site].reshape(3, 3)[:, 2]
            pitch = float(np.degrees(np.arcsin(np.clip(-tz[2], -1.0, 1.0))))   # ALPHA nominal (90-ALPHA from -Z)
            st["max_pitch_dev_deg"] = max(st["max_pitch_dev_deg"], abs(pitch - self.HAND_PITCH_DEG))
            if abs(pitch - self.HAND_PITCH_DEG) > HAND_PITCH_TOL_DEG:
                return "hand_pitch"
        return None

    # ── success ─────────────────────────────────────────────────────────────
    def success(self, model, data, info, trace: dict, settled: dict) -> Optional[str]:
        o = info.objects
        ex = self._expert
        if ex is not None and not ex.seated:
            return "not_seated"
        e = data.site_xpos[o["entry_site"]]
        Re = data.site_xmat[o["entry_site"]].reshape(3, 3)
        nrm = Re[:, 2]
        c = data.xpos[o["charger_body"]]
        Rc = data.xmat[o["charger_body"]].reshape(3, 3)
        tilt = float(np.degrees(np.arccos(np.clip(np.dot(Rc[:, 1], -nrm), -1.0, 1.0))))
        if tilt > UPRIGHT_TOL_DEG:
            return "final_tilt"
        fz = float((Re.T @ (data.site_xpos[o["face_site"]] - e))[2])
        if abs(fz) > SEAT_FACE_TOL:
            return "final_face"
        tips = 0.5 * (data.site_xpos[o["tip_sites"][0]] + data.site_xpos[o["tip_sites"][1]])
        le = Re.T @ (tips - e)
        if le[2] > -SUCC_TIPS_BELOW:
            return "final_depth"
        if np.linalg.norm(le[:2]) > SUCC_LAT_TOL:
            return "final_lateral"
        dof = o["charger_dofadr"]
        if float(np.linalg.norm(data.qvel[dof:dof + 3])) > SUCC_SPEED_TOL:
            return "settle_vel"
        qpos = trace["qpos"]
        win = qpos[-N_HOLD:, CHARGER_Q][:, :3]
        if float(np.max(np.linalg.norm(win - win[-1], axis=1))) > SUCC_DRIFT_TOL:
            return "settle_drift"
        if data.qpos[info.left_driver_qadr] > SUCC_DRIVER_Q:
            return "gripper_not_open"
        if np.linalg.norm(data.site_xpos[info.pinch_site] - c) < SUCC_PINCH_DIST:
            return "no_retreat"
        n = data.ncon
        if n:
            cls = o["geom_cls"]
            g = data.contact.geom[:n]
            c1, c2 = cls[g[:, 0]], cls[g[:, 1]]
            hand = np.isin(c1, (CLS_H, CLS_P)) | np.isin(c2, (CLS_H, CLS_P))
            obj = np.isin(c1, (CLS_C, CLS_S)) | np.isin(c2, (CLS_C, CLS_S))
            if np.any(hand & obj):
                return "hand_still_touching"
        return None

    # ── rendering helpers ───────────────────────────────────────────────────
    def seg_targets(self, model, data, info, layout: dict) -> list[SegTarget]:
        o = info.objects
        c = data.xpos[o["charger_body"]]
        Rc = data.xmat[o["charger_body"]].reshape(3, 3)
        charger_pts = o["charger_pts_body"] @ Rc.T + c
        sb = o["strip_body"]
        sp = data.xpos[sb]
        sR = data.xmat[sb].reshape(3, 3)
        if o["strip_shell_body"] is not None:
            strip_pts = o["strip_shell_body"] @ sR.T + sp
        else:
            lo, hi = o["strip_aabb"]
            strip_pts = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        return [
            SegTarget("charger", "body-subtree", int(o["charger_body"]), charger_pts, min_ratio=0.80, margin_px=6.0),
            SegTarget("strip", "body-subtree", int(sb), strip_pts, min_ratio=0.5, margin_px=6.0),
        ]

    def record_extra(self, model, data, info) -> dict:
        o = info.objects
        ex = self._expert
        e = data.site_xpos[o["entry_site"]]
        Re = data.site_xmat[o["entry_site"]].reshape(3, 3)
        tips = 0.5 * (data.site_xpos[o["tip_sites"][0]] + data.site_xpos[o["tip_sites"][1]])
        le = Re.T @ (tips - e)
        fz = float((Re.T @ (data.site_xpos[o["face_site"]] - e))[2])
        Rc = data.xmat[o["charger_body"]].reshape(3, 3)
        return {
            "tips_lat_mm": float(np.linalg.norm(le[:2]) * 1e3),
            "tips_z_mm": float(le[2] * 1e3),
            "face_z_mm": fz * 1e3,
            "charger_tilt_deg": float(np.degrees(np.arccos(np.clip(-Rc[2, 1], -1.0, 1.0)))),
            "retries": float(ex.retries if ex is not None else 0),
            "grip_cmd": float(ex.grip if ex is not None else 1.0),
            "pad_force_max": float(self._stats.get("max_pad_force", 0.0)),
        }

    def episode_stats(self) -> dict:
        """Per-episode numbers for the ledger (expert + contact maxima)."""
        ex = self._expert
        d = dict(self._stats)
        if ex is not None:
            d.update(retries=ex.retries, slip_mm=ex.slip_mm, slip_deg=ex.slip_deg,
                     approach_rot_deg=ex.approach_rot_deg, transport_rot_deg=ex.transport_rot_deg,
                     align_frames=ex.align_frames, insert_frames=ex.insert_frames,
                     pre_align_lat_mm=ex.pre_align[0], pre_align_rot_deg=ex.pre_align[1],
                     jit_app=ex.jit_app, jit_tr=ex.jit_tr,
                     phase_frames={PHASE_NAMES[k]: v for k, v in ex.phase_frames.items()})
        return d

    def caption(self, layout: dict, settled: dict, n_frames: int) -> str:
        ch, sp = layout["charger"], layout["strip"]
        r = self._expert.retries if self._expert is not None else 0
        return (f"socket | {n_frames} frames | charger yaw {np.degrees(ch['yaw']):+.0f} deg at "
                f"({ch['x']:+.2f}, {ch['y']:+.2f}) | strip ({sp['dx']*1e3:+.1f}, {sp['dy']*1e3:+.1f}) mm "
                f"{np.degrees(sp['dyaw']):+.1f} deg | retries {r}")

    def overlay(self, t: int, trace: dict) -> str:
        n = len(trace["phase"])
        ph = int(trace["phase"][t])
        ex = trace.get("extras", {})
        layout = trace.get("layout", {})
        yaw = np.degrees(layout["charger"]["yaw"]) if isinstance(layout, dict) and "charger" in layout else float("nan")
        grip = trace["action"][t, 6] if "action" in trace else float("nan")

        def ev(k):
            v = ex.get(k)
            return float(v[t]) if v is not None else float("nan")
        return (f"Socket | outlet top_0 (front-left) | {PHASE_NAMES[ph]} | yaw {yaw:+.0f} deg | {t+1}/{n} | "
                f"grip {grip:.2f} | tips->entry {ev('tips_lat_mm'):.2f}/{ev('tips_z_mm'):+.1f} mm | "
                f"face->top {ev('face_z_mm'):+.2f} mm | retries {int(ev('retries')) if ex else 0}")
