"""Paper Cup Stacking task plugin (task_index 1).

Three identical deformable paper cups (MuJoCo flex shells, 193 vertices each)
start upside down at randomised poses visible to both dataset cameras; the
robot nests them into one stack.

Phase ids (uint8 per frame): base id + 10 * cycle, so the cycle is recoverable
from a trace.  base: SETTLE 0, APPROACH 1, DESCEND 2, CLOSE 3, LIFT 4,
TRANSPORT 5, NEST 6, OPEN 7, RETREAT 8, HOLD 9.  Cycle 0 handles order[1]
onto the base order[0]; cycle 1 handles order[2] onto the 2-stack; HOLD is
recorded as 19.
"""
from __future__ import annotations

import time
from typing import Callable, Optional

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

from .. import constants as C
from .. import layout as L
from .base import Command, ContactVerdict, SegTarget, TaskSpec, register

# ── Phase ids ─────────────────────────────────────────────────────────────────
PH_SETTLE, PH_APPROACH, PH_DESCEND, PH_CLOSE, PH_LIFT = 0, 1, 2, 3, 4
PH_TRANSPORT, PH_NEST, PH_OPEN, PH_RETREAT, PH_HOLD = 5, 6, 7, 8, 9
PHASE_NAMES = ["SETTLE", "APPROACH", "DESCEND", "CLOSE", "LIFT",
               "TRANSPORT", "NEST", "OPEN", "RETREAT", "HOLD"]


def phase_id(base: int, cycle: int) -> int:
    return int(base + 10 * cycle)


def phase_base(ph: int) -> int:
    return int(ph) % 10


def phase_cycle(ph: int) -> int:
    return int(ph) // 10


# ── Geometry (twin config/cups.json, scripts/build_cups.py) ───────────────────
TABLE_Z = -0.18784392              # tabletop (verified from the table geom at analyze)
CUP_BODY_Z = -0.187443923          # stored z of the cup parent frames (table + 0.4 mm)
CUP_H = 0.106                      # cup height
RIM_R_OUT = 0.0445                 # outer rim radius (mouth, at the table)
TOP_R_OUT = 0.029                  # outer radius of the closed top (base of the cup)
N_VERT = 193
RING_R = np.array([0.04375, 0.039875, 0.036, 0.032125, 0.02825])     # centreline radii rings 0..4
RING_Z = np.array([0.00075, 0.026875, 0.053, 0.079125, 0.10525])     # local z of rings 0..4
NEST_PITCH = 0.0096                # mouth-height step between nested cups (measured 9.6 mm)
STACK_TOP_VIS_Z = 0.125            # height of the 2-stack top used for the base-cell visibility rule

# ── Grasp recipe (measured, see cups_design.md section 2 and cups_verify.md (b)) ──
H_G_NOM, H_G_JIT, H_G_RANGE = 0.085, 0.0015, (0.083, 0.087)   # pinch height above the table at grasp
A6_GRASP, A6_RANGE = 0.64, (0.60, 0.68)                       # commanded open fraction while holding
# free-air inner-face pad gap vs ctrl (mm), measured on the twin gripper (verifier table)
GAP_TABLE_CTRL = np.array([0.0, 91.8, 100.0, 107.1, 135.0, 150.0, 180.0, 255.0])
GAP_TABLE_MM = np.array([85.1, 56.1, 53.3, 50.9, 41.0, 35.6, 24.6, 0.0])
PAD_FORCE_MAX = 5.0                # N per pad-cup contact normal (observed max 1.1 N)

# ── Motion ───────────────────────────────────────────────────────────────────
APPROACH_H = 0.05
LIFT_H = 0.15
RETREAT_H = 0.08
SETTLE_S, CLOSE_S, CLOSE_RAMP_S, OPEN_S, HOLD_S = 0.5, 0.7, 0.4, 0.6, 1.5
APPROACH_S, DESCEND_S, TRANSPORT_S, NEST_S, RETREAT_S, LIFT_S = 2.5, 1.0, 2.0, 1.5, 1.0, 1.0
NEST_SPEED_CAP = 0.18              # m/s peak during the nest descent (plan: 0.11 was stable; 0.18 keeps 1.5 s)
NEST_STOP_MM = 1.5                 # stop when the held mouth is within this of the seat height
NEST_SLIP_MM = 3.0                 # or when in-hand slip exceeds this
NEST_JAM_MM = 8.0                  # mouth stalled this far above the seat (no slip) -> nest_jam
NEST_DROP_MAX_MM = 20.0            # slip-stop this far above the seat is abnormal -> nest_jam
NEST_DWELL_FR = 4                  # frames to hold after the stop before OPEN
RELEASE_ZERO_FR = 4                # consecutive zero hand-flex-contact frames before RETREAT
RELEASE_MAX_EXTRA_FR = 24          # frames allowed after the OPEN ramp to satisfy the gate
RECENTRE_START_FR = 2              # frames after the ramp before the xy recentring servo may act
RECENTRE_GAIN = 0.6                # fraction of the measured pinch->cup-axis offset applied per frame
RECENTRE_MAX_MM = 3.0              # per-frame cap of the recentring step
GRASP_MIN_PAD_CONTACTS = 30
GRASP_DZ_TOL = 0.004
SLIP_DZ_TOL = 0.004
SLIP_MIN_MOUTH_H = 0.100
TILT_MAX_DEG = 8.0
DISTURB_MM = 10.0
JITTER_RANGE = (1.0, 1.15)         # slow-down only (verifier (d))
GRASP_XY_JIT = 0.002

# ── Layout sampler ───────────────────────────────────────────────────────────
REGION_X = (-0.25, 0.06)
REGION_Y = (-0.57, -0.35)
MIN_DIST = 0.125
HULL_OVERLAP_MAX = 0.10            # of the smaller projected hull, either camera
MAX_SAMPLE_TRIES = 20000

# ── Success (final 1.0 s window) ─────────────────────────────────────────────
SUCCESS_WINDOW_S = 1.0
SUCCESS_XY_MM = 8.0
HEIGHT_BANDS_MM = ((0.0, 3.0), (7.0, 13.0), (16.0, 23.0))
AXIS_TILT_MAX_DEG = 5.0
RING_DEV_MAX = 0.15
FLEX_QVEL_MAX = 0.01
DRIFT_MAX_MM = 2.0
DRIVER_OPEN_Q = 0.05
RETREAT_CLEAR = 0.040

# geom classes
CLS_W, CLS_A, CLS_H, CLS_P, CLS_T, CLS_F = 0, 1, 2, 3, 4, 5


def gap_mm(a6: float) -> float:
    """Free-air inner-face pad gap for a commanded open fraction (measured table, interpolated)."""
    ctrl = 255.0 * (1.0 - float(np.clip(a6, 0.0, 1.0)))
    return float(np.interp(ctrl, GAP_TABLE_CTRL, GAP_TABLE_MM))


def minjerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def seg_duration(nominal_s: float, dist_m: float, jitter: float = 1.0, cap: float = C.EE_SPEED_CAP) -> float:
    return max(nominal_s, C.MINJERK_PEAK * dist_m / cap) * jitter


# ── Cup pose from flex vertices ──────────────────────────────────────────────
def cup_vertices(model, data, flex_id: int) -> np.ndarray:
    a = int(model.flex_vertadr[flex_id])
    return data.flexvert_xpos[a:a + N_VERT]


def cup_pose(V: np.ndarray):
    """(mouth centre, top centre, unit axis mouth->top, tilt deg) from the 193 vertices."""
    c0 = V[0:32].mean(axis=0)
    c4 = V[128:160].mean(axis=0)
    ax = c4 - c0
    n = np.linalg.norm(ax)
    ax = ax / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])
    tilt = float(np.degrees(np.arccos(np.clip(ax[2], -1.0, 1.0))))
    return c0, c4, ax, tilt


def ring_radius_dev(V: np.ndarray, ax: np.ndarray) -> float:
    """Max relative deviation of any ring vertex radius (in the plane perpendicular to the
    axis) from the nominal ring radius -> crush / ovalisation check."""
    worst = 0.0
    for j in range(5):
        ring = V[32 * j:32 * j + 32]
        c = ring.mean(axis=0)
        d = ring - c
        d = d - np.outer(d @ ax, ax)
        r = np.linalg.norm(d, axis=1)
        worst = max(worst, float(np.max(np.abs(r - RING_R[j])) / RING_R[j]))
    return worst


def _cup_sample_points(x, y, z_tab, yaw=0.0):
    """64 points: outer rim circle on the table and the outer top circle at CUP_H."""
    ang = np.linspace(0, 2 * np.pi, 32, endpoint=False) + yaw
    rim = np.stack([x + RIM_R_OUT * np.cos(ang), y + RIM_R_OUT * np.sin(ang), np.full(32, z_tab)], 1)
    top = np.stack([x + TOP_R_OUT * np.cos(ang), y + TOP_R_OUT * np.sin(ang), np.full(32, z_tab + CUP_H)], 1)
    return np.vstack([rim, top])


def _stack_top_points(x, y, z_tab):
    ang = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    return np.stack([x + TOP_R_OUT * np.cos(ang), y + TOP_R_OUT * np.sin(ang),
                     np.full(32, z_tab + STACK_TOP_VIS_Z)], 1)


def _hull_overlap_ratio(pts_a, pts_b, cam_pos, cam_R, K) -> float:
    """Intersection of the two projected convex hulls (512-crop pixels) over the smaller hull."""
    import cv2
    pa = L._project_512(pts_a, cam_pos, cam_R, K).astype(np.float32)
    pb = L._project_512(pts_b, cam_pos, cam_R, K).astype(np.float32)
    ca = np.zeros((C.OUT_SIZE, C.OUT_SIZE), np.uint8)
    cb = np.zeros((C.OUT_SIZE, C.OUT_SIZE), np.uint8)
    cv2.fillConvexPoly(ca, cv2.convexHull(pa).astype(np.int32), 1)
    cv2.fillConvexPoly(cb, cv2.convexHull(pb).astype(np.int32), 1)
    inter = int(np.count_nonzero(ca & cb))
    smaller = max(1, min(int(ca.sum()), int(cb.sum())))
    return inter / smaller


def describe_hand_flex(model, data, task, max_rows=6):
    """Rows 'geom(body) - flex k @ (x,y,z) dist' for the hand-flex contacts (diagnostics)."""
    n = data.ncon
    if n == 0 or model is None:
        return []
    g = data.contact.geom[:n]
    f = data.contact.flex[:n]
    gc = task._geom_class
    rows = []
    for i in range(n):
        g1, g2 = int(g[i, 0]), int(g[i, 1])
        gs = g1 if g1 >= 0 else g2
        fl = int(f[i, 1]) if f[i, 1] >= 0 else int(f[i, 0])
        if gs < 0 or fl < 0 or gc[gs] not in (CLS_H, CLS_P):
            continue
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gs) or ""
        bn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gs])) or ""
        rows.append(f"{nm or bn}({gs}) - flex{fl} @ {np.round(data.contact.pos[i], 4).tolist()} d={data.contact.dist[i]:.4f}")
        if len(rows) >= max_rows:
            break
    return rows


# ── The expert ───────────────────────────────────────────────────────────────
class CupsExpert:
    """Two pick-nest cycles + HOLD. Open-loop min-jerk segments for APPROACH/DESCEND/LIFT/
    TRANSPORT/RETREAT; closed-loop NEST (stop on seat or slip) and OPEN (release gate).
    Boundary gates set `pending_fail`, which the task's frame_rule reports."""

    def __init__(self, rng: np.random.Generator, model, info, settled: dict, task: "CupsTask",
                 cycles=(0, 1)):
        self.task = task
        self.obj = info.objects
        self.pinch_site = info.pinch_site
        self.pad_geoms = np.array(sorted(info.pad_geoms), dtype=np.int64)
        self.z_tab = float(settled["z_tab"])
        self.order = [int(v) for v in settled["order"]]
        self.base = self.order[0]
        self.settled_mouth = np.asarray(settled["mouth"], dtype=float)
        self.cycles = list(cycles)
        self.n_cycles_total = 2
        # per-episode jitter
        self.psi = float(np.deg2rad(rng.uniform(-5.0, 5.0)))
        self.Rg = R.from_euler("z", self.psi).as_matrix() @ np.asarray(info.pinch_R0)
        self.h_g = float(np.clip(task.H_G_NOM + rng.uniform(-task.H_G_JIT, task.H_G_JIT), *task.H_G_RANGE))
        self.a6 = float(np.clip(task.A6_GRASP, *task.A6_RANGE))
        self.jit = [rng.uniform(*JITTER_RANGE) for _ in range(12)]
        self.pause = [rng.uniform(0.0, 0.2) for _ in range(6)]
        self.grasp_xy_jit = rng.uniform(-GRASP_XY_JIT, GRASP_XY_JIT, size=(2, 2))
        self.lift_jit = rng.uniform(-0.005, 0.01, size=2)
        # state
        self.ci = 0                     # index into self.cycles
        self.cycle = self.cycles[0]
        self.phase = PH_SETTLE
        self.seg = None
        self.pending_fail: Optional[str] = None
        self.done = False
        self.last_grip = 1.0
        self.held_tilt = 0.0
        self.dz_grasp = None            # pinch_z - mouth_z at the end of CLOSE
        self.events = []                # (t, text) for the log
        self.nest_result = {}
        self.nest_log = []              # (t, k, excess_mm, slip_mm, cmd_z - pinch_z mm, ncon) per NEST frame
        self.t_phase_start = {}
        self._first = True

    # -- helpers ----------------------------------------------------------------
    @property
    def held(self) -> Optional[int]:
        """Flex id of the cup being manipulated in the current cycle (None outside APPROACH..OPEN)."""
        if PH_APPROACH <= phase_base(self.phase) <= PH_OPEN:
            return self.order[self.cycle + 1]
        return None

    @property
    def n_stacked(self) -> int:
        return self.cycle + 1

    def stack_top_cup(self) -> int:
        return self.order[self.cycle]

    def _poses(self, model, data):
        return self.task.cup_poses(model, data)

    def _pinch(self, data):
        return data.site_xpos[self.pinch_site].copy()

    def _hand_flex_count(self, data) -> int:
        return self.task.hand_cup_contacts(data)

    def _pad_contacts_on(self, data, cup_idx):
        """(n contacts pad<->cup, both pads touching?)"""
        return self.task.pad_contacts_on(data, cup_idx)

    # -- segment construction ---------------------------------------------------
    def _move(self, p_from, R_from, p_to, R_to, dur_s, phase, grip):
        n = max(1, int(round(dur_s * C.FPS)))
        self.seg = dict(kind="move", n=n, k=0, p0=np.asarray(p_from, float), p1=np.asarray(p_to, float),
                        R0=R.from_matrix(R_from), R1=R.from_matrix(R_to), grip=grip, phase=phase)
        self.phase = phase

    def _hold(self, p, Rm, dur_s, phase, grip0, grip1, ramp_s=None):
        n = max(1, int(round(dur_s * C.FPS)))
        nr = n if ramp_s is None else max(1, int(round(ramp_s * C.FPS)))
        self.seg = dict(kind="hold", n=n, k=0, p0=np.asarray(p, float), R0=R.from_matrix(Rm),
                        grip0=grip0, grip1=grip1, nramp=nr, phase=phase)
        self.phase = phase

    def _grasp_xy(self, poses):
        k = self.order[self.cycle + 1]
        c0, c4, ax, tilt = poses[k]
        return 0.5 * (c0[:2] + c4[:2]) + self.grasp_xy_jit[self.cycle]

    # -- state machine ----------------------------------------------------------
    def step(self, t: int, model, data, info, cmd_p, cmd_R) -> Command:
        cmd_p = np.asarray(cmd_p, float)
        cmd_R = np.asarray(cmd_R, float)
        poses = self._poses(model, data)
        if self._first:
            self._first = False
            self._hold(cmd_p, cmd_R, SETTLE_S, phase_id(PH_SETTLE, self.cycle), 1.0, 1.0)
            self.t_phase_start[self.phase] = t
        elif self.seg["kind"] in ("move", "hold") and self.seg["k"] >= self.seg["n"]:
            self._transition(t, model, data, poses, cmd_p, cmd_R)
        elif self.seg["kind"] in ("nest", "open") and self.seg.get("finished"):
            self._transition(t, model, data, poses, cmd_p, cmd_R)

        seg = self.seg
        kind = seg["kind"]
        if kind == "move":
            seg["k"] += 1
            s = minjerk(seg["k"] / seg["n"])
            p = seg["p0"] + s * (seg["p1"] - seg["p0"])
            if seg["k"] >= seg["n"]:
                Rm = seg["R1"].as_matrix()
            else:
                Rm = Slerp([0, 1], R.concatenate([seg["R0"], seg["R1"]]))([s])[0].as_matrix()
            grip = seg["grip"]
        elif kind == "hold":
            seg["k"] += 1
            p = seg["p0"]
            Rm = seg["R0"].as_matrix()
            s = minjerk(seg["k"] / seg["nramp"])
            grip = seg["grip0"] + s * (seg["grip1"] - seg["grip0"])
        elif kind == "nest":
            p, Rm, grip = self._nest_step(t, data, poses, cmd_p, cmd_R)
        elif kind == "open":
            p, Rm, grip = self._open_step(t, data, cmd_p, cmd_R)
        else:
            raise RuntimeError(kind)

        self.last_grip = float(grip)
        held = self.held
        if held is not None:
            self.held_tilt = poses[held][3]
        done = bool(self.done and seg["kind"] == "hold" and seg["k"] >= seg["n"])
        cmd = Command(target_p=np.asarray(p, float), target_R=np.asarray(Rm, float),
                      grip=float(np.clip(grip, 0.0, 1.0)), phase=int(self.phase), done=done)
        if self.pending_fail is not None and hasattr(cmd, "fail"):
            cmd.fail = self.pending_fail
        return cmd

    def _transition(self, t, model, data, poses, cmd_p, cmd_R):
        ph = phase_base(self.phase)
        cyc = self.cycle
        if self.pending_fail is not None:
            # keep holding; the core ends the attempt on the frame_rule
            self._hold(cmd_p, cmd_R, 0.05, self.phase, self.last_grip, self.last_grip)
            return
        if ph in (PH_SETTLE, PH_RETREAT):
            if ph == PH_RETREAT:
                if self.ci + 1 < len(self.cycles):
                    self.ci += 1
                    self.cycle = self.cycles[self.ci]
                    cyc = self.cycle
                else:
                    self.done = True
                    self._hold(cmd_p, cmd_R, HOLD_S, phase_id(PH_HOLD, self.n_cycles_total - 1), 1.0, 1.0)
                    self.t_phase_start[self.phase] = t
                    return
            gxy = self._grasp_xy(poses)
            p_app = np.array([gxy[0], gxy[1], self.z_tab + self.h_g + APPROACH_H])
            d = float(np.linalg.norm(p_app - cmd_p))
            dur = seg_duration(APPROACH_S + self.pause[2 * cyc], d, self.jit[6 * cyc + 0])
            self._move(cmd_p, cmd_R, p_app, self.Rg, dur, phase_id(PH_APPROACH, cyc), 1.0)
        elif ph == PH_APPROACH:
            p_g = np.array([cmd_p[0], cmd_p[1], self.z_tab + self.h_g])
            dur = seg_duration(DESCEND_S + self.pause[2 * cyc + 1], float(np.linalg.norm(p_g - cmd_p)),
                               self.jit[6 * cyc + 1])
            self._move(cmd_p, cmd_R, p_g, self.Rg, dur, phase_id(PH_DESCEND, cyc), 1.0)
        elif ph == PH_DESCEND:
            self._hold(cmd_p, cmd_R, CLOSE_S, phase_id(PH_CLOSE, cyc), 1.0, self.a6, ramp_s=CLOSE_RAMP_S)
        elif ph == PH_CLOSE:
            held = self.order[cyc + 1]
            n_pad, both = self._pad_contacts_on(data, held)
            c0, c4, ax, tilt = poses[held]
            dz = float(self._pinch(data)[2] - c0[2])
            self.dz_grasp = dz
            self.events.append((t, f"grasp: pad contacts {n_pad} both={both} dz-H_G {1000*(dz-self.h_g):+.1f} mm tilt {tilt:.2f}"))
            if n_pad < self.task.GRASP_MIN_PAD_CONTACTS or not both or abs(dz - self.h_g) > GRASP_DZ_TOL:
                self.pending_fail = "grasp_failed"
            p_l = cmd_p + np.array([0.0, 0.0, self.task.LIFT_H + self.lift_jit[cyc]])
            dur = seg_duration(LIFT_S, self.task.LIFT_H, self.jit[6 * cyc + 2])
            self._move(cmd_p, cmd_R, p_l, self.Rg, dur, phase_id(PH_LIFT, cyc), self.a6)
        elif ph == PH_LIFT:
            held = self.order[cyc + 1]
            c0, c4, ax, tilt = poses[held]
            dz = float(self._pinch(data)[2] - c0[2])
            mouth_h = float(c0[2] - self.z_tab)
            self.events.append((t, f"lift: mouth_h {1000*mouth_h:.1f} mm tilt {tilt:.2f} slip {1000*(dz-self.dz_grasp):+.2f} mm"))
            if mouth_h < SLIP_MIN_MOUTH_H or tilt > TILT_MAX_DEG or abs(dz - self.dz_grasp) > SLIP_DZ_TOL:
                self.pending_fail = "grasp_slip"
            # transport: put the held cup's centroid over the stack-top cup's centroid
            top = self.stack_top_cup()
            tc0, tc4, _, _ = poses[top]
            hc0, hc4, _, _ = poses[held]
            target_xy = 0.5 * (tc0[:2] + tc4[:2]) + (self._pinch(data)[:2] - 0.5 * (hc0[:2] + hc4[:2]))
            p_t = np.array([target_xy[0], target_xy[1], cmd_p[2]])
            d = float(np.linalg.norm(p_t - cmd_p))
            dur = seg_duration(TRANSPORT_S, d, self.jit[6 * cyc + 3])
            self._move(cmd_p, cmd_R, p_t, self.Rg, dur, phase_id(PH_TRANSPORT, cyc), self.a6)
        elif ph == PH_TRANSPORT:
            self._begin_nest(t, data, poses, cmd_p, cmd_R)
        elif ph == PH_NEST:
            r = self.nest_result
            self.events.append((t, f"nest: {r}"))
            # jam = the held cup stalled above the seat WITHOUT slipping in the hand (hand blocked too);
            # a slip-stop proceeds to OPEN and the cup drops onto the seat (design: 2-7 mm observed)
            if r.get("stop") == "stall" and r.get("excess_mm", 0.0) > NEST_JAM_MM:
                self.pending_fail = "nest_jam"
            elif r.get("excess_mm", 0.0) > NEST_DROP_MAX_MM:
                self.pending_fail = "nest_jam"
            self.seg = dict(kind="open", k=0, p0=cmd_p.copy(), R0=cmd_R.copy(),
                            nramp=max(1, int(round(OPEN_S * C.FPS))), zero_run=0, finished=False)
            self.phase = phase_id(PH_OPEN, cyc)
        elif ph == PH_OPEN:
            if not self.seg.get("released"):
                self.pending_fail = "release_contact"
            p_r = cmd_p + np.array([0.0, 0.0, RETREAT_H])
            dur = seg_duration(RETREAT_S, RETREAT_H, self.jit[6 * cyc + 4])
            self._move(cmd_p, cmd_R, p_r, self.Rg, dur, phase_id(PH_RETREAT, cyc), 1.0)
        else:
            raise RuntimeError(f"bad transition from phase {self.phase}")
        self.t_phase_start[self.phase] = t

    def _begin_nest(self, t, data, poses, cmd_p, cmd_R):
        held = self.order[self.cycle + 1]
        top = self.stack_top_cup()
        hc0 = poses[held][0]
        tc0 = poses[top][0]
        pinch = self._pinch(data)
        dz0 = float(pinch[2] - hc0[2])
        target_mouth_h = float(tc0[2] - self.z_tab) + self.task.NEST_PITCH
        target_pinch_z = self.z_tab + target_mouth_h + dz0
        dist = abs(float(cmd_p[2]) - target_pinch_z)
        n = max(1, int(round(seg_duration(NEST_S, dist, 1.0, cap=NEST_SPEED_CAP) * C.FPS)))
        self.seg = dict(kind="nest", k=0, n=n, p0=cmd_p.copy(), R0=cmd_R.copy(), z1=target_pinch_z,
                        target_mouth_h=target_mouth_h, dz0=dz0, stopped=False, stop_k=None,
                        stall=0, finished=False, hold_p=None)
        self.nest_result = {}
        self.phase = phase_id(PH_NEST, self.cycle)

    def _nest_step(self, t, data, poses, cmd_p, cmd_R):
        seg = self.seg
        held = self.order[self.cycle + 1]
        c0 = poses[held][0]
        pinch = self._pinch(data)
        mouth_h = float(c0[2] - self.z_tab)
        excess = mouth_h - seg["target_mouth_h"]
        slip = float(pinch[2] - c0[2]) - seg["dz0"]
        seg["k"] += 1
        self.nest_log.append((t, seg["k"], round(1000 * excess, 2), round(1000 * slip, 2),
                              round(1000 * (float(cmd_p[2]) - pinch[2]), 2), int(data.ncon)))
        if seg["stopped"]:
            p = seg["hold_p"]
            if seg["k"] >= seg["stop_k"] + NEST_DWELL_FR:
                seg["finished"] = True
                self.nest_result = dict(stop="seat" if seg["stop_reason"] == "seat" else "slip",
                                        excess_mm=round(1000 * excess, 2), slip_mm=round(1000 * slip, 2),
                                        k=seg["k"], n=seg["n"])
        else:
            if excess <= NEST_STOP_MM / 1000.0 or abs(slip) > NEST_SLIP_MM / 1000.0:
                seg["stopped"] = True
                seg["stop_k"] = seg["k"]
                seg["stop_reason"] = "seat" if excess <= NEST_STOP_MM / 1000.0 else "slip"
                seg["hold_p"] = cmd_p.copy()
                p = seg["hold_p"]
            elif seg["k"] <= seg["n"]:
                s = minjerk(seg["k"] / seg["n"])
                p = np.array([seg["p0"][0], seg["p0"][1], seg["p0"][2] + s * (seg["z1"] - seg["p0"][2])])
            else:
                # profile finished without reaching the stop band: stall watch
                p = cmd_p
                seg["stall"] += 1
                if seg["stall"] >= int(round(0.3 * C.FPS)):
                    seg["finished"] = True
                    self.nest_result = dict(stop="stall", excess_mm=round(1000 * excess, 2),
                                            slip_mm=round(1000 * slip, 2), k=seg["k"], n=seg["n"])
        return p, seg["R0"], self.a6

    def _open_step(self, t, data, cmd_p, cmd_R):
        seg = self.seg
        seg["k"] += 1
        s = minjerk(seg["k"] / seg["nramp"])
        grip = self.a6 + s * (1.0 - self.a6)
        if "p" not in seg:
            seg["p"] = seg["p0"].copy()
            seg["recentre_mm"] = 0.0
        if seg["k"] >= seg["nramp"]:
            nhf = self._hand_flex_count(data)
            seg["zero_run"] = seg["zero_run"] + 1 if nhf == 0 else 0
            if nhf and seg["k"] >= seg["nramp"] + RECENTRE_START_FR:
                # pads are open but still kiss the held cup: the hand axis ended off the cup axis
                # (measured ~9 mm along the pad axis after the nest).  Servo the pinch xy toward the
                # held cup's axis so both pads clear the wall before RETREAT (never toward a wall:
                # the open pads sit +-42.5 mm from the pinch, the wall at r <= 34 mm).
                held = self.order[self.cycle + 1]
                c0, c4, ax, tilt = self.task.cup_poses(self.task._model, data)[held]
                off = 0.5 * (c0[:2] + c4[:2]) - cmd_p[:2]
                step = RECENTRE_GAIN * off
                n = float(np.linalg.norm(step))
                if n > RECENTRE_MAX_MM / 1000.0:
                    step *= (RECENTRE_MAX_MM / 1000.0) / n
                seg["p"] = np.array([cmd_p[0] + step[0], cmd_p[1] + step[1], seg["p0"][2]])
                seg["recentre_mm"] += 1000.0 * float(np.linalg.norm(step))
            if seg["zero_run"] >= RELEASE_ZERO_FR:
                seg["released"] = True
                seg["finished"] = True
                if seg["recentre_mm"] > 0:
                    self.events.append((t, f"release after recentring {seg['recentre_mm']:.1f} mm ({seg['k'] - seg['nramp']} fr after the ramp)"))
            elif seg["k"] >= seg["nramp"] + RELEASE_MAX_EXTRA_FR:
                seg["released"] = False
                seg["finished"] = True
                self.events.append((t, f"release gate failed: hand-flex contacts {nhf}: "
                                       + "; ".join(describe_hand_flex(self.task._model, data, self.task))))
            elif seg["k"] == seg["nramp"] + 2 and nhf:
                self.events.append((t, f"open+2: hand-flex contacts {nhf}: "
                                       + "; ".join(describe_hand_flex(self.task._model, data, self.task))))
        return seg["p"], seg["R0"], grip


# ── The task ─────────────────────────────────────────────────────────────────
@register("cups")
class CupsTask(TaskSpec):
    name = "cups"
    task_index = 1
    task_string = "stack the white paper cups together"
    seed_salt = "cups1000v4"
    max_frames = 600
    includes = ("tasks/cups/object_assets.xml", "tasks/cups/objects.xml")
    option_overrides = {"integrator": "discrete", "cone": "elliptic", "solver": "CG", "iterations": "4000"}
    settle_steps = 25
    carry_phases = frozenset([phase_id(b, c) for c in (0, 1) for b in (PH_LIFT, PH_TRANSPORT, PH_NEST)])
    # Recipe / geometry as class attributes (the module constants = the paper-cup values).  The expert and
    # the sampler read these through the task so a variant with other cups (cups_b) can override them
    # without touching this module; for `cups`/`cups_a` the values are identical, hence bit-exact.
    H_G_NOM, H_G_JIT, H_G_RANGE = H_G_NOM, H_G_JIT, H_G_RANGE
    A6_GRASP, A6_RANGE = A6_GRASP, A6_RANGE
    NEST_PITCH = NEST_PITCH
    LIFT_H = LIFT_H
    STACK_TOP_VIS_Z = STACK_TOP_VIS_Z
    HEIGHT_BANDS_MM = HEIGHT_BANDS_MM
    PAD_FORCE_MAX = PAD_FORCE_MAX
    GRASP_MIN_PAD_CONTACTS = GRASP_MIN_PAD_CONTACTS
    TILT_MAX_DEG = TILT_MAX_DEG
    RIM_R_OUT, TOP_R_OUT, CUP_H = RIM_R_OUT, TOP_R_OUT, CUP_H
    REGION_X, REGION_Y, MIN_DIST, HULL_OVERLAP_MAX = REGION_X, REGION_Y, MIN_DIST, HULL_OVERLAP_MAX

    def __init__(self):
        self._expert: Optional[CupsExpert] = None
        self._obj = None
        self._pad_geoms = None
        self._geom_class = None
        self._geom_body = None
        self._stats = self._fresh_stats()
        self._order = None
        self._settled = None
        self._model = None

    @staticmethod
    def _fresh_stats():
        return {"max_pad_force": 0.0, "max_hand_flex_contacts": 0, "max_pad_contacts": 0,
                "max_pad_stack_contacts": 0, "max_held_tilt_deg": 0.0}

    # -- scene --------------------------------------------------------------------
    def analyze(self, model, info) -> None:
        if not hasattr(info, "objects") or info.objects is None:
            info.objects = {}
        obj = info.objects
        flex_ids, vertadr, bodies = [], [], []
        for k in (1, 2, 3):
            fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, f"cup_{k}_shell")
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"cup_{k}")
            assert fid >= 0 and bid >= 0, (k, fid, bid)
            assert model.flex_vertnum[fid] == N_VERT, model.flex_vertnum[fid]
            flex_ids.append(int(fid))
            vertadr.append(int(model.flex_vertadr[fid]))
            bodies.append(int(bid))
        obj["flex_ids"] = flex_ids
        obj["flex_vertadr"] = vertadr
        obj["cup_bodies"] = bodies
        obj["ring_index"] = [list(range(32 * j, 32 * j + 32)) for j in range(5)]
        obj["base_ring_index"] = list(range(160, 192))
        obj["centre_vertex"] = 192
        obj["cup_body_z"] = float(model.body_pos[bodies[0]][2])
        table_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tabletop_collision")
        assert table_geom >= 0
        obj["table_geom"] = int(table_geom)
        # scratch forward pass at the capture pose: table height and camera poses
        d = mujoco.MjData(model)
        d.qpos[C.ARM_Q] = C.CAPTURE_QPOS_ARM
        mujoco.mj_forward(model, d)
        obj["z_tab"] = float(d.geom_xpos[table_geom][2] + model.geom_size[table_geom][2])
        cams = {}
        for cam in (C.CAM_FIXED, C.CAM_WRIST):
            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
            R_opt = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
            cams[cam] = (d.cam_xpos[cid].copy(), R_opt.copy())
        obj["cam_pose0"] = cams
        # geom class table
        gc = np.zeros(model.ngeom, dtype=np.int8)
        for g in info.arm_geoms:
            gc[g] = CLS_A
        for g in info.hand_geoms:
            gc[g] = CLS_H
        for g in info.pad_geoms:
            gc[g] = CLS_P
        gc[table_geom] = CLS_T
        self._geom_class = gc
        self._geom_body = np.asarray(model.geom_bodyid, dtype=np.int64)
        self._model = model
        obj["geom_class"] = gc
        jl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rq_left_driver_joint")
        obj["left_driver_qadr"] = int(model.jnt_qposadr[jl])
        # first dof of the cup objects = the lowest dof address among the flex vertex bodies (14 in V4)
        obj["flex_dof_start"] = int(min(model.body_dofadr[model.flex_vertbodyid[model.flex_vertadr[f]]]
                                        for f in flex_ids))
        obj["pad_bodies"] = sorted({int(model.geom_bodyid[g]) for g in info.pad_geoms})
        self._obj = obj
        self._pad_geoms = np.array(sorted(info.pad_geoms), dtype=np.int64)

    # -- cup state / contact accessors (a variant with another cup construction overrides these) ----
    def cup_poses(self, model, data) -> list:
        """[(mouth centre, top centre, unit axis, tilt deg)] per cup, in layout index order."""
        return [cup_pose(cup_vertices(model, data, k)) for k in self._obj["flex_ids"]]

    def hand_cup_contacts(self, data) -> int:
        """Number of contacts between any hand geom (pads included) and any cup."""
        n = data.ncon
        if n == 0:
            return 0
        g = data.contact.geom[:n]
        f = data.contact.flex[:n]
        gc = self._geom_class
        c0 = np.where(g[:, 0] >= 0, gc[np.clip(g[:, 0], 0, None)], CLS_F)
        c1 = np.where(g[:, 1] >= 0, gc[np.clip(g[:, 1], 0, None)], CLS_F)
        hand0 = (c0 == CLS_H) | (c0 == CLS_P)
        hand1 = (c1 == CLS_H) | (c1 == CLS_P)
        return int(np.count_nonzero((hand0 & (f[:, 1] >= 0)) | (hand1 & (f[:, 0] >= 0))))

    def pad_contacts_on(self, data, cup_idx):
        """(n contacts pad<->cup cup_idx, both pads touching?)"""
        n = data.ncon
        if n == 0:
            return 0, False
        flex_id = int(self._obj["flex_ids"][cup_idx])
        g = data.contact.geom[:n]
        f = data.contact.flex[:n]
        gside = np.where(g[:, 0] >= 0, g[:, 0], g[:, 1])
        fside = np.where(f[:, 0] >= 0, f[:, 0], f[:, 1])
        m = np.isin(gside, self._pad_geoms) & (fside == flex_id)
        bodies = self._geom_body[gside[m]] if m.any() else np.array([], dtype=np.int64)
        return int(m.sum()), len(np.unique(bodies)) >= 2

    def cup_sample_points(self, x, y, z_tab, yaw=0.0):
        return _cup_sample_points(x, y, z_tab, yaw)

    def stack_top_points(self, x, y, z_tab):
        return _stack_top_points(x, y, z_tab)

    def _cup_bounds(self):
        """Per-cup sampling boxes (xlo, xhi, ylo, yhi), each an array (3,) in layout index order, or None for the
        common REGION_X x REGION_Y box of every cup (V4)."""
        return None

    def _choose_order(self, xs, ys, cs):
        """(base index, stacking order): base = largest y (nearest the robot), then by distance."""
        base = int(np.argmax(ys))
        others = [i for i in range(3) if i != base]
        others.sort(key=lambda i: np.linalg.norm(cs[i] - cs[base]))
        return base, [base] + others

    # -- layout -------------------------------------------------------------------
    def sample_layout(self, rng, model, data, info, solver) -> Optional[dict]:
        obj = info.objects
        z_tab = obj["z_tab"]
        cams = [(cam, *obj["cam_pose0"][cam], C.K_NATIVE[cam]) for cam in (C.CAM_FIXED, C.CAM_WRIST)]
        rej = dict(dist=0, vis=0, mask=0, hull=0, stacktop=0, ik=0)
        tries = 0
        t0 = time.time()
        bounds = self._cup_bounds()
        while tries < MAX_SAMPLE_TRIES:
            tries += 1
            if bounds is None:
                xs = rng.uniform(*self.REGION_X, size=3)
                ys = rng.uniform(*self.REGION_Y, size=3)
            else:   # per-cup boxes in layout index order (cups_c confines the base cup to the band nearest the robot)
                xs = rng.uniform(bounds[0], bounds[1])
                ys = rng.uniform(bounds[2], bounds[3])
            yaws = rng.uniform(0.0, 2 * np.pi, size=3)
            cs = np.stack([xs, ys], 1)
            dmin = min(np.linalg.norm(cs[a] - cs[b]) for a, b in ((0, 1), (0, 2), (1, 2)))
            if dmin < self.MIN_DIST:
                rej["dist"] += 1
                continue
            pts = [self.cup_sample_points(xs[i], ys[i], z_tab, yaws[i]) for i in range(3)]
            ok = True
            for cam, cpos, cR, K in cams:
                if not all(L.visible_in_square(p, cpos, cR, K) for p in pts):
                    ok = False
                    break
            if not ok:
                rej["vis"] += 1
                continue
            masks = getattr(info, "hand_masks", None) or {}
            if masks:
                for cam, cpos, cR, K in cams:
                    if cam in masks and any(L.occluded_by_hand(p, cpos, cR, K, masks[cam]) for p in pts):
                        ok = False
                        break
                if not ok:
                    rej["mask"] += 1
                    continue
            worst = 0.0
            for cam, cpos, cR, K in cams:
                for a, b in ((0, 1), (0, 2), (1, 2)):
                    worst = max(worst, _hull_overlap_ratio(pts[a], pts[b], cpos, cR, K))
                    if worst > self.HULL_OVERLAP_MAX:
                        break
                if worst > self.HULL_OVERLAP_MAX:
                    break
            if worst > self.HULL_OVERLAP_MAX:
                rej["hull"] += 1
                continue
            base, order = self._choose_order(xs, ys, cs)
            st = self.stack_top_points(xs[base], ys[base], z_tab)
            if not all(L.visible_in_square(st, cpos, cR, K) for cam, cpos, cR, K in cams):
                rej["stacktop"] += 1
                continue
            others = list(order[1:])
            # IK pre-check: approach, grasp, lift for each picked cup; both nest poses over the base
            Rg = np.asarray(info.pinch_R0)
            q = C.CAPTURE_QPOS_ARM
            ik_ok = True
            targets = []
            for i in others:
                targets += [np.array([xs[i], ys[i], z_tab + self.H_G_NOM + APPROACH_H]),
                            np.array([xs[i], ys[i], z_tab + self.H_G_NOM]),
                            np.array([xs[i], ys[i], z_tab + self.H_G_NOM + self.LIFT_H])]
            targets += [np.array([xs[base], ys[base], z_tab + self.H_G_NOM + self.LIFT_H]),
                        np.array([xs[base], ys[base], z_tab + self.H_G_NOM + self.NEST_PITCH]),
                        np.array([xs[base], ys[base], z_tab + self.H_G_NOM + 2 * self.NEST_PITCH])]
            for tp in targets:
                q, conv, _, _ = solver.solve(tp, Rg, q)
                if not conv:
                    ik_ok = False
                    break
            if not ik_ok:
                rej["ik"] += 1
                continue
            body_z = obj["cup_body_z"]
            layout = {
                "cups": [[float(xs[i]), float(ys[i]), float(yaws[i])] for i in range(3)],
                "base_idx": base,
                "order": [int(v) for v in order],
                "body_pos": [[float(xs[i]), float(ys[i]), float(body_z)] for i in range(3)],
                "body_quat": [[float(v) for v in R.from_euler("z", yaws[i]).as_quat(scalar_first=True)]
                              for i in range(3)],
                "sampler": {"tries": tries, "reject": rej, "hull_overlap_max": round(float(worst), 4),
                            "min_dist": round(float(dmin), 4), "seconds": round(time.time() - t0, 3)},
            }
            return layout
        return None

    def apply_layout(self, model, data, info, layout: dict, model_only: bool = False) -> None:
        bodies = info.objects["cup_bodies"]
        for i, b in enumerate(bodies):
            model.body_pos[b] = np.asarray(layout["body_pos"][i], dtype=float)
            model.body_quat[b] = np.asarray(layout["body_quat"][i], dtype=float)
        if not model_only:
            # flex vertex slide joints stay at their rest value (0); nothing to write into qpos
            pass

    def settled_layout(self, model, data, info, layout: dict) -> dict:
        obj = info.objects
        mouth, top, tilt = [], [], []
        for c0, c4, ax, tl in self.cup_poses(model, data):
            mouth.append([float(v) for v in c0])
            top.append([float(v) for v in c4])
            tilt.append(float(tl))
        settled = {"mouth": mouth, "top": top, "tilt_deg": tilt, "z_tab": float(obj["z_tab"]),
                   "order": [int(v) for v in layout["order"]], "base_idx": int(layout["base_idx"]),
                   "max_flex_qvel": float(np.max(np.abs(data.qvel[obj["flex_dof_start"]:])))}
        self._settled = settled
        return settled

    # -- expert -------------------------------------------------------------------
    def make_expert(self, rng, model, data, info, settled: dict, cycles=(0, 1)) -> CupsExpert:
        self._order = [int(v) for v in settled["order"]]
        self._settled = settled
        self._stats = self._fresh_stats()
        self._expert = CupsExpert(rng, model, info, settled, self, cycles=cycles)
        return self._expert

    # -- contact rules --------------------------------------------------------------
    def _held_for_phase(self, phase: int) -> Optional[int]:
        b, c = phase_base(phase), phase_cycle(phase)
        if PH_APPROACH <= b <= PH_OPEN and self._order is not None:
            return self._order[c + 1]
        return None

    def _pad_allowed_flex(self, phase: int) -> np.ndarray:
        """Flex ids the pads may touch in this phase: the held cup, plus (NEST/OPEN only) the cups
        already in the stack, which the held cup is being lowered over."""
        b, c = phase_base(phase), phase_cycle(phase)
        held = self._held_for_phase(phase)
        if held is None or self._order is None:
            return np.array([], dtype=np.int64)
        ids = [held]
        if b in (PH_NEST, PH_OPEN):
            ids += list(self._order[:c + 1])
        return np.array(ids, dtype=np.int64)

    def _allowed_ff_pairs(self, phase: int) -> set:
        b, c = phase_base(phase), phase_cycle(phase)
        o = self._order
        pairs = set()
        if o is None:
            return pairs
        for i in range(min(c, 2)):                      # pairs nested in earlier cycles
            pairs.add((min(o[i], o[i + 1]), max(o[i], o[i + 1])))
        if b >= PH_NEST and c + 1 < 3:                  # the pair being nested in this cycle
            pairs.add((min(o[c], o[c + 1]), max(o[c], o[c + 1])))
        if b == PH_HOLD:
            for i in range(2):
                pairs.add((min(o[i], o[i + 1]), max(o[i], o[i + 1])))
        return pairs

    def contact_check(self, model, data, info, phase: int, t: int,
                      force_fn: Callable[[int], float]) -> ContactVerdict:
        n = data.ncon
        st = self._stats
        if n == 0:
            return ContactVerdict(None, st)
        g = data.contact.geom[:n]
        f = data.contact.flex[:n]
        gc = self._geom_class
        c0 = np.where(g[:, 0] >= 0, gc[np.clip(g[:, 0], 0, None)], CLS_F)
        c1 = np.where(g[:, 1] >= 0, gc[np.clip(g[:, 1], 0, None)], CLS_F)
        if np.any(c0 == CLS_A) or np.any(c1 == CLS_A):
            return ContactVerdict("arm_contact", st)
        hand0 = (c0 == CLS_H) | (c0 == CLS_P)
        hand1 = (c1 == CLS_H) | (c1 == CLS_P)
        stat0 = (c0 == CLS_W) | (c0 == CLS_T)
        stat1 = (c1 == CLS_W) | (c1 == CLS_T)
        if np.any((hand0 & stat1) | (hand1 & stat0)):
            return ContactVerdict("hand_static", st)
        isf0, isf1 = f[:, 0] >= 0, f[:, 1] >= 0
        hf = (hand0 & isf1) | (hand1 & isf0)
        nhf = int(np.count_nonzero(hf))
        st["max_hand_flex_contacts"] = max(st["max_hand_flex_contacts"], nhf)
        held = self._held_for_phase(phase)
        if nhf:
            flexid = np.where(isf1, f[:, 1], f[:, 0])
            handcls = np.where(hand0, c0, c1)
            if held is None:
                return ContactVerdict("hand_other_cup", st)
            # Pads may touch the already-stacked cups THROUGH the held cup's wall during NEST/OPEN:
            # the stack-top rim passes the pad's lower edge inside the dented held wall (shells are
            # 0.75 mm thin, contacts soft).  Force-capped like the held-cup pad contacts.  Any
            # non-pad hand geom on any other cup, and pads on a not-yet-stacked cup, stay fatal.
            pad_ok = self._pad_allowed_flex(phase)
            if np.any(hf & (handcls == CLS_H) & (flexid != held)):
                return ContactVerdict("hand_other_cup", st)
            if np.any(hf & (handcls == CLS_P) & ~np.isin(flexid, pad_ok)):
                return ContactVerdict("hand_other_cup", st)
            if np.any(hf & (flexid == held) & (handcls == CLS_H)):
                return ContactVerdict("finger_link_contact", st)
            idx = np.nonzero(hf & (handcls == CLS_P) & np.isin(flexid, pad_ok))[0]
            st["max_pad_contacts"] = max(st["max_pad_contacts"], int(np.count_nonzero(flexid[idx] == held)))
            st["max_pad_stack_contacts"] = max(st["max_pad_stack_contacts"], int(np.count_nonzero(flexid[idx] != held)))
            if len(idx):
                fmax = 0.0
                for i in idx:
                    fmax = max(fmax, abs(float(force_fn(int(i)))))
                st["max_pad_force"] = max(st["max_pad_force"], fmax)
                if fmax > self.PAD_FORCE_MAX:
                    return ContactVerdict("pad_force", st)
        ff = isf0 & isf1
        if np.any(ff):
            a = np.minimum(f[ff, 0], f[ff, 1])
            b = np.maximum(f[ff, 0], f[ff, 1])
            pairs = set(zip(a.tolist(), b.tolist()))
            allowed = self._allowed_ff_pairs(phase)
            if not pairs.issubset(allowed):
                return ContactVerdict("early_cup_contact", st)
        return ContactVerdict(None, st)

    # -- per-frame rules --------------------------------------------------------------
    def frame_rule(self, model, data, info, phase: int, t: int) -> Optional[str]:
        ex = self._expert
        if ex is not None and ex.pending_fail is not None:
            return ex.pending_fail
        b, c = phase_base(phase), phase_cycle(phase)
        poses = self.cup_poses(model, data)
        held = self._held_for_phase(phase)
        if held is not None and b in (PH_TRANSPORT, PH_NEST):
            tilt = poses[held][3]
            self._stats["max_held_tilt_deg"] = max(self._stats["max_held_tilt_deg"], tilt)
            if tilt > self.TILT_MAX_DEG:
                return "cup_tilt"
        if self._settled is not None and self._order is not None:
            ref = np.asarray(self._settled["mouth"])
            # cups whose turn has not come yet: order[c+2:] (never the base, never the cup of this
            # cycle - held, being released or just nested - and never an already stacked cup)
            for i in range(c + 2, 3):
                k = self._order[i]
                if np.linalg.norm(poses[k][0][:2] - ref[k][:2]) > DISTURB_MM / 1000.0:
                    return "cup_disturbed"
        return None

    # -- success --------------------------------------------------------------------
    def success(self, model, data, info, trace: dict, settled: dict) -> Optional[str]:
        obj = info.objects
        order = [int(v) for v in settled["order"]]
        z_tab = float(settled["z_tab"])
        poses, Vs = [], []
        for k in obj["flex_ids"]:
            V = cup_vertices(model, data, k)
            Vs.append(V)
            poses.append(cup_pose(V))
        base = order[0]
        bxy = poses[base][0][:2]
        heights = []
        for rank, k in enumerate(order):
            c0, c4, ax, tilt = poses[k]
            if np.linalg.norm(c0[:2] - bxy) > SUCCESS_XY_MM / 1000.0:
                return "final_xy"
            h = 1000.0 * (c0[2] - z_tab)
            heights.append(h)
            lo, hi = self.HEIGHT_BANDS_MM[rank]
            if not (lo <= h <= hi):
                return f"final_height_{rank}"
            if tilt > AXIS_TILT_MAX_DEG:
                return "final_tilt"
            if ring_radius_dev(Vs[k], ax) > RING_DEV_MAX:
                return "crushed"
        if float(np.max(np.abs(data.qvel[obj["flex_dof_start"]:]))) > FLEX_QVEL_MAX:
            return "settle_vel"
        n_win = int(round(SUCCESS_WINDOW_S * C.FPS))
        series = _extra_series(trace, ["mouth_x", "mouth_y", "mouth_h", "top_x", "top_y", "top_z"])
        if series is not None:
            drift = 0.0
            for k in range(3):
                for pref in ("mouth", "top"):
                    arr = np.stack([series[f"{pref}_x"][:, k], series[f"{pref}_y"][:, k],
                                    series[f"{pref}_h" if pref == "mouth" else "top_z"][:, k]], 1)
                    win = arr[-n_win:]
                    drift = max(drift, float(np.max(np.linalg.norm(win - win[-1], axis=1))))
            if drift > DRIFT_MAX_MM / 1000.0:
                return "settle_drift"
        else:
            return "no_extras_for_drift"
        if data.qpos[obj["left_driver_qadr"]] > DRIVER_OPEN_Q:
            return "gripper_not_open"
        stack_top_z = max(poses[k][1][2] for k in order)
        if float(data.site_xpos[info.pinch_site][2]) < stack_top_z + RETREAT_CLEAR:
            return "no_retreat"
        if self.hand_cup_contacts(data) > 0:
            return "hand_still_touching"
        return None

    # -- rendering ------------------------------------------------------------------
    def seg_targets(self, model, data, info, layout: dict) -> list:
        out = []
        for i, k in enumerate(info.objects["flex_ids"]):
            out.append(SegTarget(label=f"cup_{i + 1}", kind="flex", obj_id=int(k),
                                 points_w=cup_vertices(model, data, k).copy(),
                                 min_ratio=C.SEG_VIS_RATIO, margin_px=C.SEG_MARGIN_512))
        return out

    def record_extra(self, model, data, info) -> dict:
        obj = info.objects
        out = {}
        z_tab = obj["z_tab"]
        for i, (c0, c4, ax, tilt) in enumerate(self.cup_poses(model, data)):
            out[f"mouth_x_{i}"] = float(c0[0])
            out[f"mouth_y_{i}"] = float(c0[1])
            out[f"mouth_h_{i}"] = float(c0[2] - z_tab)
            out[f"top_x_{i}"] = float(c4[0])
            out[f"top_y_{i}"] = float(c4[1])
            out[f"top_z_{i}"] = float(c4[2])
            out[f"tilt_{i}"] = float(tilt)
        ex = self._expert
        out["held_tilt"] = float(ex.held_tilt) if ex is not None else 0.0
        out["cmd_grip"] = float(ex.last_grip) if ex is not None else 1.0
        out["pad_force"] = float(self._stats.get("max_pad_force", 0.0))
        out["held"] = float(ex.held if (ex is not None and ex.held is not None) else -1)
        return out

    def caption(self, layout: dict, settled: dict, n_frames: int) -> str:
        cs = np.asarray(layout["cups"])[:, :2]
        spread = max(np.linalg.norm(cs[a] - cs[b]) for a, b in ((0, 1), (0, 2), (1, 2)))
        return (f"cups | {n_frames} frames | base cup_{layout['base_idx'] + 1} | "
                f"order {[i + 1 for i in layout['order']]} | spread {1000 * spread:.0f} mm")

    def overlay(self, t: int, trace: dict) -> str:
        ph = int(trace["phase"][t])
        b, c = phase_base(ph), phase_cycle(ph)
        grip = None
        if "action" in trace:
            grip = float(trace["action"][min(t, len(trace["action"]) - 1)][6])
        held = _extra_at(trace, "held", t)
        pf = _extra_at(trace, "pad_force", t)
        s = f"cups | {PHASE_NAMES[b]} | cycle {min(c + 1, 2)}/2"
        if held is not None and held >= 0:
            s += f" | held cup_{int(held) + 1}"
        if grip is not None:
            s += f" | grip {grip:.2f} ({gap_mm(grip):.0f} mm)"
        if pf is not None:
            s += f" | pad {pf:.1f} N"
        return s

    def meta(self) -> dict:
        return {
            "task": self.name,
            "task_string": self.task_string,
            "stacking_rule": "base = cup with the largest y (nearest the robot); then the remaining two "
                             "in order of increasing distance from the base",
            "grasp": {"pinch_height_above_table_m": [H_G_RANGE[0], H_G_RANGE[1]], "nominal_m": H_G_NOM,
                      "commanded_open_fraction": A6_GRASP, "pad_gap_mm_at_a6": round(gap_mm(A6_GRASP), 1),
                      "true_squeeze_per_side_mm": round(0.5 * (65.8 - gap_mm(A6_GRASP)), 2),
                      "tool_yaw_deg": [-5.0, 5.0]},
            "gripper": {"semantics": "continuous commanded open fraction, 1 = open, 0 = closed; ctrl = 255*(1-a6)",
                        "gap_table_ctrl": GAP_TABLE_CTRL.tolist(), "gap_table_mm": GAP_TABLE_MM.tolist()},
            "region": {"x": list(REGION_X), "y": list(REGION_Y), "min_center_dist_m": MIN_DIST,
                       "hull_overlap_max": HULL_OVERLAP_MAX, "yaw": "U(0, 2pi)"},
            "physics": dict(self.option_overrides, timestep=C.SIM_DT),
            "nest_pitch_m": NEST_PITCH,
            "max_frames": self.max_frames,
        }


# ── trace helpers (robust to how the core stores per-frame extras) ───────────
def _extra_series(trace: dict, names):
    """Return {name: (N,3) array} for per-cup extras or None if the trace has none."""
    out = {}
    for nm in names:
        cols = []
        for k in range(3):
            key = f"{nm}_{k}"
            arr = None
            if "extras" in trace and isinstance(trace["extras"], dict) and key in trace["extras"]:
                arr = np.asarray(trace["extras"][key], dtype=float)
            elif f"extra_{key}" in trace:
                arr = np.asarray(trace[f"extra_{key}"], dtype=float)
            elif key in trace:
                arr = np.asarray(trace[key], dtype=float)
            if arr is None:
                return None
            cols.append(arr)
        out[nm] = np.stack(cols, 1)
    return out


def _extra_at(trace: dict, key: str, t: int):
    for cand in (("extras", key), (f"extra_{key}",), (key,)):
        d = trace
        ok = True
        for c in cand:
            if isinstance(d, dict) and c in d:
                d = d[c]
            else:
                ok = False
                break
        if ok:
            try:
                return float(np.asarray(d)[min(t, len(d) - 1)])
            except Exception:
                return None
    return None
