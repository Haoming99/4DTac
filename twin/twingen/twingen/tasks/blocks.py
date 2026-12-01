"""StackBlock1000_V4 regression port (task 'blocks').

A float-for-float port of stackgen's layout sampler, min-jerk expert stream,
contact/frame/success rules and seg targets, with the seed string fixed to
stackgen's exact f"stackblock1000v4:{20261029}:{k}" and `stackgen_exact = True`
(the simulate loop takes the open-loop delta from the stream in float64, as
stackgen/simulate.py did).  Gate CP1 compares its traces for k = 0, 1, 2 with
the reference block-stacking traces (episodes 0-2).

Deliberate stackgen parities:
  * the hand-occlusion mask is NOT applied (stackgen's mask file was all zeros,
    so applying the fixed mask would change the accepted-layout sequence);
  * the no-op cube_force rule (cfrc_ext is never populated) is dropped.
"""
from __future__ import annotations

from typing import Optional

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from .. import constants as C
from .. import layout as L
from ..expert import StreamExpert, _seg_duration, segments_to_stream
from ..filters import FilterViolation, geom_lookup
from .base import ContactVerdict, SegTarget, TaskSpec, register

# ── stackgen constants (blocks-specific) ─────────────────────────────────────
TASK_STRING = "pick up the small cube and place it on the big cube"
STACKGEN_BASE_SEED = 20261029
SMALL_Q = slice(14, 21)  # free joint: 3 pos + 4 quat
BIG_Q = slice(21, 28)
SMALL_EDGE = 0.04826
BIG_EDGE = 0.08636
SMALL_REST_Z = -0.163214   # center z resting on table
BIG_REST_Z = -0.144164
STACKED_SMALL_Z = -0.077354  # settled small-on-big center z (validate_blocks)
LAYOUT_X_RANGE = (-0.712, 0.712)
LAYOUT_Y_RANGE = (-0.773, -0.150)
MIN_CENTER_DIST = 0.105
GRASP_Z_OFFSET = 0.005     # pinch above cube center at grasp
PLACE_DROP = 0.003         # release height above the settled stack position
MAX_FRAMES = 400
TILT_MAX_DEG = 15.0        # hand tilt from vertical, grasp -> release
PAD_FORCE_MAX = 150.0      # N per pad<->small-cube contact normal
SUCCESS_XY_TOL = 0.02
SUCCESS_Z_TOL = 0.003
SUCCESS_VEL_TOL = 0.005    # m/s
SUCCESS_DRIFT_TOL = 0.002  # m over the 3 s window
BIG_MOVE_TOL = 0.03
RETREAT_CLEAR = 0.04       # pinch at least this far above the small cube top

# phase ids recorded per frame (contact rules key off these)
PH_SETTLE, PH_APPROACH, PH_DESCEND, PH_CLOSE, PH_LIFT = 0, 1, 2, 3, 4
PH_TRANSPORT, PH_PLACE, PH_OPEN, PH_RETREAT, PH_HOLD = 5, 6, 7, 8, 9
PHASE_NAMES = ["SETTLE", "APPROACH", "DESCEND", "CLOSE", "LIFT",
               "TRANSPORT", "PLACE", "OPEN", "RETREAT", "HOLD"]

# geom classes for the vectorised contact rules
_W, _A, _H, _S, _B = 0, 1, 2, 3, 4


def _grasp_yaw(cube_yaw, info):
    """World yaw to add so the closing axis is perpendicular to a cube face pair."""
    rel = cube_yaw - info.pad_axis_az
    psi = (rel + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return float(psi)


def _grasp_targets(sx, sy, syaw, bx, by, info):
    """The three IK target poses the expert will need (pre-grasp, grasp, place)."""
    psi = _grasp_yaw(syaw, info)
    Rg = R.from_euler("z", psi).as_matrix() @ info.pinch_R0
    gz = SMALL_REST_Z + GRASP_Z_OFFSET
    pz = STACKED_SMALL_Z + PLACE_DROP + GRASP_Z_OFFSET
    return [
        (np.array([sx, sy, gz + C.APPROACH_HEIGHT]), Rg),
        (np.array([sx, sy, gz]), Rg),
        (np.array([bx, by, pz]), Rg),
    ], psi


def build_stream(start_pos, start_R, small_pos, small_yaw, big_pos, grasp_yaw, rng, info):
    """stackgen.expert.build_stream, verbatim (same rng draw order)."""
    jit = lambda: rng.uniform(0.85, 1.15)
    jxy = lambda: rng.uniform(-0.003, 0.003, size=2)
    pause = lambda: rng.uniform(0.0, 0.2)

    psi = grasp_yaw + np.deg2rad(rng.uniform(-5, 5))
    Rg = R.from_euler("z", psi).as_matrix() @ info.pinch_R0

    gz = small_pos[2] + GRASP_Z_OFFSET
    big_top = big_pos[2] + BIG_EDGE / 2
    place_z = big_top + SMALL_EDGE / 2 + PLACE_DROP + GRASP_Z_OFFSET
    gxy = small_pos[:2] + jxy()
    pxy = big_pos[:2] + jxy()

    p_app = np.array([*gxy, gz + C.APPROACH_HEIGHT])
    p_grasp = np.array([*gxy, gz])
    p_lift = np.array([*gxy, gz + C.LIFT_HEIGHT + rng.uniform(-0.01, 0.01)])
    p_trans = np.array([*pxy, place_z + C.APPROACH_HEIGHT])
    p_place = np.array([*pxy, place_z])
    p_ret = np.array([*pxy, place_z + C.RETREAT_HEIGHT])

    segs = []  # (duration_s, end_pos, end_R, grip_closed, phase)

    def add(nominal, p_from, p_to, R_to, grip, phase, hold=False):
        d = 0.0 if hold else float(np.linalg.norm(p_to - p_from))
        segs.append((_seg_duration(nominal, d, jit() if not hold else 1.0), p_to, R_to, grip, phase))

    p0, R0 = np.asarray(start_pos, float), start_R
    add(C.SETTLE_HOLD_S, p0, p0, R0, False, PH_SETTLE, hold=True)
    add(2.5 + pause(), p0, p_app, Rg, False, PH_APPROACH)
    add(1.0 + pause(), p_app, p_grasp, Rg, False, PH_DESCEND)
    add(C.CLOSE_HOLD_S, p_grasp, p_grasp, Rg, True, PH_CLOSE, hold=True)
    add(1.0, p_grasp, p_lift, Rg, True, PH_LIFT)
    add(2.5 + pause(), p_lift, p_trans, Rg, True, PH_TRANSPORT)
    add(1.0 + pause(), p_trans, p_place, Rg, True, PH_PLACE)
    add(C.OPEN_HOLD_S, p_place, p_place, Rg, False, PH_OPEN, hold=True)
    add(1.0, p_place, p_ret, Rg, False, PH_RETREAT)
    add(C.SUCCESS_HOLD_S, p_ret, p_ret, Rg, False, PH_HOLD, hold=True)

    stream = segments_to_stream(segs, p0, R0, False, PH_SETTLE)
    stream["grip"] = stream["grip"].astype(bool)
    return stream


@register("blocks")
class BlocksTask(TaskSpec):
    name = "blocks"
    task_index = 0
    task_string = TASK_STRING
    seed_salt = "stackblock1000v4"
    max_frames = MAX_FRAMES
    includes = ("tasks/blocks/object_assets.xml", "tasks/blocks/objects.xml")
    option_overrides: dict = {}
    settle_steps = 150
    carry_phases = frozenset({PH_LIFT, PH_TRANSPORT, PH_PLACE})
    stackgen_exact = True      # simulate takes the open-loop delta from the stream (float64)

    def seed_string(self, k: int, base_seed: int) -> str:
        # stackgen/simulate.py attempt_seed, exactly (base_seed is ignored on purpose)
        return f"stackblock1000v4:{STACKGEN_BASE_SEED}:{k}"

    # ---- scene -----------------------------------------------------------
    def analyze(self, model, info) -> None:
        sg = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "small_cube_1_collision")
        bg = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "big_cube_collision")
        assert sg >= 0 and bg >= 0
        o = info.objects
        o["small_geom"], o["big_geom"] = int(sg), int(bg)
        o["small_body"], o["big_body"] = int(model.geom_bodyid[sg]), int(model.geom_bodyid[bg])
        o["small_q"], o["big_q"] = (SMALL_Q.start, SMALL_Q.stop), (BIG_Q.start, BIG_Q.stop)
        assert model.nq == 28
        cls = np.zeros(model.ngeom + 1, dtype=np.int8)      # W
        cls[list(info.arm_geoms)] = _A
        cls[list(info.hand_geoms)] = _H
        cls[sg] = _S
        cls[bg] = _B
        o["cls"] = cls
        o["is_pad"] = geom_lookup(model, info.pad_geoms)

    # ---- layout ----------------------------------------------------------
    def sample_layout(self, rng, model, data, info, solver) -> Optional[dict]:
        """stackgen.layout.sample_layout, same rng draw order (hand mask not applied)."""
        cams = L.dataset_cams(info)
        tries = 0
        while tries < C.MAX_SAMPLE_TRIES:
            tries += 1
            sx, bx = rng.uniform(*LAYOUT_X_RANGE, size=2)
            sy, by = rng.uniform(*LAYOUT_Y_RANGE, size=2)
            syaw, byaw = rng.uniform(0, 2 * np.pi, size=2)
            if np.hypot(sx - bx, sy - by) < MIN_CENTER_DIST:
                continue
            rs = np.hypot(sx, sy)
            rb = np.hypot(bx, by)
            if not (C.REACH_R_RANGE[0] <= rs <= C.REACH_R_RANGE[1]
                    and C.REACH_R_RANGE[0] <= rb <= C.REACH_R_RANGE[1]):
                continue
            ok = True
            for cam, cpos, cR, K in cams:
                sc = L.cube_corners(sx, sy, syaw, SMALL_EDGE, SMALL_REST_Z)
                bc = L.cube_corners(bx, by, byaw, BIG_EDGE, BIG_REST_Z)
                if not (L.visible_in_square(sc, cpos, cR, K) and L.visible_in_square(bc, cpos, cR, K)):
                    ok = False
                    break
                if L._hulls_overlap(sc, bc, cpos, cR, K):
                    ok = False
                    break
            if not ok:
                continue
            targets, psi = _grasp_targets(sx, sy, syaw, bx, by, info)
            q = C.CAPTURE_QPOS_ARM
            ik_ok = True
            for tp, tR in targets:
                q, conv, _, _ = solver.solve(tp, tR, q)
                if not conv:
                    ik_ok = False
                    break
            if not ik_ok:
                continue
            return {"small": [float(sx), float(sy), float(syaw)],
                    "big": [float(bx), float(by), float(byaw)],
                    "tries": int(tries), "grasp_yaw": float(psi)}
        return None

    def apply_layout(self, model, data, info, layout, model_only: bool = False) -> None:
        if model_only:
            return  # cubes live in qpos; nothing in the model changes
        sx, sy, syaw = layout["small"]
        bx, by, byaw = layout["big"]
        data.qpos[SMALL_Q][:3] = [sx, sy, C.TABLETOP_Z + SMALL_EDGE / 2 + 0.0005]
        data.qpos[SMALL_Q][3:] = R.from_euler("z", syaw).as_quat(scalar_first=True)
        data.qpos[BIG_Q][:3] = [bx, by, C.TABLETOP_Z + BIG_EDGE / 2 + 0.0005]
        data.qpos[BIG_Q][3:] = R.from_euler("z", byaw).as_quat(scalar_first=True)

    def settled_layout(self, model, data, info, layout) -> dict:
        sp = data.qpos[SMALL_Q][:3].copy()
        sq = data.qpos[SMALL_Q][3:].copy()
        bp = data.qpos[BIG_Q][:3].copy()
        bq = data.qpos[BIG_Q][3:].copy()
        syaw = R.from_quat(sq, scalar_first=True).as_euler("zyx")[0]
        byaw = R.from_quat(bq, scalar_first=True).as_euler("zyx")[0]
        return {"small_pos": sp.tolist(), "small_yaw": float(syaw),
                "big_pos": bp.tolist(), "big_yaw": float(byaw)}

    # ---- expert ----------------------------------------------------------
    def make_expert(self, rng, model, data, info, settled):
        p0 = data.site_xpos[info.pinch_site].copy()
        R0 = data.site_xmat[info.pinch_site].reshape(3, 3).copy()
        sp = np.asarray(settled["small_pos"], dtype=np.float64)
        bp = np.asarray(settled["big_pos"], dtype=np.float64)
        stream = build_stream(p0, R0, sp, settled["small_yaw"], bp,
                              _grasp_yaw(settled["small_yaw"], info), rng, info)
        if len(stream["pos"]) > self.max_frames:
            raise FilterViolation("too_long")
        return StreamExpert(stream, grip_is_closed_bool=True)

    # ---- checks ------------------------------------------------------------
    def contact_check(self, model, data, info, phase, t, force_fn) -> ContactVerdict:
        ncon = int(data.ncon)
        if ncon == 0:
            return ContactVerdict()
        o = info.objects
        g = data.contact.geom[:ncon]
        c = o["cls"][g]                                   # (ncon, 2)
        hasH = (c == _H).any(axis=1)
        hasW = (c == _W).any(axis=1)
        hasS = (c == _S).any(axis=1)
        hasB = (c == _B).any(axis=1)
        if np.any(hasH & hasW):
            return ContactVerdict(fail="hand_static")
        if np.any(hasH & hasB):
            return ContactVerdict(fail="hand_big_cube")
        if phase < PH_PLACE and np.any(hasS & hasB):
            return ContactVerdict(fail="early_stack_contact")
        stats = {}
        pad_small = hasH & hasS & o["is_pad"][g].any(axis=1)
        if np.any(pad_small):
            fmax = 0.0
            for i in np.nonzero(pad_small)[0]:
                f = force_fn(int(i))
                fmax = max(fmax, f)
                if f > PAD_FORCE_MAX:
                    return ContactVerdict(fail="pad_force", stats={"max_pad_force": fmax})
            stats["max_pad_force"] = fmax
        return ContactVerdict(stats=stats)

    def frame_rule(self, model, data, info, phase, t) -> Optional[str]:
        if PH_LIFT <= phase <= PH_PLACE:
            Rz = data.site_xmat[info.pinch_site].reshape(3, 3)[:, 2]
            tilt = float(np.degrees(np.arccos(np.clip(-Rz[2], -1, 1))))
            if tilt > TILT_MAX_DEG:
                return "hand_tilt"
        return None

    def record_extra(self, model, data, info) -> dict:
        Rz = data.site_xmat[info.pinch_site].reshape(3, 3)[:, 2]
        return {"small_linvel": data.qvel[14:17].copy(),
                "tilt_deg": float(np.degrees(np.arccos(np.clip(-Rz[2], -1, 1))))}

    def success(self, model, data, info, trace, settled) -> Optional[str]:
        """stackgen.filters.success_check over the final SUCCESS_HOLD_S window."""
        n_hold = int(C.SUCCESS_HOLD_S * C.FPS)
        qpos = trace["qpos"]
        small = qpos[:, SMALL_Q][:, :3]
        big = qpos[:, BIG_Q][:, :3]
        s_end, b_end = small[-1], big[-1]
        o = info.objects
        if np.hypot(s_end[0] - b_end[0], s_end[1] - b_end[1]) > SUCCESS_XY_TOL:
            return "final_xy"
        if abs(s_end[2] - (b_end[2] + BIG_EDGE / 2 + SMALL_EDGE / 2)) > SUCCESS_Z_TOL:
            return "final_z"
        win = small[-n_hold:]
        if float(np.max(np.linalg.norm(win - win[-1], axis=1))) > SUCCESS_DRIFT_TOL:
            return "settle_drift"
        if float(np.linalg.norm(trace["extras"]["small_linvel"][-1])) > SUCCESS_VEL_TOL:
            return "settle_vel"
        bxy = settled["big_pos"][:2]
        if np.hypot(b_end[0] - bxy[0], b_end[1] - bxy[1]) > BIG_MOVE_TOL:
            return "big_moved"
        if data.qpos[info.left_driver_qadr] > C.GRIP_OPEN_QPOS:
            return "gripper_not_open"
        pinch_z = float(data.site_xpos[info.pinch_site][2])
        if pinch_z < s_end[2] + SMALL_EDGE / 2 + RETREAT_CLEAR:
            return "no_retreat"
        ncon = int(data.ncon)
        pairs = {frozenset((int(a), int(b))) for a, b in data.contact.geom[:ncon]}
        sb = frozenset((o["small_geom"], o["big_geom"]))
        if sb not in pairs:
            return "not_on_big"
        for p in pairs:
            if o["small_geom"] in p:
                other = next(iter(p - {o["small_geom"]}))
                if other in info.hand_geoms:
                    return "hand_still_touching"
                if other != o["big_geom"]:
                    return "small_touching_static"  # e.g. still on the table
        return None

    # ---- rendering -----------------------------------------------------------
    def seg_targets(self, model, data, info, layout) -> list:
        o = info.objects
        out = []
        for label, body, edge in (("small", o["small_body"], SMALL_EDGE), ("big", o["big_body"], BIG_EDGE)):
            h = edge / 2
            local = np.array([[sx, sy, sz] for sx in (-h, h) for sy in (-h, h) for sz in (-h, h)])
            Rm = data.xmat[body].reshape(3, 3)
            corners = local @ Rm.T + data.xpos[body]
            out.append(SegTarget(label=label, kind="body-subtree", obj_id=int(body), points_w=corners,
                                 min_ratio=C.SEG_VIS_RATIO, margin_px=C.SEG_MARGIN_512))
        return out

    def caption(self, layout, settled, n_frames) -> str:
        s, b = layout["small"], layout["big"]
        return (f"blocks | {n_frames} frames | small ({s[0]:.3f}, {s[1]:.3f}) "
                f"big ({b[0]:.3f}, {b[1]:.3f})")

    def overlay(self, t, trace) -> str:
        ph = int(trace["phase"][t])
        name = PHASE_NAMES[ph] if ph < len(PHASE_NAMES) else str(ph)
        return f"blocks  t={t:3d}  {name}  grip={float(trace['grip'][t]):.2f}"

    def meta(self) -> dict:
        return {"regression_of": "StackBlock1000_V4", "seed_string": "stackblock1000v4:20261029:{k}"}
