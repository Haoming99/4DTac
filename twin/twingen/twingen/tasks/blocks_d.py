"""Block stacking variant D (dataset Blocks500_D, the third task of SocketCupsBlocks2500_D): "pick up one cube and place it
on the other cube" with TWO IDENTICAL SMALL CUBES (48.26 mm, the twin's small_cube_1 and an exact copy of it), generated in
the wrist-aligned V4 twin (twin/scene, scene_blocks.xml).

Scene: the twin's scene_blocks.xml with its tasks/blocks/objects.xml include replaced by twingen/assets/blocks_d/objects.xml
(small_cube_1 verbatim + small_cube_2, an identical copy in place of the big cube; the twin itself is not modified).
Rule: the cube NEARER THE ROBOT (larger y) is the base; the other one is picked and placed on it.
To keep that rule unambiguous in the images the two centres differ by >= 30 mm in y.

Inherited from the StackBlock1000_V4 port `blocks` (BlocksTask, untouched for its CP1 regression): layout ranges (x in
[-0.712, 0.712], y in [-0.773, -0.150], reach 0.28-0.62 m, both yaws U(0, 2 pi), centres >= 105 mm apart, IK for pre-grasp /
grasp / place), the expert's segment structure and timing (top-down grasp 5 mm above the picked cube's centre, lift, carry,
place 3 mm above the settled stack height, open, retreat, 3 s hold), contact rules and success tolerances, with the base's
edge now 48.26 mm.  Twingen standard seeds (salt blocks500d), generic closed-loop simulate path (stackgen_exact = False).
Full visibility as in the C/D tasks: both cubes' 8 corners inside both 512x512 crops (12 native-px margin), no overlap with
the capture-pose hand mask of either camera, the two cubes' image hulls disjoint in both views; rendered frame 0 shows
>= 95 % of each cube.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from .. import constants as C
from .. import layout as L
from ..expert import StreamExpert, _seg_duration, segments_to_stream
from ..filters import FilterViolation, geom_lookup
from .base import SegTarget, register
from .blocks import (_A, _B, _H, _S, BIG_Q, GRASP_Z_OFFSET, LAYOUT_X_RANGE, LAYOUT_Y_RANGE, MAX_FRAMES, MIN_CENTER_DIST,
                     PH_APPROACH, PH_CLOSE, PH_DESCEND, PH_HOLD, PH_LIFT, PH_OPEN, PH_PLACE, PH_RETREAT, PH_SETTLE,
                     PH_TRANSPORT, PHASE_NAMES, PLACE_DROP, RETREAT_CLEAR, SMALL_EDGE, SMALL_Q, SMALL_REST_Z, SUCCESS_DRIFT_TOL,
                     SUCCESS_VEL_TOL, SUCCESS_XY_TOL, SUCCESS_Z_TOL, BIG_MOVE_TOL, BlocksTask, _grasp_yaw)

TASK_STRING_D = "pick up one cube and place it on the other cube"
OBJECTS_XML = Path(__file__).resolve().parents[2] / "assets" / "blocks_d" / "objects.xml"
EDGE = SMALL_EDGE                    # both cubes
REST_Z = SMALL_REST_Z                # centre z resting on the table
STACK_Z = REST_Z + EDGE              # centre z of the picked cube resting on the base cube
BASE_DY_MIN = 0.030                  # base nearer the robot by >= 30 mm in y (unambiguous rule)
SEG_RATIO_D = 0.95
PICK_Q, BASE_Q = SMALL_Q, BIG_Q      # small_cube_1 = picked, small_cube_2 = base (identical bodies)


def _targets(px, py, pyaw, bx, by, info):
    psi = _grasp_yaw(pyaw, info)
    Rg = R.from_euler("z", psi).as_matrix() @ info.pinch_R0
    gz = REST_Z + GRASP_Z_OFFSET
    pz = STACK_Z + PLACE_DROP + GRASP_Z_OFFSET
    return [(np.array([px, py, gz + C.APPROACH_HEIGHT]), Rg), (np.array([px, py, gz]), Rg), (np.array([bx, by, pz]), Rg)], psi


def build_stream_d(start_pos, start_R, pick_pos, base_pos, grasp_yaw, rng, info):
    """blocks.build_stream with a 48.26 mm base (same segments, timing and rng draw order)."""
    jit = lambda: rng.uniform(0.85, 1.15)
    jxy = lambda: rng.uniform(-0.003, 0.003, size=2)
    pause = lambda: rng.uniform(0.0, 0.2)
    psi = grasp_yaw + np.deg2rad(rng.uniform(-5, 5))
    Rg = R.from_euler("z", psi).as_matrix() @ info.pinch_R0
    gz = pick_pos[2] + GRASP_Z_OFFSET
    base_top = base_pos[2] + EDGE / 2
    place_z = base_top + EDGE / 2 + PLACE_DROP + GRASP_Z_OFFSET
    gxy = pick_pos[:2] + jxy()
    pxy = base_pos[:2] + jxy()
    p_app = np.array([*gxy, gz + C.APPROACH_HEIGHT])
    p_grasp = np.array([*gxy, gz])
    p_lift = np.array([*gxy, gz + C.LIFT_HEIGHT + rng.uniform(-0.01, 0.01)])
    p_trans = np.array([*pxy, place_z + C.APPROACH_HEIGHT])
    p_place = np.array([*pxy, place_z])
    p_ret = np.array([*pxy, place_z + C.RETREAT_HEIGHT])
    segs = []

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


@register("blocks_d")
class BlocksDTask(BlocksTask):
    name = "blocks_d"
    task_index = 0                     # standalone Blocks500_D; renumbered to task 2 in SocketCupsBlocks2500_D
    task_string = TASK_STRING_D
    seed_salt = "blocks500d"
    twin_root = C.TWIN_ROOT_V4A
    twin_scene = "scene_blocks.xml"
    includes = ("tasks/blocks/object_assets.xml", str(OBJECTS_XML))
    max_frames = MAX_FRAMES
    stackgen_exact = False

    def seed_string(self, k: int, base_seed: int) -> str:
        return f"twingen:{self.seed_salt}:{base_seed}:{k}"

    # ---- scene -----------------------------------------------------------
    def analyze(self, model, info) -> None:
        pg = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "small_cube_1_collision")
        bg = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "small_cube_2_collision")
        assert pg >= 0 and bg >= 0, "blocks_d scene must hold small_cube_1 and small_cube_2"
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "big_cube") < 0
        assert model.nq == 28
        assert np.allclose(model.geom_size[pg], model.geom_size[bg]) and np.isclose(model.body_mass[model.geom_bodyid[pg]], model.body_mass[model.geom_bodyid[bg]])
        o = info.objects
        # BlocksTask's contact / success code reads small_* (the picked cube) and big_* (the base)
        o["small_geom"], o["big_geom"] = int(pg), int(bg)
        o["small_body"], o["big_body"] = int(model.geom_bodyid[pg]), int(model.geom_bodyid[bg])
        o["small_q"], o["big_q"] = (PICK_Q.start, PICK_Q.stop), (BASE_Q.start, BASE_Q.stop)
        cls = np.zeros(model.ngeom + 1, dtype=np.int8)
        cls[list(info.arm_geoms)] = _A
        cls[list(info.hand_geoms)] = _H
        cls[pg] = _S
        cls[bg] = _B
        o["cls"] = cls
        o["is_pad"] = geom_lookup(model, info.pad_geoms)

    # ---- layout ----------------------------------------------------------
    def sample_layout(self, rng, model, data, info, solver) -> Optional[dict]:
        masks = getattr(info, "hand_masks", None) or {}
        cams = L.dataset_cams(info)
        assert all(cam in masks for cam, _, _, _ in cams), \
            f"blocks_d needs the hand masks of both cameras (have {sorted(masks)}); run layout.ensure_masks('blocks_d')"
        rej = {"dist": 0, "order": 0, "reach": 0, "vis": 0, "mask": 0, "overlap": 0, "ik": 0}
        tries = 0
        while tries < C.MAX_SAMPLE_TRIES:
            tries += 1
            x1, x2 = rng.uniform(*LAYOUT_X_RANGE, size=2)
            y1, y2 = rng.uniform(*LAYOUT_Y_RANGE, size=2)
            a1, a2 = rng.uniform(0, 2 * np.pi, size=2)
            if np.hypot(x1 - x2, y1 - y2) < MIN_CENTER_DIST:
                rej["dist"] += 1
                continue
            if abs(y1 - y2) < BASE_DY_MIN:
                rej["order"] += 1
                continue
            if y1 > y2:                       # base = the cube nearer the robot (larger y)
                (bx, by, ba), (px, py, pa) = (x1, y1, a1), (x2, y2, a2)
            else:
                (bx, by, ba), (px, py, pa) = (x2, y2, a2), (x1, y1, a1)
            if not all(C.REACH_R_RANGE[0] <= np.hypot(x, y) <= C.REACH_R_RANGE[1] for x, y in ((px, py), (bx, by))):
                rej["reach"] += 1
                continue
            pc = L.cube_corners(px, py, pa, EDGE, REST_Z)
            bc = L.cube_corners(bx, by, ba, EDGE, REST_Z)
            why = None
            for cam, cpos, cR, K in cams:
                if not (L.visible_in_square(pc, cpos, cR, K) and L.visible_in_square(bc, cpos, cR, K)):
                    why = "vis"
                    break
                if L.occluded_by_hand(pc, cpos, cR, K, masks[cam]) or L.occluded_by_hand(bc, cpos, cR, K, masks[cam]):
                    why = "mask"
                    break
                if L._hulls_overlap(pc, bc, cpos, cR, K):
                    why = "overlap"
                    break
            if why:
                rej[why] += 1
                continue
            targets, psi = _targets(px, py, pa, bx, by, info)
            q = C.CAPTURE_QPOS_ARM
            ik_ok = True
            for tp, tR in targets:
                q, conv, _, _ = solver.solve(tp, tR, q)
                if not conv:
                    ik_ok = False
                    break
            if not ik_ok:
                rej["ik"] += 1
                continue
            return {"task": self.name, "pick": [float(px), float(py), float(pa)], "base": [float(bx), float(by), float(ba)],
                    "tries": int(tries), "rejections": rej, "grasp_yaw": float(psi)}
        return None

    def apply_layout(self, model, data, info, layout, model_only: bool = False) -> None:
        if model_only:
            return
        for q, (x, y, a) in ((PICK_Q, layout["pick"]), (BASE_Q, layout["base"])):
            data.qpos[q][:3] = [x, y, C.TABLETOP_Z + EDGE / 2 + 0.0005]
            data.qpos[q][3:] = R.from_euler("z", a).as_quat(scalar_first=True)

    def settled_layout(self, model, data, info, layout) -> dict:
        out = {}
        for nm, q in (("pick", PICK_Q), ("base", BASE_Q)):
            out[f"{nm}_pos"] = data.qpos[q][:3].copy().tolist()
            out[f"{nm}_yaw"] = float(R.from_quat(data.qpos[q][3:].copy(), scalar_first=True).as_euler("zyx")[0])
        return out

    # ---- expert ----------------------------------------------------------
    def make_expert(self, rng, model, data, info, settled):
        p0 = data.site_xpos[info.pinch_site].copy()
        R0 = data.site_xmat[info.pinch_site].reshape(3, 3).copy()
        pp = np.asarray(settled["pick_pos"], dtype=np.float64)
        bp = np.asarray(settled["base_pos"], dtype=np.float64)
        stream = build_stream_d(p0, R0, pp, bp, _grasp_yaw(settled["pick_yaw"], info), rng, info)
        if len(stream["pos"]) > self.max_frames:
            raise FilterViolation("too_long")
        return StreamExpert(stream, grip_is_closed_bool=True)

    # ---- checks ------------------------------------------------------------
    def success(self, model, data, info, trace, settled) -> Optional[str]:
        """blocks' success check with a 48.26 mm base."""
        n_hold = int(C.SUCCESS_HOLD_S * C.FPS)
        qpos = trace["qpos"]
        pick = qpos[:, PICK_Q][:, :3]
        base = qpos[:, BASE_Q][:, :3]
        p_end, b_end = pick[-1], base[-1]
        o = info.objects
        if np.hypot(p_end[0] - b_end[0], p_end[1] - b_end[1]) > SUCCESS_XY_TOL:
            return "final_xy"
        if abs(p_end[2] - (b_end[2] + EDGE)) > SUCCESS_Z_TOL:
            return "final_z"
        win = pick[-n_hold:]
        if float(np.max(np.linalg.norm(win - win[-1], axis=1))) > SUCCESS_DRIFT_TOL:
            return "settle_drift"
        if float(np.linalg.norm(trace["extras"]["small_linvel"][-1])) > SUCCESS_VEL_TOL:
            return "settle_vel"
        bxy = settled["base_pos"][:2]
        if np.hypot(b_end[0] - bxy[0], b_end[1] - bxy[1]) > BIG_MOVE_TOL:
            return "base_moved"
        if data.qpos[info.left_driver_qadr] > C.GRIP_OPEN_QPOS:
            return "gripper_not_open"
        if float(data.site_xpos[info.pinch_site][2]) < p_end[2] + EDGE / 2 + RETREAT_CLEAR:
            return "no_retreat"
        ncon = int(data.ncon)
        pairs = {frozenset((int(a), int(b))) for a, b in data.contact.geom[:ncon]}
        if frozenset((o["small_geom"], o["big_geom"])) not in pairs:
            return "not_on_base"
        for p in pairs:
            if o["small_geom"] in p:
                other = next(iter(p - {o["small_geom"]}))
                if other in info.hand_geoms:
                    return "hand_still_touching"
                if other != o["big_geom"]:
                    return "pick_touching_static"
        return None

    # ---- rendering -----------------------------------------------------------
    def seg_targets(self, model, data, info, layout) -> list:
        o = info.objects
        out = []
        h = EDGE / 2
        local = np.array([[sx, sy, sz] for sx in (-h, h) for sy in (-h, h) for sz in (-h, h)])
        for label, body in (("pick", o["small_body"]), ("base", o["big_body"])):
            corners = local @ data.xmat[body].reshape(3, 3).T + data.xpos[body]
            out.append(SegTarget(label=label, kind="body-subtree", obj_id=int(body), points_w=corners,
                                 min_ratio=SEG_RATIO_D, margin_px=C.SEG_MARGIN_512))
        return out

    def caption(self, layout, settled, n_frames) -> str:
        p, b = layout["pick"], layout["base"]
        return f"blocks_d | {n_frames} frames | pick ({p[0]:.3f}, {p[1]:.3f}) -> base ({b[0]:.3f}, {b[1]:.3f})"

    def overlay(self, t, trace) -> str:
        ph = int(trace["phase"][t])
        name = PHASE_NAMES[ph] if ph < len(PHASE_NAMES) else str(ph)
        return f"blocks_d  t={t:3d}  {name}  grip={float(trace['grip'][t]):.2f}"

    def meta(self) -> dict:
        return {"task": self.name, "prompt": self.task_string,
                "objects": {"small_cube_1": {"edge_m": EDGE, "role": "picked (the cube farther from the robot)"},
                            "small_cube_2": {"edge_m": EDGE, "role": "base (the cube nearer the robot); an exact copy of small_cube_1"}},
                "scene": {"twin_scene": self.twin_scene, "objects_xml": str(OBJECTS_XML),
                          "note": "the twin's tasks/blocks/objects.xml (small + big cube) replaced by two identical small cubes"},
                "layout": {"x_range_m": list(LAYOUT_X_RANGE), "y_range_m": list(LAYOUT_Y_RANGE),
                           "reach_r_m": list(C.REACH_R_RANGE), "yaw": "U(0, 2pi) both cubes",
                           "min_center_dist_m": MIN_CENTER_DIST, "base_rule": "base = the cube nearer the robot (larger y)",
                           "base_dy_min_m": BASE_DY_MIN,
                           "visibility": "8 corners of each cube inside both 512 crops (12 native-px margin), no overlap with "
                                         "the capture-pose hand mask of either camera, cube hulls disjoint in both views; "
                                         f"rendered frame 0 shows >= {SEG_RATIO_D:.0%} of each cube"},
                "derived_from": "blocks (StackBlock1000_V4 port): expert segments, contact rules, success tolerances",
                "twin": {"root": str(self.twin_root), "scene": self.twin_scene, "revision": "wrist-aligned"}}
