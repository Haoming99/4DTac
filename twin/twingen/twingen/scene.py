"""Scene composition (in memory), model loading, reset protocol, FK/camera
helpers and generic geom classification.

Nothing here names task objects: `analyze()` fills the robot/table/camera
quantities and then hands `info` to `task.analyze(model, info)` which fills
`info.objects`.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from . import constants as C

# ── Scene composition ────────────────────────────────────────────────────────
_SCENE_CACHE: dict[str, tuple[str, str]] = {}


def _strip_include_wrapper(text: str) -> str:
    """Drop the XML declaration and the <mujocoinclude> wrapper of a twin include file."""
    text = re.sub(r"<\?xml[^>]*\?>", "", text)
    text = text.strip()
    text = re.sub(r"^\s*<mujocoinclude>", "", text)
    text = re.sub(r"</mujocoinclude>\s*$", "", text)
    return text.strip("\n")


def _set_attrs(tag_inner: str, overrides: dict) -> str:
    """Set/replace attributes inside an XML start tag's attribute string."""
    attrs = dict(re.findall(r'([\w:.-]+)\s*=\s*"([^"]*)"', tag_inner))
    for k, v in overrides.items():
        attrs[str(k)] = str(v)
    return " ".join(f'{k}="{v}"' for k, v in attrs.items())


def compose_scene(task, twin_root: Path | None = None) -> tuple[str, str]:
    """Compose the task scene from the twin's scene.xml in memory.

    * twin root = `twin_root` arg, else task.twin_root, else constants.TWIN_ROOT; the scene file is
      task.twin_scene (default scene.xml; the wrist-aligned twin has one entry point per task),
    * every `<include file="X"/>` of that scene (X may carry a relative directory, e.g. tasks/socket/X) is
      replaced by the text of the task include whose basename is X (minus the `<mujocoinclude>` wrapper and XML declaration);
      a scene include the task does not provide is an error,
    * `<keyframe>` is stripped (the capture pose is re-created explicitly),
    * meshdir / texturedir = twin root are injected into `<compiler>`,
    * task.option_overrides are applied to the (self-closing) `<option>` tag.
    Returns (xml_str, sha256 hex of xml_str).  Cached per task name."""
    if isinstance(task, str):
        from .tasks.base import get_task
        task = get_task(task)
    key = getattr(task, "name", None) or repr(task)
    if key in _SCENE_CACHE:
        return _SCENE_CACHE[key]
    twin_root = Path(twin_root or getattr(task, "twin_root", None) or C.TWIN_ROOT)
    xml = (twin_root / (getattr(task, "twin_scene", None) or "scene.xml")).read_text()
    for rel in task.includes:
        text = _strip_include_wrapper((twin_root / rel).read_text())
        base = re.escape(Path(rel).name)
        xml, n = re.subn(rf'<include\s+file="(?:[\w./-]*/)?{base}"\s*/>', lambda m, t=text: t, xml, count=1)
        assert n == 1, f"scene.xml include tag for {rel} not found"
    assert "<include" not in xml, "scene.xml has an <include> the task does not provide"
    xml = re.sub(r"<keyframe>.*?</keyframe>\s*", "", xml, flags=re.S)
    assert "<keyframe" not in xml

    def _compiler(m):
        inner = _set_attrs(m.group(1), {"meshdir": str(twin_root), "texturedir": str(twin_root)})
        return f"<compiler {inner} />"
    xml, nc = re.subn(r"<compiler\b([^>]*?)/>", _compiler, xml, count=1)
    assert nc == 1, "compiler tag not found / not self-closing"

    overrides = dict(getattr(task, "option_overrides", {}) or {})
    if overrides:
        def _option(m):
            inner = _set_attrs(m.group(1), overrides)
            return f"<option {inner} />"
        xml, no = re.subn(r"<option\b([^>]*?)/>", _option, xml, count=1)
        assert no == 1, "option tag not found / not self-closing"

    sha = hashlib.sha256(xml.encode("utf-8")).hexdigest()
    _SCENE_CACHE[key] = (xml, sha)
    return xml, sha


def load_model(task) -> mujoco.MjModel:
    xml, _ = compose_scene(task)
    return mujoco.MjModel.from_xml_string(xml)


def scene_hash(task) -> str:
    return compose_scene(task)[1]


# ── Reset helpers ────────────────────────────────────────────────────────────
def hold_arm(data: mujoco.MjData) -> None:
    data.qfrc_applied[:6] = data.qfrc_bias[:6]


def pin_capture(data: mujoco.MjData) -> None:
    """Explicit capture pose: arm qpos + ctrl at CAPTURE, gripper qpos + ctrl at 0.
    (With nkey == 0, mj_resetDataKeyframe silently does a plain reset and leaves
    ctrl at zero, so it must never be used.)"""
    data.qpos[C.ARM_Q] = C.CAPTURE_QPOS_ARM
    data.qpos[C.GRIP_Q] = 0.0
    data.ctrl[:6] = C.CAPTURE_QPOS_ARM
    data.ctrl[6] = 0.0


def capture_reset(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """mj_resetData + pin_capture + mj_forward (no layout, no settle)."""
    mujoco.mj_resetData(model, data)
    pin_capture(data)
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)


# ── SceneInfo ────────────────────────────────────────────────────────────────
@dataclass
class SceneInfo:
    """Ids, geom classes and capture-pose quantities, computed once per model."""
    task_name: str = ""
    scene_hash: str = ""
    pinch_site: int = 0
    tool_site: int = 0
    tool0_body: int = 0
    cam_fixed: int = 0
    cam_wrist: int = 0
    cam_overview: int = 0
    cam_id: dict = field(default_factory=dict)            # name -> camera id
    driver_joints: list = field(default_factory=list)     # [left, right] qpos addresses
    left_driver_qadr: int = 0
    table_geom: int = 0
    arm_bodies: frozenset = frozenset()                   # ur5_* bodies
    hand_bodies: frozenset = frozenset()                  # tool0 subtree
    arm_geoms: frozenset = frozenset()                    # collision geoms of ur5_* bodies
    hand_geoms: frozenset = frozenset()                   # collision geoms in the tool0 subtree
    pad_geoms: frozenset = frozenset()                    # the finger-pad collision geoms
    hand_vis_geoms: frozenset = frozenset()               # visual (rendered) geoms of hand + arm
    # capture-pose quantities
    pinch_pos0: np.ndarray = None
    pinch_R0: np.ndarray = None
    cam_pose0: dict = field(default_factory=dict)         # name -> (pos, R_opt)
    pad_axis_az: float = 0.0                              # azimuth of the closing axis
    R_fix: np.ndarray = None
    p_off: np.ndarray = None
    # hand-occlusion masks {cam_name: bool (512,512)} (filled by the worker init
    # from layout.get_masks(task) once the parent has built the mask file)
    hand_masks: dict = field(default_factory=dict)
    # task-owned ids
    objects: dict = field(default_factory=dict)


def subtree_bodies(model: mujoco.MjModel, root: int) -> list:
    """All body ids in the subtree rooted at `root` (root included), ascending."""
    out = set()
    stack = [int(root)]
    while stack:
        b = stack.pop()
        out.add(b)
        for child in range(model.nbody):
            if model.body_parentid[child] == b and child != b:
                stack.append(child)
    return sorted(out)


def subtree_geoms(model: mujoco.MjModel, root: int, collision_only: bool = True) -> list:
    bodies = set(subtree_bodies(model, root))
    out = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] not in bodies:
            continue
        if collision_only and model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
            continue
        out.append(g)
    return out


def is_collision_geom(model, g) -> bool:
    return not (model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0)


def analyze(model: mujoco.MjModel, task=None) -> SceneInfo:
    """Generic scene analysis + task.analyze(model, info).  Asserts the
    StackBlock state convention (p_off / R_fix) to 1e-9."""
    if isinstance(task, str):
        from .tasks.base import get_task
        task = get_task(task)
    info = SceneInfo()
    if task is not None:
        info.task_name = getattr(task, "name", "")
        cached = _SCENE_CACHE.get(info.task_name)
        info.scene_hash = cached[1] if cached else ""
    info.pinch_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "rq_pinch")
    info.tool_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tool0")
    assert info.pinch_site >= 0 and info.tool_site >= 0
    info.tool0_body = int(model.site_bodyid[info.tool_site])
    for cam in (C.CAM_FIXED, C.CAM_WRIST, C.CAM_OVERALL):
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        assert cid >= 0, cam
        info.cam_id[cam] = cid
    info.cam_fixed = info.cam_id[C.CAM_FIXED]
    info.cam_wrist = info.cam_id[C.CAM_WRIST]
    info.cam_overview = info.cam_id[C.CAM_OVERALL]

    # gripper driver joints (left first for determinism)
    drivers = []
    for j in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if "driver" in name:
            drivers.append((name, int(model.jnt_qposadr[j])))
    drivers.sort()
    assert len(drivers) == 2, drivers
    info.driver_joints = [adr for _, adr in drivers]
    info.left_driver_qadr = info.driver_joints[0]
    assert "left" in drivers[0][0], drivers

    info.table_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tabletop_collision")
    assert info.table_geom >= 0

    hand_bodies = set(subtree_bodies(model, info.tool0_body))
    arm_bodies = set()
    for b in range(model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if bname.startswith("ur5_"):
            arm_bodies.add(b)
    info.hand_bodies = frozenset(hand_bodies)
    info.arm_bodies = frozenset(arm_bodies)

    arm, hand, pads, vis = set(), set(), set(), set()
    for g in range(model.ngeom):
        body = int(model.geom_bodyid[g])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if not is_collision_geom(model, g):
            # visual-only: rendered if its group is enabled (default groups 0-2)
            if (body in hand_bodies or body in arm_bodies) and model.geom_group[g] < 3:
                vis.add(g)
            continue
        if name.startswith("ur5_") or body in arm_bodies:
            arm.add(g)
        elif body in hand_bodies:
            hand.add(g)
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
            if "pad" in name or "pad" in bname:
                pads.add(g)
    info.arm_geoms = frozenset(arm)
    info.hand_geoms = frozenset(hand)
    info.pad_geoms = frozenset(pads)
    info.hand_vis_geoms = frozenset(vis)
    assert info.pad_geoms, "no pad geoms found"
    assert info.arm_geoms and info.hand_vis_geoms

    # capture-pose quantities from the explicit capture reset (never a keyframe)
    data = mujoco.MjData(model)
    capture_reset(model, data)
    info.pinch_pos0 = data.site_xpos[info.pinch_site].copy()
    info.pinch_R0 = data.site_xmat[info.pinch_site].reshape(3, 3).copy()
    for cam in (C.CAM_FIXED, C.CAM_WRIST):
        cid = info.cam_id[cam]
        R_opt = data.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        info.cam_pose0[cam] = (data.cam_xpos[cid].copy(), R_opt.copy())
    lpad = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rq_left_pad")
    rpad = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rq_right_pad")
    assert lpad >= 0 and rpad >= 0
    axis = data.xpos[rpad] - data.xpos[lpad]
    info.pad_axis_az = float(np.arctan2(axis[1], axis[0]))

    # state-frame mapping (see constants.STATE_LIBERO_FRAME)
    R_target = R.from_rotvec(C.STATE_ROTVEC_TARGET).as_matrix()
    info.R_fix = info.pinch_R0.T @ R_target
    info.p_off = C.STATE_POS_TARGET - info.pinch_pos0
    assert_state_convention(info)

    if task is not None:
        task.analyze(model, info)
    return info


def assert_state_convention(info: SceneInfo, tol: float = 1e-9) -> None:
    """p_off / R_fix must equal StackBlock1000_V4's state_convention.json."""
    p = C.STACKBLOCK_STATE_CONVENTION
    if not p.exists():
        return
    ref = json.loads(p.read_text())
    dp = float(np.max(np.abs(np.asarray(ref["p_off"]) - info.p_off)))
    dR = float(np.max(np.abs(np.asarray(ref["R_fix"]) - info.R_fix)))
    assert dp <= tol and dR <= tol, f"state convention mismatch: |dp|={dp:.3e} |dR|={dR:.3e}"


def state_convention_dict(info: SceneInfo, task=None) -> dict:
    d = {
        "note": "state = [pinch_pos + p_off, rotvec(R_pinch @ R_fix), +0.042*open_frac, -0.042*open_frac]; "
                "open_frac = clip(1 - driver_qpos/0.80, 0, 1). Apply the same mapping at deployment.",
        "enabled": bool(C.STATE_LIBERO_FRAME),
        "p_off": info.p_off.tolist(),
        "R_fix": info.R_fix.tolist(),
        "pinch_pos_capture": info.pinch_pos0.tolist(),
        "pinch_R_capture": info.pinch_R0.tolist(),
        "action": {"pos_scale_m": C.POS_SCALE, "rot_scale_rad": C.ROT_SCALE,
                   "gripper": "continuous commanded open fraction in [0, 1]; 1 = open, 0 = closed; "
                              "controller ctrl[6] = 255 * (1 - a6)",
                   "clip": C.ACTION_CLIP},
    }
    if task is not None:
        d["task"] = task.name
        d["task_index"] = int(task.task_index)
        d["task_string"] = task.task_string
        d["scene_hash"] = info.scene_hash or scene_hash(task)
        d["meta"] = task.meta()
    return d


def reset_episode(model, data, info: SceneInfo, task, layout) -> None:
    """Verified reset order: mj_resetData -> pin arm/gripper qpos AND ctrl at the
    capture pose -> task.apply_layout -> mj_forward -> settle task.settle_steps
    with hold_arm -> re-pin arm qpos, zero qvel -> mj_forward."""
    mujoco.mj_resetData(model, data)
    pin_capture(data)
    task.apply_layout(model, data, info, layout, model_only=False)
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    for _ in range(int(task.settle_steps)):
        hold_arm(data)
        mujoco.mj_step(model, data)
    pin_capture(data)
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)


def pinch_pose(data, info: SceneInfo):
    return (data.site_xpos[info.pinch_site].copy(),
            data.site_xmat[info.pinch_site].reshape(3, 3).copy())


def make_square_cameras(model: mujoco.MjModel) -> None:
    """Mutate the compiled model so fixed_rgb/wrist_rgb render the exact
    synthetic equivalent of a SQUARE_SRC center-crop at OUT_SIZE resolution."""
    for cam in (C.CAM_FIXED, C.CAM_WRIST):
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        sx, sy = model.cam_sensorsize[cid]
        model.cam_sensorsize[cid] = [sx * C.SQUARE_SRC / C.NATIVE_W,
                                     sy * C.SQUARE_SRC / C.NATIVE_H]
        model.cam_intrinsic[cid][2:] = 0.0  # center the principal point
        model.cam_resolution[cid] = [C.OUT_SIZE, C.OUT_SIZE]


def recovered_K(model: mujoco.MjModel, cam: str):
    """validate.py's K recovery, at the camera's current resolution."""
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
    fx, fy, cx, cy = model.cam_intrinsic[cid]
    sx, sy = model.cam_sensorsize[cid]
    W, H = model.cam_resolution[cid]
    return dict(fx=fx * W / sx, fy=fy * H / sy,
                cx=W / 2 - cx * W / sx, cy=H / 2 - cy * H / sy,
                width=int(W), height=int(H))


def continuous_rotvec(Rm: np.ndarray, prev: np.ndarray | None) -> np.ndarray:
    """as_rotvec with the branch chosen for continuity with the previous frame."""
    r = R.from_matrix(Rm).as_rotvec()
    if prev is not None:
        n = np.linalg.norm(r)
        if n > 1e-9:
            alt = r * (1.0 - 2.0 * np.pi / n)
            if np.linalg.norm(alt - prev) < np.linalg.norm(r - prev):
                return alt
    return r


def ee_state(data, info: SceneInfo, prev_rotvec=None):
    """8-D state in both raw and LIBERO-mapped conventions.

    Returns (state_mapped, state_raw, rotvec_mapped_for_continuity)."""
    p, Rm = pinch_pose(data, info)
    open_frac = float(np.clip(1.0 - data.qpos[info.left_driver_qadr] / C.DRIVER_CLOSED, 0.0, 1.0))
    fL = C.FINGER_STATE_MAX * open_frac
    raw_r = R.from_matrix(Rm).as_rotvec()
    raw = np.array([*p, *raw_r, fL, -fL], dtype=np.float32)
    Rmap = Rm @ info.R_fix
    r = continuous_rotvec(Rmap, prev_rotvec)
    mapped = np.array([*(p + info.p_off), *r, fL, -fL], dtype=np.float32)
    return mapped, raw, r


def kinematic_update(model, data) -> None:
    """Pose-only update for rendering / replay inspection: kinematics, com,
    cameras+lights, flex vertices and tendons -- NOT mj_forward (which re-solves
    contacts: ~200 ms per frame on nested cups)."""
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_camlight(model, data)
    if model.nflex > 0:
        mujoco.mj_flex(model, data)
    if model.ntendon > 0:
        mujoco.mj_tendon(model, data)
