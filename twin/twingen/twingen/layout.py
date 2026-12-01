"""Layout-sampling helpers shared by the task plugins (the sampling loops
themselves live in twingen/tasks/<task>.py) and the hand-occlusion mask.

Hand mask: rendered once per task run root in the parent process (needs EGL)
from the VISUAL geoms of the hand + arm (info.hand_vis_geoms).  stackgen's mask
was all zeros because it listed the hidden group-3 collision geoms.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from . import constants as C


def box_corners(x, y, yaw, size_xyz, center_z):
    """8 world corners of a yawed box (full sizes) centred at (x, y, center_z)."""
    hx, hy, hz = (np.asarray(size_xyz, float) / 2).tolist()
    local = np.array([[sx, sy, sz] for sx in (-hx, hx) for sy in (-hy, hy) for sz in (-hz, hz)])
    Rm = R.from_euler("z", yaw).as_matrix()
    return local @ Rm.T + np.array([x, y, center_z])


def cube_corners(x, y, yaw, edge, rest_z):
    return box_corners(x, y, yaw, (edge, edge, edge), rest_z)


def visible_in_square(points_w, cam_pos, cam_Ropt, K, margin=C.VIS_MARGIN_PX):
    """All points project inside the SQUARE_SRC window centered at the principal
    point (native-pixel scale), with margin. This is exactly the dataset view."""
    Xc = (points_w - cam_pos) @ cam_Ropt
    if np.any(Xc[:, 2] < 0.10):
        return False
    u = K["fx"] * Xc[:, 0] / Xc[:, 2] + K["cx"]
    v = K["fy"] * Xc[:, 1] / Xc[:, 2] + K["cy"]
    half = C.SQUARE_SRC / 2 - margin
    return bool(np.all(np.abs(u - K["cx"]) <= half) and np.all(np.abs(v - K["cy"]) <= half))


def dataset_cams(info):
    """[(cam_name, cam_pos, cam_Ropt, K_native)] for the two dataset cameras at the capture pose."""
    return [(C.CAM_FIXED, *info.cam_pose0[C.CAM_FIXED], C.K_NATIVE[C.CAM_FIXED]),
            (C.CAM_WRIST, *info.cam_pose0[C.CAM_WRIST], C.K_NATIVE[C.CAM_WRIST])]


def _project_512(points_w, cam_pos, cam_Ropt, K):
    Xc = (points_w - cam_pos) @ cam_Ropt
    u = K["fx"] * Xc[:, 0] / Xc[:, 2] + K["cx"]
    v = K["fy"] * Xc[:, 1] / Xc[:, 2] + K["cy"]
    s = C.OUT_SIZE / C.SQUARE_SRC
    return np.stack([(u - K["cx"]) * s + C.OUT_SIZE / 2,
                     (v - K["cy"]) * s + C.OUT_SIZE / 2], axis=1)


project_512 = _project_512


def _hulls_overlap(corners_a, corners_b, cam_pos, cam_Ropt, K) -> bool:
    """True if the two point sets' projected hulls intersect in this view (one
    could occlude the other, whichever is closer)."""
    import cv2
    pa = _project_512(corners_a, cam_pos, cam_Ropt, K).astype(np.float32)
    pb = _project_512(corners_b, cam_pos, cam_Ropt, K).astype(np.float32)
    ca = np.zeros((C.OUT_SIZE, C.OUT_SIZE), np.uint8)
    cb = np.zeros((C.OUT_SIZE, C.OUT_SIZE), np.uint8)
    cv2.fillConvexPoly(ca, cv2.convexHull(pa).astype(np.int32), 1)
    cv2.fillConvexPoly(cb, cv2.convexHull(pb).astype(np.int32), 1)
    return bool(np.any(ca & cb))


hulls_overlap = _hulls_overlap


def hull_overlap_fraction(pts_a_512, pts_b_512) -> float:
    """Intersection area of the two convex hulls / area of the smaller hull,
    for already-projected 512-crop points (N,2) and (M,2).  0 = disjoint."""
    import cv2
    ha = cv2.convexHull(np.asarray(pts_a_512, dtype=np.float32))
    hb = cv2.convexHull(np.asarray(pts_b_512, dtype=np.float32))
    area_a = float(cv2.contourArea(ha))
    area_b = float(cv2.contourArea(hb))
    smaller = min(area_a, area_b)
    if smaller <= 1e-9:
        return 0.0
    inter_area, _ = cv2.intersectConvexConvex(ha, hb)
    return float(inter_area) / smaller


def hull_overlap_fraction_w(points_a_w, points_b_w, cam_pos, cam_Ropt, K) -> float:
    """hull_overlap_fraction for world points in the given camera."""
    return hull_overlap_fraction(_project_512(points_a_w, cam_pos, cam_Ropt, K),
                                 _project_512(points_b_w, cam_pos, cam_Ropt, K))


# ── Hand-occlusion masks (constant per task: the t=0 arm pose never varies) ──
_MASKS: dict = {}


def mask_path(task) -> Path:
    name = task if isinstance(task, str) else task.name
    return C.run_root(name) / "hand_mask.npz"


def compute_hand_masks(task, path) -> dict:
    """Render segmentation at the explicit capture pose (EGL, parent process)
    and save a dilated boolean mask of hand/arm VISUAL geoms per camera, in
    OUT_SIZE square-crop coordinates."""
    import cv2
    import mujoco
    from . import scene as S
    from .tasks.base import get_task

    if isinstance(task, str):
        task = get_task(task)
    model = S.load_model(task)
    info = S.analyze(model, task)
    S.make_square_cameras(model)
    data = mujoco.MjData(model)
    S.capture_reset(model, data)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0
    opt.sitegroup[:] = 0
    occluders = np.fromiter(info.hand_vis_geoms, dtype=np.int64)
    masks = {}
    from .render import make_seg_renderer   # MSAA-free context: exact ids for > 255 geoms
    with make_seg_renderer(mujoco, model) as r:
        for cam in (C.CAM_FIXED, C.CAM_WRIST):
            r.update_scene(data, camera=cam, scene_option=opt)
            seg = r.render()
            gid = seg[:, :, 0].astype(np.int64)
            valid = seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
            mask = valid & np.isin(gid, occluders)
            kern = np.ones((17, 17), np.uint8)  # ~8 px dilation at 512
            masks[cam] = cv2.dilate(mask.astype(np.uint8), kern).astype(bool)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **masks)
    return masks


def ensure_masks(task) -> Path:
    """Parent-process only: build the mask file if missing (needs EGL)."""
    p = mask_path(task)
    if not p.exists():
        compute_hand_masks(task, p)
    return p


def get_masks(task) -> dict:
    """{cam_name: bool mask (512,512)} for the task (cached per process)."""
    name = task if isinstance(task, str) else task.name
    if name not in _MASKS:
        p = mask_path(name)
        if not p.exists():
            raise FileNotFoundError(
                f"{p} missing - the orchestrator parent must call layout.ensure_masks(task) first")
        with np.load(p) as z:
            _MASKS[name] = {k: z[k] for k in z.files}
    return _MASKS[name]


def _get_masks(task):
    return get_masks(task)


def occluded_by_hand(points_w, cam_pos, cam_Ropt, K, mask) -> bool:
    """True if the points' projected hull intersects the hand mask (512 coords)."""
    import cv2
    pts = _project_512(points_w, cam_pos, cam_Ropt, K).astype(np.float32)
    hull = cv2.convexHull(pts).astype(np.int32)
    canvas = np.zeros((C.OUT_SIZE, C.OUT_SIZE), np.uint8)
    cv2.fillConvexPoly(canvas, hull, 1)
    return bool(np.any(canvas.astype(bool) & mask))


_occluded_by_hand = occluded_by_hand
