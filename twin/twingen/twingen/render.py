"""Phase B: EGL rendering of saved traces -> dataset videos + parquet + checks.

Per frame the pose is set from the trace's qpos and updated with the kinematic
functions only (mj_kinematics, mj_comPos, mj_camlight, mj_flex, mj_tendon) --
never mj_forward, which re-solves contacts (~200 ms/frame on nested cups).
Layout model mods (body_pos / body_quat) are re-applied with
task.apply_layout(..., model_only=True) before the frame loop.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import constants as C

_RW: dict = {}


def _init_render_worker(task, worker_gpus: int = None):
    """Initializer for render pool workers. Pins an EGL device per process
    (wid % GPUS), lowers priority, composes the task scene."""
    import multiprocessing as mp
    ident = mp.current_process()._identity
    wid = ident[0] - 1 if ident else 0
    gpus = int(worker_gpus or C.GPUS)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(wid % gpus)
    try:
        os.nice(C.NICE)
    except OSError:
        pass
    import mujoco
    import cv2  # noqa: F401
    from . import scene as S
    from .tasks.base import get_task

    if isinstance(task, str):
        task = get_task(task)
    model = S.load_model(task)
    info = S.analyze(model, task)
    S.make_square_cameras(model)
    _RW.clear()
    _RW.update(
        mujoco=mujoco, task=task, model=model, info=info, data=mujoco.MjData(model),
        r_rgb=mujoco.Renderer(model, height=C.OUT_SIZE, width=C.OUT_SIZE),
        r_depth=mujoco.Renderer(model, height=C.OUT_SIZE, width=C.OUT_SIZE),
        r_seg=make_seg_renderer(mujoco, model),
        r_demo=mujoco.Renderer(model, height=C.DEMO_PANE, width=C.DEMO_OVERVIEW_W),
        opt=_vis_opt(mujoco, task),
    )
    _RW["r_depth"].enable_depth_rendering()
    return _RW


def make_seg_renderer(mujoco, model, height=C.OUT_SIZE, width=C.OUT_SIZE):
    """Segmentation renderer whose GL context is created WITHOUT multisampling.

    MuJoCo encodes segment ids as RGB colours; with MSAA (vis.quality.offsamples
    = 4) the resolve blends neighbouring ids at geom edges.  Scenes with > 255
    visible geoms (socket: 515) then produce out-of-range ids and
    Renderer.render() raises IndexError; smaller scenes get silently wrong ids
    on a few edge pixels.  offsamples is read once at MjrContext creation, so it
    is zeroed around the constructor only; RGB/depth/demo renderers keep MSAA."""
    saved = int(model.vis.quality.offsamples)
    model.vis.quality.offsamples = 0
    try:
        r = mujoco.Renderer(model, height=height, width=width)
    finally:
        model.vis.quality.offsamples = saved
    r.enable_segmentation_rendering()
    return r


def _vis_opt(mujoco, task=None):
    """Dataset visualisation options: collision group 3 and sites hidden; flex
    rendered as a smooth skin (no wireframe edges, no vertex spheres).  A task with
    render_flex = False (its visible object is a <skin> boned to the flex nodes) has
    the flex itself not drawn at all."""
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0
    opt.sitegroup[:] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_FLEXEDGE] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_FLEXSKIN] = 1 if getattr(task, "render_flex", True) else 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_FLEXVERT] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_FLEXFACE] = 0
    return opt


def _square_K(cam):
    s = C.OUT_SIZE / C.SQUARE_SRC
    K = C.K_NATIVE[cam]
    return dict(fx=K["fx"] * s, fy=K["fy"] * s, cx=C.OUT_SIZE / 2, cy=C.OUT_SIZE / 2)


def _project_out(points_w, cam_pos, cam_Ropt, cam):
    K = _square_K(cam)
    Xc = (points_w - cam_pos) @ cam_Ropt
    u = K["fx"] * Xc[:, 0] / Xc[:, 2] + K["cx"]
    v = K["fy"] * Xc[:, 1] / Xc[:, 2] + K["cy"]
    return np.stack([u, v], axis=1)


def set_pose(model, data, qpos):
    """qpos -> kinematics-only update (see module docstring)."""
    from . import scene as S
    data.qpos[:] = qpos
    data.qvel[:] = 0
    S.kinematic_update(model, data)


def frame0_seg_check(qpos0, layout):
    """Every task.seg_targets() object fully inside both dataset cameras (margin)
    and >= min_ratio of its projected hull visible (segmentation pixels)."""
    import cv2
    mujoco, model, data, info, task = _RW["mujoco"], _RW["model"], _RW["data"], _RW["info"], _RW["task"]
    from . import scene as S
    set_pose(model, data, qpos0)
    targets = task.seg_targets(model, data, info, layout)
    body_of = model.geom_bodyid
    result = {}
    ok = True
    OBJ_GEOM = int(mujoco.mjtObj.mjOBJ_GEOM)
    OBJ_FLEX = int(mujoco.mjtObj.mjOBJ_FLEX)
    OBJ_SKIN = int(mujoco.mjtObj.mjOBJ_SKIN)
    subtree_cache = {}
    for cam in (C.CAM_FIXED, C.CAM_WRIST):
        cid = info.cam_id[cam]
        cpos = data.cam_xpos[cid].copy()
        cR = data.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        _RW["r_seg"].update_scene(data, camera=cam, scene_option=_RW["opt"])
        seg = _RW["r_seg"].render()
        obj_ids = seg[:, :, 0].astype(np.int64)
        obj_type = seg[:, :, 1].astype(np.int64)
        for tg in targets:
            pts = np.asarray(tg.points_w, dtype=np.float64)
            uv = _project_out(pts, cpos, cR, cam)
            inside = bool(np.all(uv >= tg.margin_px) and np.all(uv <= C.OUT_SIZE - tg.margin_px))
            hull = cv2.convexHull(uv.astype(np.float32))
            hull_area = float(cv2.contourArea(hull))
            if tg.kind == "body-subtree":
                if tg.obj_id not in subtree_cache:
                    subtree_cache[tg.obj_id] = np.array(S.subtree_bodies(model, tg.obj_id), dtype=np.int64)
                sub = subtree_cache[tg.obj_id]
                gid = np.clip(obj_ids, 0, model.ngeom - 1)
                vis_mask = (obj_type == OBJ_GEOM) & np.isin(body_of[gid], sub)
            elif tg.kind == "flex":
                vis_mask = (obj_type == OBJ_FLEX) & (obj_ids == int(tg.obj_id))
            elif tg.kind == "skin":
                vis_mask = (obj_type == OBJ_SKIN) & (obj_ids == int(tg.obj_id))
            else:
                raise ValueError(f"unknown seg target kind {tg.kind!r}")
            ratio = float(vis_mask.sum()) / max(hull_area, 1.0)
            result[f"{cam}:{tg.label}"] = {"inside": inside, "ratio": round(ratio, 3)}
            if not inside or ratio < tg.min_ratio:
                ok = False
    return ok, result


_frame0_seg_check = frame0_seg_check


def _put_overlay(img, text, scale: float = 0.6, thickness: int = 2):
    """White text on a filled black band in the top-left corner (robust to
    H.264 compression; the outline style misrenders at this font size)."""
    import cv2
    text = str(text)
    avail = img.shape[1] - 16
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    if w > avail:                       # shrink to fit the pane, down to scale 0.4
        scale = max(0.4, scale * avail / w)
        thickness = 1 if scale < 0.5 else thickness
        (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    while w > avail and len(text) > 8:  # still too long: truncate
        text = text[:-4].rstrip() + "..."
        (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.rectangle(img, (0, 0), (min(w, avail) + 16, h + base + 12), (0, 0, 0), -1)
    cv2.putText(img, text, (8, h + 6), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def render_episode(job: dict) -> dict:
    """job: ep_idx (global episode index), trace_path, out_root, frame_start,
    task_index, task_string, demo_path (optional)."""
    import cv2
    from . import encode as E
    from . import lerobot_writer as W
    from . import simulate as SIM

    mujoco, model, data, task, info = _RW["mujoco"], _RW["model"], _RW["data"], _RW["task"], _RW["info"]
    opt = _RW["opt"]
    tr = SIM.load_trace(job["trace_path"])
    qpos = tr["qpos"]
    n = qpos.shape[0]
    task.apply_layout(model, data, info, tr["layout"], model_only=True)

    rgb = {c: np.empty((n, C.OUT_SIZE, C.OUT_SIZE, 3), dtype=np.uint8)
           for c in (C.CAM_FIXED, C.CAM_WRIST)}
    depth = {c: np.empty((n, C.OUT_SIZE, C.OUT_SIZE), dtype=np.uint16)
             for c in (C.CAM_FIXED, C.CAM_WRIST)}
    demo = None
    if job.get("demo_path"):
        demo = np.empty((n, C.DEMO_PANE, C.DEMO_OVERVIEW_W + 2 * C.DEMO_PANE, 3), dtype=np.uint8)

    for t in range(n):
        set_pose(model, data, qpos[t])
        for cam in (C.CAM_FIXED, C.CAM_WRIST):
            _RW["r_rgb"].update_scene(data, camera=cam, scene_option=opt)
            rgb[cam][t] = _RW["r_rgb"].render()
            _RW["r_depth"].update_scene(data, camera=cam, scene_option=opt)
            d = _RW["r_depth"].render()
            depth[cam][t] = np.clip(np.round(d * 1000.0), 0, 65535).astype(np.uint16)
        if demo is not None:
            _RW["r_demo"].update_scene(data, camera=C.CAM_OVERALL, scene_option=opt)
            over = np.ascontiguousarray(_RW["r_demo"].render())
            try:
                _put_overlay(over, str(task.overlay(t, tr)))
            except Exception as e:  # overlay text must never break a render
                _put_overlay(over, f"{task.name} t={t} (overlay error: {type(e).__name__})")
            fx = cv2.resize(rgb[C.CAM_FIXED][t], (C.DEMO_PANE, C.DEMO_PANE), interpolation=cv2.INTER_AREA)
            wr = cv2.resize(rgb[C.CAM_WRIST][t], (C.DEMO_PANE, C.DEMO_PANE), interpolation=cv2.INTER_AREA)
            demo[t] = np.concatenate([over, fx, wr], axis=1)

    seg_ok, seg_detail = frame0_seg_check(qpos[0], tr["layout"])

    ep = int(job["ep_idx"])
    out_root = Path(job["out_root"])
    vdir = out_root / "videos" / f"chunk-{C.chunk_of(ep):03d}"
    paths = {}
    for cam, key in ((C.CAM_FIXED, "cam_high"), (C.CAM_WRIST, "cam_left_wrist")):
        p_rgb = vdir / f"observation.images.{key}" / f"episode_{ep:06d}.mp4"
        p_dep = vdir / f"observation.depth_ffv1.{key}" / f"episode_{ep:06d}.mkv"
        E.encode_rgb(rgb[cam], p_rgb)
        E.encode_depth(depth[cam], p_dep)
        paths[key] = (p_rgb, p_dep)

    # depth round-trip gate on first/middle/last frames of cam_high
    dec = E.decode_depth(paths["cam_high"][1])
    rt_ok = (dec.shape[0] == n and
             all(np.array_equal(dec[i], depth[C.CAM_FIXED][i]) for i in (0, n // 2, n - 1)))
    frames_ok = all(E.count_frames(p[0]) == n for p in paths.values())

    W.write_episode_tables(out_root, ep, tr, int(job["frame_start"]),
                           int(job.get("task_index", task.task_index)),
                           str(job.get("task_string", task.task_string)))

    if demo is not None:
        E.encode_demo(demo, Path(job["demo_path"]))

    return {"ep_idx": ep, "n_frames": int(n), "seg_ok": bool(seg_ok),
            "seg_detail": seg_detail, "depth_roundtrip_ok": bool(rt_ok),
            "rgb_frames_ok": bool(frames_ok), "task": task.name}
