#!/usr/bin/env python3
"""Exact gel-frame contact geometry, rasterised from simulator meshes + object poses.

This REPLACES the MoGe stage of the 4DTac target pipeline. Everything downstream
(``build_pseudo_tactile.py``) is unchanged -- only the geometry source changes.

Why it exists
-------------
The MoGe path estimated gel-frame geometry by casting rays from the HEAD camera
onto the pad. That failed for reasons we measured: at contact the pad is occluded,
so the query ray landed a median 124 mm from an 18.6 mm pad, and the pad subtends
only 6.35 px in a 480x270 head view against the gel's own 58 um/px. Per-pixel
correlation with the simulator's tactile was 0.015 and the best linear predictor
reached R^2 0.0065 -- the target was not a function of the input.

Nothing about that is fixable from the head camera. But the information was never
missing: the recorded HDF5 already stores per-frame poses for EVERY actor
(``actor/<name>`` -> [T,7]) and the object meshes ship with the repo. So instead of
inferring geometry from an image, we reconstruct it exactly -- transform each
object's triangles into the gel frame and z-buffer them over the pad.

Validation: gel-frame z reproduces ``tactile/*/depth`` to ~0.01 mm, and the
in-contact spatial correlation is ~0.77 (vs 0.015 for MoGe). The residual is the
elastomer's deformation -- contact spreading and smoothing -- which is exactly
what the learnable renderer is there to model.

Frame convention (measured, not assumed)
----------------------------------------
``tactile/<gel>/pose`` is the gel's internal CAMERA pose, not the pad surface. In
that frame the pad's rest plane sits at z = +34.0 mm (= GEL_REST_M, and exactly
the value ``tactile/*/depth`` saturates at), the pad spans x in +-9.3 mm and
y in +-7.15 mm, and the object intrudes by DECREASING z. So

    signed distance from pad surface :  sd = z - GEL_REST_M      (negative = inside)
    penetration                      : pen = GEL_REST_M - z

Output
------
``gel_geom_gt/episode_%06d.npy``  [T, 2, 4, 128, 128] f16, matching the
``tactile_geom`` contract byte for byte so nothing downstream reshapes:
    ch0    relief = clip(sd / RELIEF_M, -1, 1); +1 where no surface is over the pad
    ch1:4  outward surface normal, ALREADY IN THE GEL FRAME

The one semantic change, and the point of the exercise: ch0 is **absolute**. The
MoGe channel was median-subtracted per (frame, gel) because MoGe's metric error at
1 m dwarfed the 6.3 mm being measured, which destroyed the amplitude the target
needed. Here there is nothing to subtract.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("PXR_USDC_EMIT_DEPRECATION_WARNINGS", "0")

import cv2
import h5py
import numpy as np
from pxr import Usd, UsdGeom

TILE = 128
# Gel camera intrinsics. NOT a free choice: these are what IsaacLab computes for
# /panda/gelsight_mini_case_*/Camera (focalLength 20, horizontalAperture 20) at the
# 320x240 resolution UniVTAC/envs/sensors/tactile.py pins. fy == fx because
# IsaacLab's _update_intrinsic_matrices sets f_y = f_x outright and ignores
# verticalAperture (IsaacLab .../sensors/camera/camera.py:588-599), so the prim's
# va=18 is dead metadata. Cross-checked three ways: the marker simulator declares
# real_size (26.6 x 20.9 mm) at camera_to_surface 28.3 mm, which is the square-pixel
# FOV; recorded gel depth bottoms out at 28.07 mm, i.e. that same surface; and the
# empirical silhouette-IoU optimum over tile extents is isotropic at ~1.5x the pad.
GEL_IMG_HW = (240, 320)           # the sensor camera's own render resolution
GEL_FX = 320.0                    # = W * focalLength / horizontalAperture
GEL_FY = 320.0                    # = GEL_FX, per IsaacLab camera.py
GEL_CX = 160.0                    # = W * 0.5
GEL_CY = 120.0                    # = H * 0.5
GEL_CLIP_M = (0.024, 0.034)       # envs/sensors/tactile.py clipping_range
GEL_REST_M = 0.034                # == the FAR clip. See the note in raster_gel:
                                  # "no contact" is the far plane, not the pad.
RELIEF_M = 0.008                  # see note below; deliberately NOT the MoGe 0.006
# RELIEF_M note: label_moge_geometry.py used 6.0 mm, which was fine there because
# its channel was median-subtracted and so only had to span surface VARIATION. This
# channel is absolute, and the measured peak penetration reaches 6.66 mm
# (grasp_classify), so a 6.0 mm normaliser clips exactly where contact is strongest
# and flattens the channel there. 8.0 mm keeps the whole range unsaturated.
GELS = ("left_gsmini", "right_gsmini")
OBJ_DIR = Path(os.environ.get("UNIVTAC_ROOT", "UniVTAC")) / "assets/objects"

# actor name -> asset stem, per task. Read off the ``add_from_usd_file`` calls in
# UniVTAC/envs/<task>.py. ``prism`` denotes a different asset in each task, which
# is why this cannot be a single global dict.
ACTOR_ASSETS = {
    "grasp_classify":      {"green_pad": "GreenPad", "orange_pad": "OrangePad",
                            "rough_prism": "RoughPrism", "plain_prism": "PlainPrism"},
    "insert_HDMI":         {"slot": "HDMISlot", "prism": "HDMI"},
    "insert_hole":         {"slot": "TestTubeHoleSlot", "prism_base": "TestTubeBase",
                            "prism": "TestTube"},
    "insert_tube":         {"slot": "TestTubeSlot", "prism_base": "TestTubeBase",
                            "prism": "TestTube"},
    "lift_bottle":         {"wall": "Wall", "bottle": "Bottle"},
    "lift_can":            {"can_d4": "Can_d4cm", "can_d5": "Can_d5cm",
                            "can_d6": "Can_d6cm"},
    "pull_out_key":        {"slot": "KeySlot", "key": "Key"},
    "put_bottle_in_shelf": {"shelf": "Shelf", "prism": "BottleLift"},
}

_MESH_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


# ------------------------------------------------------------------ mesh loading
def load_mesh(stem: str) -> tuple[np.ndarray, np.ndarray]:
    """-> (verts [N,3] metres, tris [F,3]) in the asset's defaultPrim frame.

    Baked relative to the defaultPrim because that is the prim the actor pose in
    the HDF5 refers to; ``metersPerUnit`` is applied so everything is SI.
    """
    if stem in _MESH_CACHE:
        return _MESH_CACHE[stem]
    stage = Usd.Stage.Open(str(OBJ_DIR / f"{stem}.usd"))
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    root = stage.GetDefaultPrim()
    cache = UsdGeom.XformCache()
    root_inv = np.linalg.inv(
        np.array(cache.GetLocalToWorldTransform(root), np.float64)) if root else np.eye(4)

    verts, tris, offset = [], [], 0
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh":
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.array(mesh.GetPointsAttr().Get(), np.float64)
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get(), np.int64)
        idx = np.array(mesh.GetFaceVertexIndicesAttr().Get(), np.int64)
        M = np.array(cache.GetLocalToWorldTransform(prim), np.float64) @ root_inv
        pts = pts @ M[:3, :3] + M[3, :3]        # USD uses the row-vector convention
        fan, k = [], 0
        for c in counts:                         # fan-triangulate n-gons
            face = idx[k:k + c]; k += c
            fan.extend([[face[0], face[j], face[j + 1]] for j in range(1, c - 1)])
        verts.append(pts)
        tris.append(np.asarray(fan, np.int64) + offset)
        offset += len(pts)
    out = (np.concatenate(verts) * mpu, np.concatenate(tris))
    _MESH_CACHE[stem] = out
    return out


def quat_to_R(q: np.ndarray) -> np.ndarray:
    """(w,x,y,z) -> 3x3. Same convention as label_moge_geometry.quat_to_R."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


# -------------------------------------------------------------------- rasteriser
def raster_gel(chunks, gel_pose: np.ndarray):
    """Z-buffer the scene through the gel's own camera, in the gel frame.

    chunks: list of (verts_world [N,3], tris [F,3]) -- one per actor.
    -> (z [240,320] metres, inf where nothing is in frame,
        normal_gel [3,240,320], hit mask [240,320])

    Why a perspective render and not an orthographic one
    ----------------------------------------------------
    The gel sensor has a real pinhole camera inside it, and ``tactile/<gel>/depth``
    is what that camera renders. An orthographic query over a fixed pad-sized window
    is therefore a different sampling of the world, and the difference is not
    cosmetic: measured, the contact silhouette touched the tile border on 100% of
    contact frames in all 8 tasks, because the pad-sized window is narrower than the
    camera's frustum. A silhouette that always fills the frame is nearly constant,
    which is what made the canvas predictable by a per-task constant.

    Rendering through the actual intrinsics puts us in ``tactile_gt``'s own pixel
    space, so objects have edges inside the frame and the comparison against the
    simulator becomes an identity of sampling rather than an approximation.

    Note on GEL_REST_M: 0.034 m is the camera's FAR CLIP, not the pad plane. The
    gelpad itself is not rendered, so a pixel with no object reads exactly the far
    value; the object surface sits near 28.3 mm. Both our channel 0 and the
    simulator's ``d`` measure "distance below the far clip", so the offset cancels
    and the two remain directly comparable -- but the honest reading of the channel
    is silhouette plus roughly a millimetre of shape, not penetration of the gel.

    The projection is still occlusion-free in the sense that matters: the camera is
    inside the sensor looking out at the contact, not a room camera looking at an
    occluded gripper.
    """
    R = quat_to_R(gel_pose[3:])
    t = gel_pose[:3]
    H_img, W_img = GEL_IMG_HW
    near, far = GEL_CLIP_M

    z = np.full((H_img, W_img), np.inf)
    nrm = np.zeros((H_img, W_img, 3))
    for verts_w, tris in chunks:
        P = (verts_w - t) @ R                      # world -> gel camera frame
        A, B, C = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
        lo = np.minimum(np.minimum(A, B), C)
        hi = np.maximum(np.maximum(A, B), C)
        # Depth slab: keep anything straddling either clip plane, because only part
        # of a straddling triangle is invisible. Also require strictly positive z on
        # every vertex, or the projection below is meaningless.
        keep = (hi[:, 2] > near) & (lo[:, 2] < far) & (lo[:, 2] > 1e-4)
        A, B, C = A[keep], B[keep], C[keep]
        if len(A) == 0:
            continue
        fn = np.cross(B - A, C - A)
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)

        def proj(V):
            return np.stack([GEL_FX * V[:, 0] / V[:, 2] + GEL_CX,
                             GEL_FY * V[:, 1] / V[:, 2] + GEL_CY], axis=1)
        ua, ub, uc = proj(A), proj(B), proj(C)

        for i in range(len(A)):
            a2, b2, c2 = ua[i], ub[i], uc[i]
            # Screen-space bbox, clipped to the image. Restricting the barycentric
            # evaluation to this window is what keeps the cost O(sum of triangle
            # areas) rather than O(n_tris * H * W).
            x0 = max(int(np.floor(min(a2[0], b2[0], c2[0]))), 0)
            x1 = min(int(np.ceil(max(a2[0], b2[0], c2[0]))), W_img - 1)
            y0 = max(int(np.floor(min(a2[1], b2[1], c2[1]))), 0)
            y1 = min(int(np.ceil(max(a2[1], b2[1], c2[1]))), H_img - 1)
            if x1 < x0 or y1 < y0:
                continue
            det = ((b2[0] - a2[0]) * (c2[1] - a2[1])
                   - (c2[0] - a2[0]) * (b2[1] - a2[1]))
            if abs(det) < 1e-12:                   # edge-on, contributes nothing
                continue
            # Pixel CENTRES against a corner-convention principal point.
            gx = np.arange(x0, x1 + 1)[None, :] + 0.5
            gy = np.arange(y0, y1 + 1)[:, None] + 0.5
            w0 = ((b2[0] - gx) * (c2[1] - gy) - (c2[0] - gx) * (b2[1] - gy)) / det
            w1 = ((c2[0] - gx) * (a2[1] - gy) - (a2[0] - gx) * (c2[1] - gy)) / det
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
            if not inside.any():
                continue
            # Screen-space barycentrics interpolate 1/z linearly, not z. Using the
            # affine form here is the classic perspective-correction bug.
            inv = w0 / A[i, 2] + w1 / B[i, 2] + w2 / C[i, 2]
            zz = 1.0 / np.maximum(inv, 1e-12)
            inside &= zz >= near                   # near plane, per pixel
            sub = z[y0:y1 + 1, x0:x1 + 1]
            upd = inside & (zz < sub)              # nearest surface wins
            if upd.any():
                sub[upd] = zz[upd]
                nrm[y0:y1 + 1, x0:x1 + 1][upd] = fn[i]
    return z, np.moveaxis(nrm, -1, 0), np.isfinite(z) & (z < far)


def episode_geometry(h5: h5py.File, task: str) -> np.ndarray:
    """-> [T, 2, 4, 128, 128] f32, the tactile_geom contract with exact geometry."""
    assets = ACTOR_ASSETS[task]
    actors = [(load_mesh(assets[n]), h5["actor"][n][:].astype(np.float64))
              for n in h5["actor"] if n in assets]
    poses = [h5["tactile"][g]["pose"][:].astype(np.float64) for g in GELS]
    T = min(len(p) for p in poses)

    out = np.empty((T, 2, 4, TILE, TILE), np.float32)
    for t in range(T):
        chunks = [(pose[t, :3] + verts @ quat_to_R(pose[t, 3:]).T, tris)
                  for (verts, tris), pose in actors]
        for gi in range(2):
            z, nrm, hit = raster_gel(chunks, poses[gi][t])
            sd = np.where(hit, z - GEL_REST_M, RELIEF_M)   # unseen -> +1 after norm
            relief = np.clip(sd / RELIEF_M, -1.0, 1.0)
            # Downsample with the SAME operation convert_univtac_to_lerobot.py uses
            # on the simulator's 240x320 height map, so the two tiles are the same
            # sampling of the same image rather than two different approximations.
            out[t, gi, 0] = cv2.resize(relief, (TILE, TILE),
                                       interpolation=cv2.INTER_AREA)
            n = np.stack([cv2.resize(nrm[c], (TILE, TILE),
                                     interpolation=cv2.INTER_AREA) for c in range(3)])
            # Area-averaging three components does not preserve unit length.
            out[t, gi, 1:4] = n / np.maximum(np.linalg.norm(n, axis=0, keepdims=True),
                                             1e-12)
    return out


# --------------------------------------------------------------------- validate
RAW_ROOT = "data/univtac_raw"   # overridden by --raw-root


def validate(task: str, ep: int, stride: int) -> None:
    """Compare the rasterised depth against the simulator's tactile depth.

    Evaluation only -- this comparison never enters any loss. It is how we know
    the construction is faithful rather than merely self-consistent.
    """
    path = f"{RAW_ROOT}/{task}/hdf5/{ep}.hdf5"
    with h5py.File(path, "r") as h5:
        geom = episode_geometry(h5, task)
        rows = []
        for gi, gel in enumerate(GELS):
            gt = h5["tactile"][gel]["depth"][:]
            for t in range(0, len(geom), stride):
                g = cv2.resize(gt[t], (TILE, TILE), interpolation=cv2.INTER_AREA) / 1000.0
                mine_pen = -np.minimum(geom[t, gi, 0], 0.0) * RELIEF_M * 1000
                gt_pen = (GEL_REST_M - g) * 1000
                m = gt_pen > 0.3
                if m.sum() < 50:
                    continue
                rows.append((np.corrcoef(mine_pen[m], gt_pen[m])[0, 1],
                             abs(mine_pen.max() - gt_pen.max()),
                             m.mean()))
        if not rows:
            print(f"{task:22s} ep{ep:<4d} no contact frames")
            return
        r = np.array(rows)
        print(f"{task:22s} ep{ep:<4d} T={len(geom):3d} frames={len(r):4d} | "
              f"corr {r[:,0].mean():+.3f} (med {np.median(r[:,0]):+.3f}) | "
              f"peak-pen err {r[:,1].mean():.3f} mm | contact {100*r[:,2].mean():.1f}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", default="data/univtac_raw")
    ap.add_argument("--data-root", default="flexpi/data/univtac_lerobot")
    ap.add_argument("--out-dir", default="gel_geom_gt")
    ap.add_argument("--tasks", nargs="*", default=sorted(ACTOR_ASSETS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--stride", type=int, default=10)
    a = ap.parse_args()
    global RAW_ROOT
    RAW_ROOT = a.raw_root

    if a.validate:
        for task in a.tasks:
            for ep in range(a.limit or 1):
                validate(task, ep, a.stride)
        return

    for task in a.tasks:
        raw = Path(a.raw_root) / task / "hdf5"
        dst = Path(a.data_root) / f"univtac_{task}_lerobot" / a.out_dir
        dst.mkdir(parents=True, exist_ok=True)
        eps = sorted(int(p.stem) for p in raw.glob("*.hdf5"))
        if a.limit:
            eps = eps[:a.limit]
        for i, ep in enumerate(eps):
            with h5py.File(raw / f"{ep}.hdf5", "r") as h5:
                geom = episode_geometry(h5, task)
            np.save(dst / f"episode_{ep:06d}.npy", geom.astype(np.float16))
            if i % 10 == 0:
                print(f"[{task}] {i+1}/{len(eps)} ep{ep} T={len(geom)}", flush=True)
        print(f"DONE {task}: {len(eps)} episodes -> {dst}", flush=True)


if __name__ == "__main__":
    main()
