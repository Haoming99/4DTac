#!/usr/bin/env python3
"""Construct the 4DTac PSEUDO-tactile canvas offline, from geometry + FK only.

This is the step that removes recorded tactile from the method entirely. The old
stage 1 supervised the renderer against ``tactile_gt`` (TacEx height map + marker
field); this script builds an equivalent-shaped target out of signals any robot
has -- cached MoGe relief and the gel poses -- so no ground-truth tactile is read
in either stage.

Inputs  (per episode, both already on disk; no MoGe rerun)
    tactile_geom/episode_%06d.npy   [T, 2, 4, 128, 128] f16
        ch0   relief: (sd - median(sd)) / 6mm, clipped [-1,1], +1 where unseen.
              NOTE it is MEDIAN-SUBTRACTED per (frame, gel), so it encodes the
              surface's shape ACROSS the pad, not absolute penetration. That is
              exactly why the depth channel below needs an FK anchor.
        ch1:4 surface normal, in CAMERA frame -- despite tactile_encoder.py's
              docstring saying "gel frame", label_moge_geometry.py never rotates
              it. We rotate it here.
    gel_pose/episode_%06d.npy       [T, 14] f32  (2 gels x pos3 + quat4, world)

Output
    pseudo_tactile/episode_%06d.npy [T, 2, 3, 128, 128] f16, values in [-1, 1]

The output deliberately matches the ``tactile_gt`` contract byte for byte --
shape, dtype, channel order (d, sx, sy), and -1 == "no contact" -- so stage 1
needs only a directory swap and CONTACT_THRESHOLD stays valid.

Why the target is built from the renderer's OWN inputs
-----------------------------------------------------
Measured on held-out data, the old stage 1 was not learnable: per-pixel
correlation between tactile_geom and tactile_gt is 0.015 and the best linear
predictor reaches R^2 0.0065, because at contact the gel face is occluded (the
query ray lands a median 124 mm from an 18.6 mm pad) and the pad subtends only
6.35 px in the head camera. Same input, wildly different targets => not a
function => no capacity fits it. Constructing the target from the same geometry
makes the mapping a function by construction.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import cv2
import numpy as np
from scipy.fft import dstn, idstn

TILE = 128
PEN_MAX_M = 0.0063          # observed max gel penetration, metres (6.3 mm)
RELIEF_M = 0.006            # the normaliser label_moge_geometry.py used
FLOW_MAX_PX = 6.0           # clip for the relief-flow shear estimate
GELS = ("left_gsmini", "right_gsmini")

_LAB = Path(__file__).with_name("label_moge_geometry.py")


def _labeller():
    """Reuse the labeller's camera convention rather than restating it."""
    spec = importlib.util.spec_from_file_location("_lab", _LAB)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# --------------------------------------------------- gel-frame geometry
def normals_to_gel(nrm_cam: np.ndarray, gel_quat: np.ndarray, lab) -> np.ndarray:
    """[T,3,H,W] camera-frame normals -> gel frame.

    label_moge_geometry.py stores ch1:4 in CAMERA frame and never rotates them,
    despite tactile_encoder.py's docstring saying "gel frame". Rotating them is
    what makes the alignment channel below mean anything: we need the surface
    normal expressed against the PAD normal, not against the camera.
    """
    R_cw = lab.head_cam_to_world()[:3, :3]
    out = np.empty_like(nrm_cam)
    for t in range(len(nrm_cam)):
        M = lab.quat_to_R(gel_quat[t]).T @ R_cw            # cam -> gel
        out[t] = (M @ nrm_cam[t].reshape(3, -1)).reshape(nrm_cam[t].shape)
    return out


def contact_affinity(relief: np.ndarray, nrm_gel: np.ndarray,
                     exact: bool = False) -> np.ndarray:
    """-> [T,H,W] >= 0. The best contact-related quantity the inputs support.

    Two geometric conditions must BOTH hold for contact:
      closeness  the surface is near this part of the pad  -> clip(-relief,0,1)
      facing     its normal opposes the pad normal         -> clip(-n_z, 0, 1)
    Their product is the only feature we found with usable separation. Measured
    over 21.8M held-out pixels against the simulator's tactile:

        relief          corr 0.023   effect size 0.047
        d(relief)/dt    corr 0.001   effect size 0.003
        |grad relief|   corr 0.003   effect size 0.007
        n_z (gel)       corr -0.054  effect size 0.093
        THIS            corr 0.093   effect size 0.182   <- 4x relief alone

    0.093 is weak, and that is a property of the viewpoint, not of this formula:
    at contact the pad is occluded (the query ray lands a median 124 mm away)
    and the pad subtends 6.35 px in the head camera. No function of these inputs
    does much better -- the best linear predictor of the target reaches R^2
    0.0065. This is a geometric CONTACT PRIOR, not an estimate of force.
    """
    closeness = np.clip(-relief, 0.0, 1.0)
    # SIGN, measured not assumed. In the gel frame n_z is +0.87..+0.98 almost
    # everywhere, so clip(-n_z,0,1) is identically zero and the whole channel
    # collapses to -1. Screened over 10.7M held-out pixels:
    #     clip(+nz)*close   corr -0.1122   effect 0.2282   <- used
    #     clip(-nz)*close   corr  0.0019   effect 0.0039   (dead)
    #     close only        corr -0.1022   effect 0.2077
    # Note the correlation is NEGATIVE: where the geometry says the surface is
    # closer, the simulator says LESS contact. That is the occlusion signature --
    # the query ray is measuring a different surface than the one touching the
    # pad. This channel is therefore a geometric proximity prior, and is NOT a
    # contact estimate; see docs for the full measurement chain.
    # With EXACT geometry the sign flips, and for a good reason. MoGe's ch1:4 are
    # the normals of whatever distant surface the occluded head ray happened to
    # hit, and empirically those sit at n_z = +0.87..+0.98 in the gel frame. The
    # rasteriser instead returns the outward normal of the surface actually over
    # the pad, and a face visible from the gel camera must point back at it:
    # measured n_z = -0.92 (p5 -0.996, p95 -0.771) over contact pixels. So
    # "opposes the pad normal" is clip(-n_z) here and clip(+n_z) there.
    facing = np.clip(-nrm_gel[:, 2] if exact else nrm_gel[:, 2], 0.0, 1.0)
    return closeness * facing


def tangential_sweep(relief: np.ndarray, gate: np.ndarray) -> np.ndarray:
    """[T,H,W] -> [T,2,H,W] in [-1,1]: in-plane motion of the surface pattern.

    The geometric analogue of shear. Shear is a MOTION quantity, so it has to
    come from how the pattern moves across the pad, never from its instantaneous
    shape. Gated, because flow outside contact is meaningless.
    """
    T = len(relief)
    out = np.zeros((T, 2, *relief.shape[-2:]), np.float32)
    u8 = np.clip((relief + 1.0) * 127.5, 0, 255).astype(np.uint8)
    for t in range(1, T):
        f = cv2.calcOpticalFlowFarneback(u8[t - 1], u8[t], None,
                                         0.5, 3, 15, 3, 5, 1.2, 0)
        out[t, 0], out[t, 1] = f[..., 0], f[..., 1]
    return np.clip(out / FLOW_MAX_PX, -1.0, 1.0) * gate[:, None]



# --------------------------------------------------- tangential field (shear)
_LAP_CACHE: dict[int, np.ndarray] = {}


def _dirichlet_laplacian_eigs(n: int) -> np.ndarray:
    """DST-I eigenvalues of the 5-point Laplacian with phi = 0 on the boundary.

    The sine basis is the eigenbasis of the Dirichlet Laplacian, so the solve is a
    transform, a divide and an inverse transform -- same cost as the FFT it
    replaces. lam_k = 2 cos(pi k / (n+1)) - 2, separable in the two axes.
    """
    if n not in _LAP_CACHE:
        k = np.arange(1, n + 1)
        lam = 2.0 * np.cos(np.pi * k / (n + 1)) - 2.0
        _LAP_CACHE[n] = lam[:, None] + lam[None, :]
    return _LAP_CACHE[n]


def elastic_bulge(pen: np.ndarray, gain: float = 0.2522) -> np.ndarray:
    """[T,H,W] penetration in [0,1] -> [T,2,H,W] in [-1,1]: the gel's lateral flow.

    Why this and not optical flow
    -----------------------------
    The previous shear channels came from optical flow on the relief field. For a
    rigidly grasped object the relief is static in the gel frame, so the flow is
    zero: measured correlation with the simulator's marker shear was +0.001 across
    8 tasks -- the channels were dead.

    The simulator's shear is not sliding. Measured on the recorded marker field:
    it is curl-free (|div|/|curl| = 1.9 to 7.0), radial about the pressure
    centroid (radial fraction 0.82 to 0.96), outward everywhere, and grows roughly
    linearly with radius before rolling off at the contact edge. That is the
    signature of an incompressible elastic layer: material pushed in normally has
    to go somewhere, and it flows out sideways.

    Volume conservation in a thin layer of thickness h gives div(u) = delta / h
    inside contact and 0 outside, with u curl-free. Writing u = grad(phi) turns
    that into a Poisson equation,

        laplacian(phi) = penetration,        u = grad(phi)

    Note the model predicts div(u) is CONSTANT over a patch of uniform depth, which
    is why correlating divergence against *local* penetration came out near zero
    (+0.04 to +0.11) and briefly looked like a refutation.

    The boundary condition is the whole ballgame
    --------------------------------------------
    This was first solved by FFT with PERIODIC boundaries, which forces a mean
    subtraction for solvability. That has a specific and fatal failure: when the
    object spans the pad the penetration is uniform, `pen - mean` is identically
    zero, and the model predicts no flow at all. Measured, sx correlated with the
    simulator at +0.006 on grasp_classify and -0.002 on insert_tube -- dead.

    The pad is not periodic. It is an elastic layer bonded to a rigid backing and
    FREE at its perimeter, so a uniformly indented pad still extrudes material out
    through its edge. That is Dirichlet, phi = 0 on the pad boundary, which admits
    outflow and needs no mean subtraction. Measured over 8 tasks:

                        both channels      sx alone
        periodic            +0.598          +0.430
        Dirichlet           +0.697          +0.734

    Every task improves, and the degenerate ones are fixed outright:
    grasp_classify sx 0.006 -> 0.816, insert_tube -0.002 -> 0.594,
    insert_hole 0.302 -> 0.689.

    `gain` is one global constant, calibrated once so the mean |u| inside contact
    matches the simulator's 0.316 (in units of the converter's SHEAR_MAX_PX = 15).
    It is specific to both the boundary condition and the tile geometry, so it is
    re-measured whenever either changes: 0.108 for the periodic solve on the old
    orthographic pad tile, 0.0215 for Dirichlet on that same tile, and 0.2522 for
    Dirichlet on the perspective tile. The last jump is not arbitrary -- the old tile
    was filled edge to edge by the object, and a source spread over the whole domain
    produces a far larger potential than the localised patch the camera frustum
    actually sees.

    Honest limitation: this is a deterministic function of the penetration field,
    so the shear channels carry no information channel 0 does not already hold.
    That is what the physics says for a rigid object that is not slipping -- the
    frictional and slip components that would carry extra information are not
    observable from geometry.
    """
    T, H, W = pen.shape
    eig = _dirichlet_laplacian_eigs(H)
    out = np.zeros((T, 2, H, W), np.float32)
    for t in range(T):
        src = pen[t].astype(np.float64)             # no mean subtraction: the free
        phi = idstn(dstn(src, type=1, norm="ortho") / eig,
                    type=1, norm="ortho")           # perimeter carries the outflow
        uy, ux = np.gradient(phi)
        out[t, 0] = ux
        out[t, 1] = uy
    return np.clip(out * gain, -1.0, 1.0)


# ----------------------------------------------------------------- the canvas
def build(geom: np.ndarray, gel_pose: np.ndarray, lab,
          affinity_scale: float = 0.35, exact: bool = False,
          shear_gain: float = 0.2522) -> np.ndarray:
    """[T,2,4,128,128] + [T,14] -> [T,2,3,128,128] in [-1,1].

    Channels are (contact affinity, sweep_x, sweep_y) -- deliberately NOT
    (penetration, shear_x, shear_y). We cannot construct penetration: it needs an
    absolute distance anchor, and relief is median-subtracted per (frame, gel)
    precisely because MoGe's metric error at 1 m dwarfs the 6.3 mm we would be
    measuring. The gripper-closure anchor we considered does not exist either --
    on 5 of 8 tasks the object is pre-grasped and gel separation is constant to
    within a micron (insert_HDMI 0.0 um, insert_hole 0.1 um, pull_out_key 0.5 um).

    `affinity_scale` is a single GLOBAL constant, not a per-frame normalisation.
    Normalising per frame would manufacture contact on every frame, including
    frames with none; a fixed scale preserves the temporal structure that makes
    the channel informative.
    """
    T = len(geom)
    out = np.full((T, 2, 3, TILE, TILE), -1.0, np.float32)
    for gi in range(2):
        relief = geom[:, gi, 0].astype(np.float32)
        nrm = geom[:, gi, 1:4].astype(np.float32)
        if not exact:
            # MoGe stores ch1:4 in CAMERA frame and never rotates them. The
            # rasteriser already emits gel-frame normals, so this is a no-op there.
            nrm = normals_to_gel(nrm, gel_pose[:, gi * 7 + 3: gi * 7 + 7], lab)
        aff = contact_affinity(relief, nrm, exact=exact)
        a = np.clip(aff / affinity_scale, 0.0, 1.0)
        out[:, gi, 0] = a * 2.0 - 1.0
        if exact:
            # Exact geometry gives a true penetration field, so shear comes from
            # the elastic bulge it implies rather than from frame-to-frame motion.
            pen = np.clip(-relief, 0.0, 1.0)
            out[:, gi, 1:] = elastic_bulge(pen, shear_gain) * (a > 0.05)[:, None]
        else:
            out[:, gi, 1:] = tangential_sweep(relief, (a > 0.25).astype(np.float32))
    return out


# ------------------------------------------------------------------------ io
def episodes(root: Path, geom_dir: str = "tactile_geom"):
    return sorted(int(p.stem.split("_")[1])
                  for p in (root / geom_dir).glob("episode_*.npy"))


def load(root: Path, ep: int, geom_dir: str = "tactile_geom"):
    geom = np.load(root / geom_dir / f"episode_{ep:06d}.npy")
    pose = np.load(root / "gel_pose" / f"episode_{ep:06d}.npy").astype(np.float64)
    T = min(len(geom), len(pose))
    return geom[:T], pose[:T]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="flexpi/data/univtac_lerobot")
    ap.add_argument("--out-dir", default="pseudo_tactile")
    ap.add_argument("--affinity-scale", type=float, default=None,
                    help="default 0.35 for MoGe geometry, 1.0 for --exact")
    ap.add_argument("--shear-gain", type=float, default=0.2522,
                    help="calibrated so mean |u| matches the simulator's 0.316")
    ap.add_argument("--geom-dir", default="tactile_geom",
                    help="gel_geom_gt for the exact rasterised geometry")
    ap.add_argument("--exact", action="store_true",
                    help="geom normals are already gel-frame (set with gel_geom_gt)")
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    # The 0.35 constant was fitted to MoGe's weak affinity. Exact geometry puts the
    # affinity in [0, 0.87] outright, so reusing 0.35 clips 100% of pixels to +1 and
    # the channel's std collapses to 0.0000 -- a dead target. Measured, not guessed.
    if a.affinity_scale is None:
        a.affinity_scale = 1.0 if a.exact else 0.35
    print(f"affinity_scale={a.affinity_scale}  geom_dir={a.geom_dir}  exact={a.exact}")

    lab = _labeller()
    roots = sorted(p for p in Path(a.data_root).glob("univtac_*_lerobot")
                   if (p / a.geom_dir).is_dir())
    if a.tasks:
        roots = [r for r in roots if any(t in r.name for t in a.tasks)]

    for root in roots:
        (root / a.out_dir).mkdir(parents=True, exist_ok=True)
        eps = episodes(root, a.geom_dir)
        if a.limit:
            eps = eps[: a.limit]
        for i, ep in enumerate(eps):
            geom, pose = load(root, ep, a.geom_dir)
            canvas = build(geom, pose, lab, a.affinity_scale, a.exact,
                           a.shear_gain)
            np.save(root / a.out_dir / f"episode_{ep:06d}.npy",
                    canvas.astype(np.float16))
            if i % 20 == 0:
                print(f"[{root.name}] {i+1}/{len(eps)} T={len(geom)}", flush=True)
        print(f"DONE {root.name}: {len(eps)} episodes -> {root/a.out_dir}",
              flush=True)


if __name__ == "__main__":
    main()
