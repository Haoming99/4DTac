"""Virtual GelSight-like cameras on the digital twin's Robotiq 2F-85 pads (4DTac stage 0 for SocketCups2000_C).

Port of 4D-Tactile-WAM scripts/tactile/libero_gel_smoke.py (the LIBERO / UniVTac stage-0 spec) to the twin:
  * one camera per pad, CAM_BACK = 28.3 mm behind the centre of the pad's inner face, looking out through it
    (240 x 320 planar depth, fx = fy = 320, near / far 24 / 34 mm, relief 8 mm; identical constants);
  * the robot (arm, wrist camera, gripper, pads, stand) is hidden, so only the world is seen;
  * the depth is turned into (relief, normal) tiles and the (d, sx, sy) canvas exactly as the n0geom recipe's stage 0
    (depth_to_tiles and canvas() copied verbatim: contact d plus UniVTac's shear, a Poisson solve of the penetration
    field with phi = 0 on the pad boundary and the global gain 0.2522).
Twin specifics (probed on the composed scene):
  * pads rq_left_pad / rq_right_pad: collision boxes 22 x 37.5 mm, inner face at y = -6.6 mm in the pad frame with
    outward normal -y (the left pad frame is rotated 180 deg about z, so one local spec serves both pads); the pad
    spans z = 0..37.5 mm along the tool axis -> camera at (0, -0.0066 + 0.0283, 0.01875) looking along -y_pad, image
    x along the pad's long axis (z_pad);
  * the scene's object collision geoms are invisible (group 3, alpha 0): they are made opaque for the gel pass and
    only group 3 + flexes are drawn, i.e. the gel cameras see the COLLISION geometry the pads actually touch
    (LIBERO drew robosuite's collision group 0);
  * world frame = robot base frame (ur5_base at the origin, identity rotation), so gel poses are base-frame poses.
"""
from __future__ import annotations

import numpy as np

H, W, FX, CX, CY = 240, 320, 320.0, 160.0, 120.0
NEAR, FAR, RELIEF_M = 0.024, 0.034, 0.008
SHEAR_GAIN = 0.2522
CAM_BACK = 0.0283
FOVY = float(np.degrees(2 * np.arctan(CY / FX)))
PAD_FACE_Y = -0.0066
PAD_CENTRE_Z = 0.01875
CAM_POS = (0.0, PAD_FACE_Y + CAM_BACK, PAD_CENTRE_Z)
CAM_QUAT = (-0.5, 0.5, 0.5, 0.5)          # wxyz: camera -z = -y_pad (out through the face), camera x = z_pad
GELS = (("rq_left_pad", "gel_left"), ("rq_right_pad", "gel_right"))
ROBOT_ROOTS = ("ur5_base", "robot_stand")
HIDDEN_GROUP = 5


def build_gel_model(task):
    """Compose the task scene, add the two gel cameras, hide the robot, make object collision geoms opaque.
    Returns (model, data, info, gel_cam_ids, scene_option)."""
    import mujoco
    from twingen import scene as S
    xml, _ = S.compose_scene(task)
    spec = mujoco.MjSpec.from_string(xml)
    for body, cam in GELS:
        c = spec.body(body).add_camera()
        c.name = cam
        c.pos = CAM_POS
        c.quat = CAM_QUAT
        c.fovy = FOVY
    m = spec.compile()
    info = S.analyze(m, task)          # before the group changes: analyze finds robot geoms by group
    B = mujoco.mjtObj.mjOBJ_BODY
    roots = {mujoco.mj_name2id(m, B, n) for n in ROBOT_ROOTS}
    assert -1 not in roots

    def in_robot(b):
        while b > 0:
            if b in roots:
                return True
            b = m.body_parentid[b]
        return False

    n_hidden = n_opaque = 0
    for g in range(m.ngeom):
        if in_robot(m.geom_bodyid[g]):
            m.geom_group[g] = HIDDEN_GROUP
            n_hidden += 1
        elif m.geom_group[g] == 3 and m.geom_rgba[g][3] < 1.0:
            m.geom_rgba[g][3] = 1.0
            n_opaque += 1
    data = mujoco.MjData(m)
    cams = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam) for _, cam in GELS]
    assert min(cams) >= 0
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[3] = 1
    opt.flexgroup[:] = 1
    opt.sitegroup[:] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_FLEXSKIN] = 1 if getattr(task, "render_flex", True) else 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_FLEXEDGE] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_FLEXVERT] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_FLEXFACE] = 0
    assert m.vis.map.znear * m.stat.extent < NEAR, "near clip beyond the gel band"
    return m, data, info, cams, opt, dict(hidden_robot_geoms=n_hidden, opaque_collision_geoms=n_opaque)


def cv_pose(data, cid):
    """OpenCV camera pose (x right, y down, z forward) of camera cid: position, wxyz quaternion, rotation."""
    import mujoco
    Rcv = data.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, Rcv.ravel())
    return data.cam_xpos[cid].copy(), q, Rcv


def depth_to_tiles(z):
    """planar depth [H,W] metres -> relief + normals tiles [4,128,128] (UniVTAC conventions).  Verbatim copy of
    libero_gel_smoke.depth_to_tiles."""
    import cv2
    hit = np.isfinite(z) & (z >= NEAR) & (z < FAR)
    sd = np.where(hit, z - FAR, RELIEF_M)
    relief = np.clip(sd / RELIEF_M, -1, 1).astype(np.float32)
    v, u = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
    X = (u - CX) / FX * z; Y = (v - CY) / FX * z
    P = np.stack([X, Y, z], -1)
    dx = np.zeros_like(P); dy = np.zeros_like(P)
    dx[:, :-1] = P[:, 1:] - P[:, :-1]; dy[:-1] = P[1:] - P[:-1]
    n = np.cross(dx, dy)
    bad = (np.abs(dx[..., 2]) > 1e-3) | (np.abs(dy[..., 2]) > 1e-3) | ~hit
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    n = np.where((n[..., 2:3] > 0), -n, n)          # face the camera: n_z < 0
    n[bad] = 0
    out = [cv2.resize(relief, (128, 128), interpolation=cv2.INTER_AREA)]
    nr = np.stack([cv2.resize(n[..., k].astype(np.float32), (128, 128), interpolation=cv2.INTER_AREA) for k in range(3)], -1)
    nr /= np.linalg.norm(nr, axis=-1, keepdims=True) + 1e-12
    nr[np.linalg.norm(nr, axis=-1) < 0.5] = 0
    out += [nr[..., k] for k in range(3)]
    return np.stack(out).astype(np.float16), hit.mean()


def canvas(tile):
    """(d, sx, sy) canvas [3,128,128] f16 from a tile -- verbatim libero_gel_smoke.canvas (UniVTac construction)."""
    from scipy.fft import dstn, idstn
    relief, nz = tile[0].astype(np.float32), tile[3].astype(np.float32)
    a = np.clip(np.clip(-relief, 0, 1) * np.clip(-nz, 0, 1), 0, 1)
    d = 2 * a - 1
    pen = np.clip(-relief, 0, 1)
    n = pen.shape[0]; k = np.arange(1, n + 1)
    lam = 2 * np.cos(np.pi * k / (n + 1)) - 2
    phi = idstn(dstn(pen, type=1, norm="ortho") / (lam[:, None] + lam[None, :]), type=1, norm="ortho")
    uy, ux = np.gradient(phi)
    gate = a > 0.05
    sx = np.where(gate, np.clip(ux * SHEAR_GAIN, -1, 1), -1); sy = np.where(gate, np.clip(uy * SHEAR_GAIN, -1, 1), -1)
    return np.stack([d, sx, sy]).astype(np.float16)


def contact_d(tile):
    """Channel d of libero_gel_smoke.canvas(tile) (its first lines, verbatim), f16; the shear solve is skipped
    because LIBERO's stage 0 discarded sx, sy."""
    relief, nz = tile[0].astype(np.float32), tile[3].astype(np.float32)
    a = np.clip(np.clip(-relief, 0, 1) * np.clip(-nz, 0, 1), 0, 1)
    d = 2 * a - 1
    return d.astype(np.float16)
