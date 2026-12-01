#!/usr/bin/env python
"""Online pseudo-tactile builder for the real-robot checkpoints: builds, per control frame, exactly the tactile inputs
the model was trained on (numpy only; flexpi is used for causal_features when importable).

Training-time construction (offline): twin_stage0.py (gel_pose [T, 14]: OpenCV gel-camera poses in the robot base
frame, left pad then right pad, xyz + wxyz) and twin_moge_tac.py (moge_tac [T, gel 2, view 2, 196, 7]: the stored
MoGe-3 depth of both 512x512 crops back-projected and pooled to 14x14 cells in each gel-camera frame -- head view = a
182 px window of cam_high around the projected gel midpoint, depth x the per-task head scale, points within 0.30 m,
positions / 0.10; wrist view = the full cam_left_wrist frame at stride 2, positions / the per-frame median radius).
tactile_cond [26] = gel_pose ++ causal_features(gel-pose history)[-1] (flexpi.models.visual_tactile_encoder).

Online, everything follows from what the deployment already has each frame:
  * the 8-D policy state ([pinch_pos + p_off, rotvec(R_pinch @ R_fix), +0.042*open, -0.042*open],
    open = clip(1 - driver/0.80, 0, 1)) -> pinch pose + Robotiq driver angle -> gel-camera poses through the twin's
    gripper linkage (table in tactile_kin.npz, built by twin_tactile_kin.py) and the wrist-camera pose (rigid in the
    pinch frame);
  * the MoGe-3 depth (uint16 mm, 512x512) of the two crops (real/robot/moge_depth.py).
The camera poses in tactile_kin.npz are those of the twin the training data was rendered in.

  tb = TwinTactileOnline("tactile_kin.npz", "camera_intrinsics.json", head_scale=<the task's value in moge_scale.json>)
  tb.reset()                                   # at every episode start (the causal features run over the episode)
  every control frame at 20 Hz:  tb.observe(state8)          # keeps the gel-pose history (also between re-plans)
  at a re-plan:                   x = tb.build(depth_head_mm, depth_wrist_mm)
      -> x["tactile_vis"] [1, 1, 2, 392, 7] float32, x["tactile_cond"] [1, 1, 26] float32
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

GRID, CH = 14, 7
CROP = 182
RANGE_HEAD = 0.30
POS_NORM_HEAD = 0.10
STRIDE_WRIST = 2
FINGER_STATE_MAX = 0.042

try:                                            # the deploy env has flexpi: use the model package's own functions
    from flexpi.models.visual_tactile_encoder import causal_features, collapse_gel_axis   # noqa: F401
except Exception:                               # verbatim copies (flexpi/src/flexpi/models/visual_tactile_encoder.py)
    def causal_features(pose: np.ndarray) -> np.ndarray:
        sep = np.linalg.norm(pose[:, 0:3] - pose[:, 7:10], axis=1)
        dsep = np.diff(sep, prepend=sep[:1])
        sep_min = np.minimum.accumulate(sep)
        sep_max = np.maximum.accumulate(sep)
        ema = []
        for tau in (2.0, 8.0, 32.0):
            a = 1.0 / tau
            e = np.empty_like(sep)
            acc = sep[0]
            for i, v in enumerate(sep):
                acc += a * (v - acc)
                e[i] = acc
            ema.append(e)
        d_ema2 = np.diff(ema[0], prepend=ema[0][:1])
        t_norm = np.clip(np.arange(len(sep)) / 100.0, 0.0, 2.0)
        since_min = np.arange(len(sep)) - np.maximum.accumulate(
            np.where(sep <= sep_min + 1e-12, np.arange(len(sep)), 0))
        mid = (pose[:, 0:3] + pose[:, 7:10]) * 0.5
        dmid = np.linalg.norm(np.diff(mid, axis=0, prepend=mid[:1]), axis=1)
        return np.stack([sep * 10, dsep * 100, sep_min * 10, (sep - sep_min) * 100,
                         sep_max * 10, ema[0] * 10, ema[1] * 10, ema[2] * 10,
                         d_ema2 * 100, t_norm, since_min / 50.0,
                         dmid * 100], axis=1).astype(np.float32)

    def collapse_gel_axis(vis: np.ndarray) -> np.ndarray:
        if vis.ndim == 5:
            return vis.transpose(0, 2, 1, 3, 4).reshape(vis.shape[0], vis.shape[2], -1, vis.shape[4])
        return vis


# ── geometry helpers (verbatim twingen/scripts/twin_moge_tac.py) ─────────────
def q2R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def backproject(z, fx, fy, cx, cy, u0=0, v0=0):
    h, w = z.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    return np.stack([(u + u0 - cx) / fx * z, (v + v0 - cy) / fy * z, z], -1)


def normals(P, ok):
    dx = np.zeros_like(P); dy = np.zeros_like(P)
    dx[:, :-1] = P[:, 1:] - P[:, :-1]; dy[:-1] = P[1:] - P[:-1]
    n = np.cross(dx, dy)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    n[n[..., 2] > 0] *= -1
    okn = ok.copy(); okn[:, :-1] &= ok[:, 1:]; okn[:-1] &= ok[1:]; okn[:, -1] = False; okn[-1] = False
    return n, okn


def pool_to_grid(pts_gel, nrm_gel, mask, norm, grid=GRID):
    H, W = mask.shape
    hs, ws = H // grid, W // grid
    p = pts_gel[:hs * grid, :ws * grid].reshape(grid, hs, grid, ws, 3)
    n = nrm_gel[:hs * grid, :ws * grid].reshape(grid, hs, grid, ws, 3)
    m = mask[:hs * grid, :ws * grid].reshape(grid, hs, grid, ws).astype(np.float32)
    cnt = m.sum(axis=(1, 3))
    w = m[..., None]
    pm = (p * w).sum(axis=(1, 3)) / np.maximum(cnt[..., None], 1.0)
    nm = (n * w).sum(axis=(1, 3)) / np.maximum(cnt[..., None], 1.0)
    nm /= np.maximum(np.linalg.norm(nm, axis=-1, keepdims=True), 1e-9)
    frac = cnt / float(hs * ws)
    out = np.concatenate([pm / norm, nm, frac[..., None]], axis=-1)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).reshape(grid * grid, CH)


def project(pw, R, t, K):
    pc = (pw - t) @ R
    z = np.maximum(pc[..., 2], 1e-6)
    return pc[..., 0] / z * K["fx"] + K["cx"], pc[..., 1] / z * K["fy"] + K["cy"], pc[..., 2]


def episode_tokens(Dh, Dw, gp, wp, Rh, th, K, scale):
    """Verbatim twin_moge_tac.episode_tokens: Dh, Dw [T,512,512] uint16 mm; gp [T,14]; wp [T,7] -> [T,2,2,196,7] f16."""
    T = len(gp)
    Kh, Kw = K["cam_high"], K["cam_left_wrist"]
    H_i, W_i = Dh.shape[1:]
    out = np.zeros((T, 2, 2, GRID * GRID, CH), np.float32)
    mid = (gp[:, 0:3] + gp[:, 7:10]) * 0.5
    uh, vh, _ = project(mid, Rh, th, Kh)
    for t in range(T):
        cu = int(np.clip(uh[t], CROP // 2, W_i - CROP // 2)); cv = int(np.clip(vh[t], CROP // 2, H_i - CROP // 2))
        u0, v0 = cu - CROP // 2, cv - CROP // 2
        zh = Dh[t, v0:v0 + CROP, u0:u0 + CROP].astype(np.float32) * (scale / 1000.0)
        okh = (zh > 0.01) & (zh < 10.0)
        Ph = backproject(zh, Kh["fx"], Kh["fy"], Kh["cx"], Kh["cy"], u0, v0)
        Nh, okh = normals(Ph, okh)
        zw = Dw[t, ::STRIDE_WRIST, ::STRIDE_WRIST].astype(np.float32) / 1000.0
        okw = (zw > 0.005) & (zw < 10.0)
        Pw = backproject(zw, Kw["fx"] / STRIDE_WRIST, Kw["fy"] / STRIDE_WRIST, Kw["cx"] / STRIDE_WRIST, Kw["cy"] / STRIDE_WRIST)
        Nw, okw = normals(Pw, okw)
        Rw, tw = q2R(wp[t, 3:7]), wp[t, 0:3]
        for vi, (P, N, ok, Rc, tc) in enumerate(((Ph, Nh, okh, Rh, th), (Pw, Nw, okw, Rw, tw))):
            pw_ = P @ Rc.T + tc
            nw_ = N @ Rc.T
            for g in range(2):
                Rg = q2R(gp[t, g * 7 + 3: g * 7 + 7]); tg = gp[t, g * 7: g * 7 + 3]
                pg = (pw_ - tg) @ Rg
                if vi == 0:
                    near = ok & (np.linalg.norm(pg, axis=-1) < RANGE_HEAD)
                    out[t, g, vi] = pool_to_grid(pg, nw_ @ Rg, near, POS_NORM_HEAD)
                else:
                    r = np.linalg.norm(pg, axis=-1)
                    med = np.median(r[ok]) if ok.any() else 1.0
                    out[t, g, vi] = pool_to_grid(pg / max(med, 1e-6), nw_ @ Rg, ok, 1.0)
    return out.astype(np.float16)


# ── kinematics ───────────────────────────────────────────────────────────────
def rotvec2R(r):
    th = float(np.linalg.norm(r))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(r, float) / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def R2q(R):
    """rotation matrix -> unit quaternion wxyz, EXACTLY MuJoCo's mju_mat2Quat (the largest component is positive).
    The quaternion components enter tactile_cond raw, so q and -q are different inputs to the renderer: stage 0
    wrote mju_mat2Quat's sign, and this must reproduce it."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2; q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2; q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2; q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2; q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q); q /= np.linalg.norm(q)
    return q


class TwinTactileOnline:
    def __init__(self, kin_path, intrinsics, head_scale: float):
        k = np.load(kin_path)
        self.drv, self.gel_p, self.gel_q = k["driver"], k["gel_p"], k["gel_q"]
        self.wrist_in_pinch = k["wrist_in_pinch"]
        f = k["fixed_in_base"]
        self.Rh, self.th = q2R(f[3:7]), f[0:3]
        self.p_off, self.R_fix, self.driver_closed = k["p_off"], k["R_fix"], float(k["driver_closed"])
        K = json.load(open(intrinsics)) if isinstance(intrinsics, (str, Path)) else intrinsics
        self.K = {c: {kk: float(K[c][kk]) for kk in ("fx", "fy", "cx", "cy")} for c in ("cam_high", "cam_left_wrist")}
        self.head_scale = float(head_scale)
        self.reset()

    def reset(self):
        self.hist = []
        self._last = None

    def pinch(self, state8):
        s = np.asarray(state8, float)
        R = rotvec2R(s[3:6]) @ self.R_fix.T
        open_frac = float(np.clip(s[6] / FINGER_STATE_MAX, 0.0, 1.0))
        return s[0:3] - self.p_off, R, (1.0 - open_frac) * self.driver_closed

    def poses(self, state8):
        """-> gel_pose [14] (left, right; xyz + wxyz, OpenCV, base frame), wrist-camera pose [7]."""
        pp, Rp, drv = self.pinch(state8)
        d = float(np.clip(drv, self.drv[0], self.drv[-1]))
        i = int(np.clip(np.searchsorted(self.drv, d) - 1, 0, len(self.drv) - 2)); a = (d - self.drv[i]) / max(self.drv[i + 1] - self.drv[i], 1e-12)
        gp = np.zeros(14)
        for g in range(2):
            pl = (1 - a) * self.gel_p[i, g] + a * self.gel_p[i + 1, g]
            q1, q2 = self.gel_q[i, g], self.gel_q[i + 1, g] * np.sign(np.dot(self.gel_q[i, g], self.gel_q[i + 1, g]) + 1e-12)
            ql = (1 - a) * q1 + a * q2; ql /= np.linalg.norm(ql)
            gp[g * 7: g * 7 + 3] = pp + Rp @ pl
            gp[g * 7 + 3: g * 7 + 7] = R2q(Rp @ q2R(ql))
        w = self.wrist_in_pinch
        wp = np.r_[pp + Rp @ w[0:3], R2q(Rp @ q2R(w[3:7]))]
        return gp.astype(np.float32), wp.astype(np.float32)

    def observe(self, state8):
        """Call once per control frame (20 Hz, the dataset rate) from the episode start."""
        gp, wp = self.poses(state8)
        self.hist.append(gp); self._last = (gp, wp)
        return gp

    def tokens(self, depth_head_mm, depth_wrist_mm, gp=None, wp=None):
        if gp is None:
            gp, wp = self._last
        return episode_tokens(np.asarray(depth_head_mm)[None], np.asarray(depth_wrist_mm)[None], np.asarray(gp, np.float64)[None],
                              np.asarray(wp, np.float64)[None], self.Rh, self.th, self.K, self.head_scale)[0]

    def cond(self):
        H = np.stack(self.hist).astype(np.float32)
        return np.concatenate([H[-1], causal_features(H)[-1]]).astype(np.float32)

    def build(self, depth_head_mm, depth_wrist_mm):
        assert self.hist, "observe(state) first"
        tok = self.tokens(depth_head_mm, depth_wrist_mm)                       # [2 gel, 2 view, 196, 7] f16
        vis = collapse_gel_axis(tok[None].astype(np.float32))                  # [1, 2 view, 392, 7]
        return {"tactile_vis": vis[None], "tactile_cond": self.cond()[None, None], "tactile_geom": {},
                "gel_pose": self._last[0], "wrist_cam_pose": self._last[1], "tokens": tok}
