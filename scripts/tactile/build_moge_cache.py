#!/usr/bin/env python3
"""Cache MoGe-3 gel-frame geometry for the 4DTac stage-1 renderer (the main path).

Runs in the SEPARATE MoGe venv: MoGe needs numpy>=2 while
flexpi pins 1.26.4, so the two cannot share an interpreter.

What this caches, and why it is not simply "MoGe features"
-----------------------------------------------------------
The claim 4DTac makes is that tactile response is determined by local contact
geometry. Stage 0 demonstrates that with privileged meshes. For stage 1 to be a
*3D* method rather than an appearance method, the renderer's input has to be
geometry expressed **relative to the pads** -- the same coordinate change stage 0
performs, applied to estimated geometry instead of meshes.

So for each view we run MoGe-3, take its metric pointmap and normals, transform
them into each gel's frame, and pool onto a token grid. What lands on disk is, per
token, a mean position and mean normal **in the gel frame** plus a validity
fraction. A frozen 2D encoder cannot produce that, and it is exactly the quantity
the oracle computes exactly.

Critically this is NOT the failed ``tactile_geom`` approach. That rasterised head
depth onto the pad and asked it to be the relief -- which it cannot be, since the
pad subtends ~6.4 px and is occluded at contact (measured |corr| 0.029 with truth).
Here the geometry is a *representation of the scene near the gripper*, not a claimed
measurement of the imprint; the renderer learns the map from it.

Extrinsics -- both validated, neither assumed
---------------------------------------------
head   per task, from the CameraCfg blocks in UniVTAC/envs/<task>.py. Two of the
       eight tasks override the default, and using the default everywhere displaces
       the FK-projected pad centre by a mean 56 px.
wrist  derived from the robot USD and validated by projecting known object poses
       into the wrist image: objects land at u ~ cx (the camera is mounted along
       the gripper axis) and track vertically as they recede. The frame is anchored
       on the gel MIDPOINT, which is invariant to symmetric finger travel -- using
       one pad instead leaves a gripper-opening-dependent error of 50-130 px.

Output  moge_tac/episode_%06d.npy   [T, 2, 2, 196, 7] f16
        axes: time, gel, view, token, (xyz gel-frame, normal xyz, valid-fraction)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import av
import numpy as np
import torch

GRID = 14                  # token grid per view -> 196 tokens
CH = 7                     # 3 position + 3 normal + 1 validity
CROP = 96                  # FK-centred window on the HEAD pointmap
# Range gate, PER VIEW. These are not the same number, and the reason is measured:
# gating the wrist at 300 mm keeps exactly ZERO tokens, because the wrist camera
# looks past the gripper and its nearest pixel over a whole episode is 0.677 m. Its
# contribution is the approach scene -- the object before and during the reach --
# not geometry at the pad, so it gets a range that actually contains something.
# head: a metric gate in metres. wrist: None, because a metric gate is meaningless
# there -- MoGe places the wrist scene at 4-5 m when the camera is 10-30 cm from the
# object, and gating at 1.5 m kept 0.9% of tokens. What survives in that view is
# SHAPE, not scale, so the wrist branch is normalised per frame by its own median
# radius and carries scale-free structure in the gel frame's orientation.
RANGE_M = (0.30, None)
POS_NORM = (0.10, 0.50)    # per-view position normaliser, matched to the range

# MoGe-3's metric head is unreliable on these synthetic renders: the fitted per-task
# scale spans 0.389 to 2.727 and the relative std AFTER correction is 0.462. So the
# correction below is the best available estimate, not a fix, and the renderer must
# tolerate a residual scale error of roughly +-46%. This is why the representation
# is range-gated and normalised rather than used as raw millimetres.
MOGE_SCALE = {"grasp_classify": 0.389, "insert_HDMI": 2.727, "insert_hole": 1.283,
              "insert_tube": 1.160, "lift_bottle": 1.479, "lift_can": 1.311,
              "pull_out_key": 1.275, "put_bottle_in_shelf": 1.944}
GELS = 2

_BASE = dict(pos=(0.554, 1.0, 0.150), rot=(0.0, 0.0, 0.707, 0.707), fx=346.4286)
HEAD_CAMS = {
    "grasp_classify": dict(pos=(1.0, 0.0, 0.15), rot=(0.5, 0.5, 0.5, 0.5), fx=333.3333),
    "insert_HDMI":    dict(pos=(0.74, 0.0, 0.066), rot=(0.512, 0.512, 0.487, 0.487),
                           fx=333.3333),
}
# Midpoint-frame -> wrist camera, in the USD (OpenGL) convention. Constant because
# both the camera and the midpoint frame are rigid to the hand.
WRIST_R = np.array([[0.0, 0.0113, -0.9999],
                    [0.0, -0.9999, -0.0113],
                    [-1.0, 0.0, 0.0]])
WRIST_T = np.array([0.00097, -0.04281, -0.05568])
TASKS = ["grasp_classify", "insert_HDMI", "insert_hole", "insert_tube",
         "lift_can", "pull_out_key", "lift_bottle", "put_bottle_in_shelf"]


def quat_to_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def decode(path: Path) -> np.ndarray:
    with av.open(str(path)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def project_gel_midpoint(gel_pose, cam, W, H):
    """[T,14] -> [T,2] pixel centres of the pad midpoint in the head view."""
    mid = (gel_pose[:, 0:3] + gel_pose[:, 7:10]) * 0.5
    R = quat_to_R(np.asarray(cam["rot"])) @ np.diag([1.0, -1.0, -1.0])
    p = (mid - np.asarray(cam["pos"])) @ R
    z = np.maximum(p[:, 2], 1e-6)
    return np.stack([p[:, 0] / z * cam["fx"] + W * 0.5,
                     p[:, 1] / z * cam["fx"] + H * 0.5], axis=1)


def head_cam_to_world(cam: dict) -> tuple[np.ndarray, np.ndarray]:
    """-> (R, t) mapping OpenCV camera coords to world. MoGe emits OpenCV points."""
    R_gl = quat_to_R(np.asarray(cam["rot"]))
    return R_gl @ np.diag([1.0, -1.0, -1.0]), np.asarray(cam["pos"])


def wrist_cam_to_world(pose_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame OpenCV-camera -> world for the wrist, from FK gel poses alone."""
    R_mid = quat_to_R(pose_t[3:7])                       # left gel orientation
    mid = (pose_t[0:3] + pose_t[7:10]) * 0.5
    # midpoint -> camera (GL) is (WRIST_R, WRIST_T); invert it, then GL -> CV.
    R_cam_mid = WRIST_R.T
    t_cam_mid = -R_cam_mid @ WRIST_T
    R_gl = R_mid @ R_cam_mid
    t = mid + R_mid @ t_cam_mid
    return R_gl @ np.diag([1.0, -1.0, -1.0]), t


def pool_to_grid(pts_gel, nrm_gel, mask, norm=0.10, grid=GRID):
    """[H,W,3],[H,W,3],[H,W] -> [grid*grid, 7] mean position, mean normal, validity.

    `mask` must already exclude both MoGe's own invalid pixels and geometry outside
    RANGE_M of the pad -- pooling the whole frame puts the room in the average and
    swamps the contact neighbourhood.
    """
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="flexpi/data/univtac_lerobot")
    ap.add_argument("--ckpt", default="flexpi/checkpoints/moge-3-vitl/model.pt")
    ap.add_argument("--out-dir", default="moge_tac")
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--resolution-level", type=int, default=7)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    from moge.model.v3 import MoGeModel
    model = MoGeModel.from_pretrained(a.ckpt).to(a.device).eval()

    @torch.no_grad()
    def infer(frames: np.ndarray):
        """[N,H,W,3] uint8 RGB -> (points [N,H,W,3] cam-frame m, normals, mask)."""
        P, N_, M = [], [], []
        for i in range(0, len(frames), a.batch):
            x = torch.from_numpy(frames[i:i + a.batch]).to(a.device)
            x = x.permute(0, 3, 1, 2).float() / 255.0
            o = model.infer(x, refine_steps=3, apply_mask=True, use_fp16=True,
                            resolution_level=a.resolution_level)
            P.append(o["points"].float().cpu().numpy())
            N_.append(o["normal"].float().cpu().numpy())
            M.append(o["mask"].cpu().numpy())
        return np.concatenate(P), np.concatenate(N_), np.concatenate(M)

    for task in a.tasks:
        root = Path(a.data_root) / f"univtac_{task}_lerobot"
        if not root.is_dir():
            continue
        cam = HEAD_CAMS.get(task, _BASE)
        R_hw, t_hw = head_cam_to_world(cam)
        dst = root / a.out_dir
        dst.mkdir(parents=True, exist_ok=True)
        eps = sorted(int(p.stem.split("_")[1])
                     for p in (root / "gel_pose").glob("episode_*.npy"))
        if a.limit:
            eps = eps[: a.limit]
        eps = [e for i, e in enumerate(eps) if i % a.num_shards == a.shard]

        for i, ep in enumerate(eps):
            pose = np.load(root / "gel_pose" / f"episode_{ep:06d}.npy").astype(np.float64)
            head = decode(root / "videos" / "chunk-000" /
                          "observation.images.cam_high" / f"episode_{ep:06d}.mp4")
            wrist = decode(root / "videos" / "chunk-000" /
                           "observation.images.cam_left_wrist" / f"episode_{ep:06d}.mp4")
            T = min(len(pose), len(head), len(wrist))
            hp, hn, hm = infer(head[:T])
            wp, wn, wm = infer(wrist[:T])
            sc = MOGE_SCALE.get(task, 1.307)
            hp, wp = hp * sc, wp * sc
            uv = project_gel_midpoint(pose[:T], cam, head.shape[2], head.shape[1])

            out = np.zeros((T, GELS, 2, GRID * GRID, CH), np.float32)
            for t in range(T):
                Rw_w, tw_w = wrist_cam_to_world(pose[t])
                # HEAD: restrict the pointmap to the FK-projected gripper window.
                # The crop is taken AFTER inference so MoGe still sees the full
                # frame and its output stays in the real camera's frame.
                H_i, W_i = hm[t].shape
                cu = int(np.clip(uv[t, 0], CROP // 2, W_i - CROP // 2))
                cv_ = int(np.clip(uv[t, 1], CROP // 2, H_i - CROP // 2))
                sl = (slice(cv_ - CROP // 2, cv_ + CROP // 2),
                      slice(cu - CROP // 2, cu + CROP // 2))
                views = [(hp[t][sl], hn[t][sl], hm[t][sl], R_hw, t_hw),
                         (wp[t], wn[t], wm[t], Rw_w, tw_w)]
                for v, (pts, nrm, msk, Rcw, tcw) in enumerate(views):
                    pw = np.nan_to_num(pts, nan=0.0, posinf=0.0, neginf=0.0) @ Rcw.T + tcw
                    nw = np.nan_to_num(nrm, nan=0.0, posinf=0.0, neginf=0.0) @ Rcw.T
                    ok = np.asarray(msk, bool) & np.isfinite(pts).all(-1)
                    for g in range(GELS):
                        Rg = quat_to_R(pose[t, g * 7 + 3: g * 7 + 7])
                        tg = pose[t, g * 7: g * 7 + 3]
                        pg = (pw - tg) @ Rg
                        if RANGE_M[v] is None:
                            r = np.linalg.norm(pg, axis=-1)
                            med = np.median(r[ok]) if ok.any() else 1.0
                            pg = pg / max(med, 1e-6)          # scale-free
                            near = ok
                            norm = 1.0
                        else:
                            near = ok & (np.linalg.norm(pg, axis=-1) < RANGE_M[v])
                            norm = POS_NORM[v]
                        out[t, g, v] = pool_to_grid(pg, nw @ Rg, near, norm)
            np.save(dst / f"episode_{ep:06d}.npy", out.astype(np.float16))
            if i % 5 == 0:
                print(f"[{task}] shard {a.shard} {i+1}/{len(eps)} ep{ep} T={T}", flush=True)
        print(f"DONE {task} shard {a.shard}: {len(eps)} episodes -> {dst}", flush=True)


if __name__ == "__main__":
    main()
