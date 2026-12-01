#!/usr/bin/env python3
"""Frozen MoGe-3 -> (a) pseudo-depth for the pointmap stream, (b) gel geometry.

Runs in the SEPARATE `envs/moge` venv: MoGe requires numpy>=2 while Flex-pi pins
1.26.4, so the two cannot share an interpreter. Running it offline is also the
right call on cost -- MoGe-3 is ~180ms/image, which would dominate training if
called per step. Flex-pi already establishes this pattern in
`scripts/da3_depth/label_depth.py`.

Two outputs per episode:

1. ``videos/chunk-000/observation.depth_ffv1.<cam>/episode_%06d.mkv``
   uint16 millimetres, FFV1/gray16le -- the exact codec `depth_codec.py` reads.
   This is PER CAMERA and needs no extrinsics, because Flex-pi's PointmapEncoder
   unprojects in camera frame with that camera's K. So the existing pointmap
   stream runs on pseudo-depth with zero further work.

2. ``tactile_geom/episode_%06d.npy``  [T, n_gel, 4, 128, 128] float16
   (signed distance along the gel normal, surface normal xyz) sampled on a
   NOMINAL gel grid placed by the recorded gel pose. This is the cached
   geometry the trained delta/response heads consume.

Extrinsics, stated plainly
--------------------------
Output (1) needs none. Output (2) needs a camera->world transform, and only the
HEAD camera has one we can know: UniVTac's `_base_task.py` pins it at
pos=(0.554, 1.0, 0.150), rot=(0, 0, 0.707, 0.707), convention="opengl". The
WRIST camera is mounted inside a USD asset whose offset is not in the released
repo, so it is NOT used for the gel query here. The fusion below is written for
a list of views, so adding the wrist camera later is a config change once its
offset is measured (or calibrated by registering its cloud to the head's).
"""
from __future__ import annotations

import argparse, json, subprocess, sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

TILE = 128
GELS = ["left_gsmini", "right_gsmini"]
# Gel pad physical extent (GelSight Mini sensing area ~18.6 x 14.3 mm). The grid
# spans this in the gel's tangent plane.
GEL_EXTENT_M = (0.0186, 0.0143)
# The geometry channel is LOCAL RELIEF, not absolute signed distance.
#
# Why: MoGe-3's metric head is trained on real imagery and is ~25% short on
# UniVTac's synthetic renders (see calibrate_moge_scale.py). At ~1m working
# distance that is ~25cm of absolute error -- vastly larger than the ~6mm of
# gel penetration we care about, so an absolute signed distance saturates any
# sensible clip and the channel becomes a constant. That is a silent failure.
#
# What a gel response actually depends on is the SHAPE of the surface across
# the pad, not its absolute distance from the camera. So we subtract the
# per-(frame, gel) median distance and keep the residual. That is invariant to
# any global scale or offset error in MoGe's depth, which is exactly the error
# it has. RELIEF_M sets the range of surface variation the channel resolves.
RELIEF_M = 0.006          # ~ the observed max gel penetration (6.3mm)
# Retained for the absolute-proximity channel, which is coarse on purpose.
PROXIMITY_M = 0.15

HEAD_POS = np.array([0.554, 1.0, 0.150], np.float64)
HEAD_QUAT_WXYZ = np.array([0.0, 0.0, 0.707, 0.707], np.float64)


def quat_to_R(q):
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], axis=-1).reshape(*q.shape[:-1], 3, 3)


def head_cam_to_world():
    """OpenGL (-Z fwd, +Y up) -> OpenCV (+Z fwd, +Y down), which is MoGe's frame."""
    R_gl = quat_to_R(HEAD_QUAT_WXYZ)
    R_cv = R_gl @ np.diag([1.0, -1.0, -1.0])
    T = np.eye(4)
    T[:3, :3] = R_cv
    T[:3, 3] = HEAD_POS
    return T


def gel_grid_world(gel_pose: np.ndarray) -> np.ndarray:
    """gel_pose [7] (pos + quat wxyz) -> [TILE, TILE, 3] world points on the pad.

    The pad's local +Z is taken as the contact normal; the grid spans its local
    x/y by GEL_EXTENT_M. Returns the grid, plus the world-frame normal.
    """
    R = quat_to_R(gel_pose[3:])
    t = gel_pose[:3]
    ys = np.linspace(-GEL_EXTENT_M[1] / 2, GEL_EXTENT_M[1] / 2, TILE)
    xs = np.linspace(-GEL_EXTENT_M[0] / 2, GEL_EXTENT_M[0] / 2, TILE)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    local = np.stack([gx, gy, np.zeros_like(gx)], -1)          # [T,T,3]
    world = local @ R.T + t
    normal = R[:, 2]
    return world, normal


class DepthWriter:
    """Stream uint16 mm frames into an FFV1/gray16le mkv (what depth_codec reads)."""

    def __init__(self, path: Path, w: int, h: int, fps: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo",
             "-pix_fmt", "gray16le", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
             "-an", "-vcodec", "ffv1", "-level", "3", "-g", "1", str(path)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.path = path

    def write(self, frame_u16: np.ndarray):
        self.p.stdin.write(np.ascontiguousarray(frame_u16, np.uint16).tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError(f"ffv1 encode failed {self.path}: "
                               f"{self.p.stderr.read().decode()[-1200:]}")


@torch.no_grad()
def process_episode(model, h5_path: Path, out: Path, ep: int, fps: int,
                    device: str, batch: int, max_depth_m: float,
                    scale: float = 1.0, res_level: int = 7):
    with h5py.File(h5_path, "r") as f:
        T = int(f["/step"].shape[0])
        gel_poses = {g: f[f"/tactile/{g}/pose"][:].astype(np.float64) for g in GELS}
        rgb = {}
        for src, dst in (("head", "cam_high"), ("wrist", "cam_left_wrist")):
            raw = f[f"/observation/{src}/rgb"][:]
            rgb[dst] = np.stack([
                cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for b in raw])

    H, W = rgb["cam_high"].shape[1:3]
    writers = {c: DepthWriter(
        out / "videos" / "chunk-000" / f"observation.depth_ffv1.{c}" /
        f"episode_{ep:06d}.mkv", W, H, fps) for c in rgb}

    T_cw = head_cam_to_world()
    R_wc, t_wc = T_cw[:3, :3].T, T_cw[:3, 3]      # world -> cam
    geom = np.zeros((T, len(GELS), 4, TILE, TILE), np.float32)

    head_points = np.zeros((T, H, W, 3), np.float32)
    head_normals = np.zeros((T, H, W, 3), np.float32)
    head_mask = np.zeros((T, H, W), bool)

    for cam, frames in rgb.items():
        for s in range(0, T, batch):
            chunk = frames[s:s + batch]
            x = torch.from_numpy(chunk[..., ::-1].copy()).to(device)      # BGR->RGB
            x = x.permute(0, 3, 1, 2).float() / 255.0
            # fp16 + resolution_level 7: measured 1.9x faster than the fp32 /
            # level-9 default, and shifts median depth by only ~1.6%. SSR is
            # kept at the designed 3 refinement steps. MoGe forces fp32 for
            # log-z voxel binning internally regardless, so fp16 is safe here.
            o = model.infer(x, refine_steps=3, apply_mask=True,
                            use_fp16=True, resolution_level=res_level)
            d = o["depth"].float().cpu().numpy() * scale
            d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
            mm = np.clip(d * 1000.0, 0, max_depth_m * 1000.0).astype(np.uint16)
            for i in range(len(chunk)):
                writers[cam].write(mm[i])
            if cam == "cam_high":
                head_points[s:s + batch] = o["points"].float().cpu().numpy()
                head_normals[s:s + batch] = o["normal"].float().cpu().numpy()
                head_mask[s:s + batch] = o["mask"].cpu().numpy()
    for w_ in writers.values():
        w_.close()

    head_points = np.nan_to_num(head_points, nan=0.0, posinf=0.0, neginf=0.0)

    # --- gel query: project the grid into the head camera, read the surface ---
    fx = 1.94 / 2.688 * W
    cx, cy = W / 2.0, H / 2.0
    for t in range(T):
        pts_c = head_points[t]                       # [H,W,3] camera frame, metres
        nrm_c = head_normals[t]
        valid = head_mask[t]
        for gi, g in enumerate(GELS):
            gw, n_w = gel_grid_world(gel_poses[g][t])          # [TILE,TILE,3], [3]
            gc = (gw.reshape(-1, 3) - t_wc) @ R_wc.T           # -> camera frame
            n_c = R_wc @ n_w
            z = np.maximum(gc[:, 2], 1e-6)
            u = np.clip((gc[:, 0] / z * fx + cx).round().astype(np.int32), 0, W - 1)
            v = np.clip((gc[:, 1] / z * fx + cy).round().astype(np.int32), 0, H - 1)
            surf = pts_c[v, u] * scale                          # nearest surface pt
            nn = nrm_c[v, u]
            ok = valid[v, u]
            # Raw signed distance along the gel normal (+ve = outside the pad).
            sd = ((surf - gc) * n_c[None, :]).sum(1)
            if ok.any():
                # Median over the SEEN part of this pad only -- an unseen region
                # would otherwise drag the reference.
                ref = float(np.median(sd[ok]))
            else:
                ref = 0.0
            relief = np.clip((sd - ref) / RELIEF_M, -1.0, 1.0)
            relief = np.where(ok, relief, 1.0)                  # unseen => "far"
            nn = np.where(ok[:, None], nn, 0.0)
            geom[t, gi, 0] = relief.reshape(TILE, TILE)
            geom[t, gi, 1:] = nn.reshape(TILE, TILE, 3).transpose(2, 0, 1)

    np.save(out / "tactile_geom" / f"episode_{ep:06d}.npy", geom.astype(np.float16))
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="isaac45/<task> dir")
    ap.add_argument("--out", required=True, help="matching *_lerobot dir")
    ap.add_argument("--ckpt", default="flexpi/checkpoints/moge-3-vitl/model.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-depth-m", type=float, default=4.0)
    ap.add_argument("--resolution-level", type=int, default=7)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--scale-json", default=None,
                    help="calibrate_moge_scale.py output; corrects MoGe's metric bias")
    a = ap.parse_args()

    scale = 1.0
    if a.scale_json and Path(a.scale_json).exists():
        scale = float(json.loads(Path(a.scale_json).read_text())["moge_metric_scale"])
    print(f"MoGe metric scale = {scale:.4f}", flush=True)

    from moge.model.v3 import MoGeModel
    model = MoGeModel.from_pretrained(a.ckpt).to(a.device).eval()

    src, out = Path(a.src), Path(a.out)
    (out / "tactile_geom").mkdir(parents=True, exist_ok=True)
    eps = sorted(src.glob("hdf5/*.hdf5"), key=lambda p: int(p.stem))
    if a.limit:
        eps = eps[: a.limit]
    todo = [(i, p) for i, p in enumerate(eps) if i % a.num_shards == a.shard]

    for n, (i, h5) in enumerate(todo):
        marker = out / "tactile_geom" / f"episode_{i:06d}.npy"
        if marker.exists():
            print(f"[{src.name}] skip ep {i} (done)", flush=True)
            continue
        T = process_episode(model, h5, out, i, a.fps, a.device, a.batch,
                            a.max_depth_m, scale=scale,
                            res_level=a.resolution_level)
        print(f"[{src.name}] ep {i} T={T}  ({n+1}/{len(todo)})", flush=True)
    print(f"GEOM DONE {src.name} shard {a.shard}")


if __name__ == "__main__":
    main()
