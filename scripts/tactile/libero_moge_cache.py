#!/usr/bin/env python3
"""Stage B of the LIBERO N0-geom pipeline: MoGe-3 gel-frame geometry tokens (moge_tac).

Run in envs/moge (numpy>=2, MoGe). Produces exactly the representation the frozen geometry-only
renderer was trained on (scripts/tactile/build_moge_cache.py): per gel, per view, a 14x14 grid of
(gel-frame xyz / POS_NORM, gel-frame normal, valid fraction). Pooling, range gates and
normalisers are IMPORTED from that builder, not restated. LIBERO-specific parts:

  * Cameras. Dataset RGB/depth are mirrored left-right relative to the MuJoCo camera (LIBERO's
    180-degree "fix" of an image that was only upside down). MoGe is fed the UNMIRRORED frame,
    so its points are in the true OpenCV camera frame. Validated: GT-depth clouds of the two
    cameras agree to a 3 mm median with this convention, 10-75 mm without it.
  * Extrinsics from the scene (libero_geometry.json): agentview fixed per task; wrist =
    hand pose (from the FK gel poses) composed with the eye_in_hand mount. All in the robot
    BASE frame, like gel_pose.
  * Head crop 168 px: the same angular field as UniVTac's 96 px at fx 346 (LIBERO fx 618).
  * MoGe metric scale: per task, median(GT depth / MoGe depth) on the agentview
    (--calibrate writes moge_scale.json; UniVTac likewise used one scale per task).

Output per suite:  moge_tac/episode_%06d.npy  [T, 2 gel, 2 view, 196, 7] f16
"""
import argparse
import glob
import importlib.util
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.spatial.transform import Rotation as Rot

_spec = importlib.util.spec_from_file_location(
    "bmc", str(Path(__file__).resolve().parent / "build_moge_cache.py"))
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

W = H = 512
FX_AV, FX_WR = 618.0386719675123, 333.6256954473487      # meta/camera_intrinsics.json
CROP = 168
GEL_Z = 0.0934
R_REL_L = Rot.from_rotvec([1.2092, -1.2092, 1.2092])
GL2CV = np.diag([1.0, -1.0, -1.0])
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def decode(p, fmt="rgb24"):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format=fmt) for f in c.decode(video=0)])


def unmirror(x):
    return np.ascontiguousarray(x[:, :, ::-1])


def hand_from_gel(pose14):
    """[14] -> 4x4 hand pose. The gel midpoint sits on the hand axis (symmetric fingers)."""
    Rh = Rot.from_quat(pose14[[4, 5, 6, 3]]) * R_REL_L.inv()
    T = np.eye(4)
    T[:3, :3] = Rh.as_matrix()
    T[:3, 3] = (pose14[0:3] + pose14[7:10]) * 0.5 - Rh.apply([0.0, 0.0, GEL_Z])
    return T


def project(p_base, T_cam_gl, fx):
    R = T_cam_gl[:3, :3] @ GL2CV
    pc = (p_base - T_cam_gl[:3, 3]) @ R
    z = max(pc[2], 1e-6)
    return pc[0] / z * fx + W / 2, pc[1] / z * fx + H / 2


class Moge:
    def __init__(self, ckpt, device, batch):
        from moge.model.v3 import MoGeModel
        self.m = MoGeModel.from_pretrained(ckpt).to(device).eval()
        self.dev, self.batch = device, batch

    @torch.no_grad()
    def __call__(self, frames):
        """[N,H,W,3] uint8 -> points, normals, mask (true OpenCV camera frame). Same tensor
        construction and settings as build_moge_cache.py (frames[None-batch] then permute)."""
        P, N, M = [], [], []
        for i in range(0, len(frames), self.batch):
            x = torch.from_numpy(frames[i:i + self.batch]).to(self.dev)
            x = x.permute(0, 3, 1, 2).float() / 255.0
            o = self.m.infer(x, refine_steps=3, apply_mask=True, use_fp16=True, resolution_level=7)
            P.append(o["points"].float().cpu().numpy())
            N.append(o["normal"].float().cpu().numpy())
            M.append(o["mask"].cpu().numpy())
        return np.concatenate(P), np.concatenate(N), np.concatenate(M)


def episode_tokens(rgb_av, rgb_wr, gp, g, sc, moge):
    T_av = np.asarray(g["T_base_agentview"])
    T_hw = np.asarray(g["T_hand_wrist"])
    R_hw, t_hw = T_av[:3, :3] @ GL2CV, T_av[:3, 3]
    hp, hn, hm = moge(rgb_av)
    wp, wn, wm = moge(rgb_wr)
    hp, wp = hp * sc, wp * sc
    out = np.zeros((len(gp), B.GELS, 2, B.GRID * B.GRID, B.CH), np.float16)
    for t in range(len(gp)):
        pose = gp[t].astype(np.float64)
        u, v = project((pose[0:3] + pose[7:10]) * 0.5, T_av, FX_AV)
        cu = int(np.clip(u, CROP // 2, W - CROP // 2))
        cv_ = int(np.clip(v, CROP // 2, H - CROP // 2))
        sl = (slice(cv_ - CROP // 2, cv_ + CROP // 2), slice(cu - CROP // 2, cu + CROP // 2))
        T_wr = hand_from_gel(pose) @ T_hw
        views = [(hp[t][sl], hn[t][sl], hm[t][sl], R_hw, t_hw),
                 (wp[t], wn[t], wm[t], T_wr[:3, :3] @ GL2CV, T_wr[:3, 3])]
        for vi, (pts, nrm, msk, Rcw, tcw) in enumerate(views):
            pw = np.nan_to_num(pts, nan=0.0, posinf=0.0, neginf=0.0) @ Rcw.T + tcw
            nw = np.nan_to_num(nrm, nan=0.0, posinf=0.0, neginf=0.0) @ Rcw.T
            ok = np.asarray(msk, bool) & np.isfinite(pts).all(-1)
            for gi in range(B.GELS):
                Rg = B.quat_to_R(pose[gi * 7 + 3: gi * 7 + 7])
                pg = (pw - pose[gi * 7: gi * 7 + 3]) @ Rg
                if B.RANGE_M[vi] is None:
                    r = np.linalg.norm(pg, axis=-1)
                    med = np.median(r[ok]) if ok.any() else 1.0
                    pg = pg / max(med, 1e-6)
                    near, norm = ok, 1.0
                else:
                    near = ok & (np.linalg.norm(pg, axis=-1) < B.RANGE_M[vi])
                    norm = B.POS_NORM[vi]
                out[t, gi, vi] = B.pool_to_grid(pg, nw @ Rg, near, norm)
    return out


def suite_index(root):
    tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in open(root / "meta/tasks.jsonl")}
    eps = []
    for f in sorted(glob.glob(str(root / "data/*/episode_*.parquet"))):
        ti = pq.read_table(f, columns=["task_index"]).column(0)[0].as_py()
        eps.append((int(Path(f).stem.split("_")[1]), Path(f).parent.name, tasks[ti]))
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="flexpi/data/libero_mujoco3.3.2_depth")
    ap.add_argument("--geometry", default="scripts/eval/libero/libero_geometry.json")
    ap.add_argument("--scales", default="scripts/eval/libero/moge_scale.json")
    ap.add_argument("--ckpt", default="flexpi/checkpoints/moge-3-vitl/model.pt")
    ap.add_argument("--suites", nargs="*", default=SUITES)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--calibrate", action="store_true")
    a = ap.parse_args()
    geo = json.load(open(a.geometry))
    moge = Moge(a.ckpt, a.device, a.batch)
    vid = lambda root, ch, key, ep, ext: root / f"videos/{ch}/{key}/episode_{ep:06d}.{ext}"

    if a.calibrate:
        # one scale per task: median over valid pixels of GT depth / MoGe depth, agentview,
        # 3 episodes x 8 frames per task
        scales = {}
        for suite in a.suites:
            root = Path(a.data_root) / f"{suite}_no_noops_lerobot"
            by_task = {}
            for ep, ch, task in suite_index(root):
                by_task.setdefault(task, []).append((ep, ch))
            for task, lst in by_task.items():
                ratios = []
                for ep, ch in lst[:3]:
                    rgb = unmirror(decode(vid(root, ch, "observation.images.cam_high", ep, "mp4")))
                    dep = unmirror(decode(vid(root, ch, "observation.depth_ffv1.cam_high", ep, "mkv"), "gray16le"))
                    idx = np.linspace(0, len(rgb) - 1, 8).astype(int)
                    p, _, m = moge(np.ascontiguousarray(rgb[idx]))
                    gt = dep[idx].astype(np.float32) / 1000.0
                    ok = m.astype(bool) & (gt > 0.05) & (gt < 3.0) & (p[..., 2] > 1e-3)
                    ratios.append(np.median(gt[ok] / p[..., 2][ok]))
                scales[f"{suite}/{task}"] = float(np.median(ratios))
                print(f"{suite} | {task[:60]:60s} scale {scales[f'{suite}/{task}']:.3f} "
                      f"(per-episode {np.round(ratios, 3)})", flush=True)
        json.dump(scales, open(a.scales, "w"), indent=1)
        return

    scales = json.load(open(a.scales))
    for suite in a.suites:
        root = Path(a.data_root) / f"{suite}_no_noops_lerobot"
        (root / "moge_tac").mkdir(exist_ok=True)
        eps = suite_index(root)[: a.limit]
        for i, (ep, ch, task) in enumerate(eps):
            if i % a.num_shards != a.shard:
                continue
            dst = root / "moge_tac" / f"episode_{ep:06d}.npy"
            if dst.exists():
                continue
            gp = np.load(root / "gel_pose" / f"episode_{ep:06d}.npy")
            rgb_av = unmirror(decode(vid(root, ch, "observation.images.cam_high", ep, "mp4")))
            rgb_wr = unmirror(decode(vid(root, ch, "observation.images.cam_left_wrist", ep, "mp4")))
            n = min(len(gp), len(rgb_av), len(rgb_wr))
            assert n == len(gp), (suite, ep, len(gp), len(rgb_av), len(rgb_wr))
            tok = episode_tokens(rgb_av[:n], rgb_wr[:n], gp[:n], geo[f"{suite}/{task}"],
                                 scales[f"{suite}/{task}"], moge)
            tmp = dst.with_suffix(".tmp.npy")
            np.save(tmp, tok)
            tmp.rename(dst)
            print(f"{suite} ep {ep} T={n} done", flush=True)


if __name__ == "__main__":
    main()
