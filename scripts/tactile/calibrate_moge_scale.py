#!/usr/bin/env python3
"""Measure MoGe-3's metric-scale error on UniVTac renders, once, offline.

Why this exists
---------------
MoGe-3 predicts *metric* depth, but its metric head is trained on real imagery
and lands roughly 26% short on UniVTac's synthetic Isaac renders. Measured on
one episode the error is extremely consistent (std ~2.6% of the mean), which
says it is a single global scale, not per-frame noise -- so one number fixes it.

Without this correction the gel-grid query saturates: every query point reads a
surface ~25% closer than it is, the signed distance clips to "far", and the
cached geometry is a constant. That is a silent failure, so the scale is
measured rather than assumed.

Method: the robot's end-effector and gel-pad world poses are recorded ground
truth. Project them into the head camera (whose world pose is pinned in
UniVTac's `_base_task.py`), read MoGe's depth at those pixels, and take the
robust median of geom_depth / moge_depth over frames sampled across all tasks.
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

import cv2, h5py, numpy as np, torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_moge_geometry import head_cam_to_world, GELS

W, H = 480, 270
FX = 1.94 / 2.688 * W
REF_KEYS = ["/embodiment/ee"] + [f"/tactile/{g}/pose" for g in GELS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", default="data/univtac_raw")
    ap.add_argument("--ckpt", default="flexpi/checkpoints/moge-3-vitl/model.pt")
    ap.add_argument("--out", default="flexpi/data/univtac_lerobot/moge_scale.json")
    ap.add_argument("--episodes-per-task", type=int, default=3)
    ap.add_argument("--frames-per-episode", type=int, default=6)
    a = ap.parse_args()

    from moge.model.v3 import MoGeModel
    model = MoGeModel.from_pretrained(a.ckpt).to("cuda").eval()

    T_cw = head_cam_to_world()
    R_wc, t_wc = T_cw[:3, :3].T, T_cw[:3, 3]

    ratios, per_task = [], {}
    for task_dir in sorted(Path(a.src_root).iterdir()):
        eps = sorted(task_dir.glob("hdf5/*.hdf5"), key=lambda p: int(p.stem))[: a.episodes_per_task]
        tr = []
        for h5p in eps:
            with h5py.File(h5p, "r") as f:
                T = int(f["/step"].shape[0])
                idxs = np.linspace(T * 0.15, T * 0.9, a.frames_per_episode).astype(int)
                for t in idxs:
                    img = cv2.imdecode(np.frombuffer(f["/observation/head/rgb"][t], np.uint8),
                                       cv2.IMREAD_COLOR)
                    x = torch.from_numpy(img[..., ::-1].copy()).cuda().permute(2, 0, 1).float() / 255.
                    with torch.no_grad():
                        o = model.infer(x, refine_steps=3)
                    dep = o["depth"].float().cpu().numpy()
                    msk = o["mask"].cpu().numpy()
                    for key in REF_KEYS:
                        pw = f[key][t][:3].astype(np.float64)
                        pc = R_wc @ (pw - t_wc)
                        if pc[2] <= 1e-6:
                            continue
                        u = int(round(pc[0] / pc[2] * FX + W / 2))
                        v = int(round(pc[1] / pc[2] * FX + H / 2))
                        if not (0 <= u < W and 0 <= v < H) or not msk[v, u]:
                            continue
                        d = float(dep[v, u])
                        if not np.isfinite(d) or d <= 1e-6:
                            continue
                        # The reference point sits ON the robot surface, so the
                        # visible surface depth there should equal its geometric
                        # depth once MoGe is correctly scaled.
                        tr.append(pc[2] / d)
        if tr:
            per_task[task_dir.name] = float(np.median(tr))
            ratios.extend(tr)
            print(f"{task_dir.name:24s} n={len(tr):4d} median={np.median(tr):.4f}", flush=True)

    r = np.array(ratios)
    scale = float(np.median(r))
    resid = r * 0 + r / scale
    out = {
        "moge_metric_scale": scale,
        "n_samples": int(r.size),
        "median": scale,
        "mean": float(r.mean()),
        "std": float(r.std()),
        "relative_std_after_scaling": float(resid.std()),
        "p05": float(np.percentile(r, 5)),
        "p95": float(np.percentile(r, 95)),
        "per_task_median": per_task,
        "note": ("Multiply MoGe points/depth by moge_metric_scale to bring its "
                 "output into UniVTac world units. Measured against recorded EE "
                 "and gel-pad poses via the head camera's pinned extrinsics."),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "per_task_median"}, indent=2))


if __name__ == "__main__":
    main()
