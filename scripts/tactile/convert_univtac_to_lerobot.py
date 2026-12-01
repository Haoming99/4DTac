#!/usr/bin/env python3
"""UniVTac HDF5 -> LeRobot v2.1, in Flex-pi's canonical key layout.

Why the output looks the way it does
------------------------------------
Flex-pi's LIBERO preset is a 2-real-camera, 7-D delta-EE-rotvec setup that
scatters into 32 action channels ``[0..5, 18]``. UniVTac is *also* single-arm
with a head camera and a wrist camera, so it maps onto that preset 1:1 -- which
is exactly why warm-starting from `flexpi-libero` is well-posed. We therefore
emit LIBERO's key names (`cam_high`, `cam_left_wrist`) rather than UniVTac's
(`head`, `wrist`), so no config has to translate.

Action convention (get this wrong and everything silently degrades)
-------------------------------------------------------------------
`FlexPiProcessor` does NOT compute deltas -- `delta_action_dim_mask` only zeroes
PADDED steps. The `action` column must already BE the delta. We write:

    action[t] = [ pos[t+1] - pos[t],                      (3, world frame)
                  rotvec(R[t]^T @ R[t+1]),                (3, body frame)
                  gripper_width[t] ]                      (1, absolute)

matching LIBERO's "7D rotvec [dpos, drotvec, gripper]" with an absolute gripper
(the `False` entry in `delta_action_dim_mask`).

Tactile ground truth
--------------------
UniVTac records what a physics renderer produces: a gel HEIGHT MAP in mm
(`tactile/*/depth`, rest plane 34.0, contact pushes it down) and MARKER MOTION
(`tactile/*/marker`, [rest_xy, current_xy] for 1200 markers). We turn those into
the same (d, sx, sy) canvas the model renders, so the supervision loss compares
like with like. Markers are sparse, so shear is rasterized onto the tile grid
and blurred to a dense field.
"""
from __future__ import annotations

import argparse, json, os, shutil, subprocess, sys
from pathlib import Path

import av
import cv2
import h5py
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

# --- gel / canvas constants (shared with the model side) --------------------
GEL_REST_MM = 34.0          # height-map value with no contact (measured)
PENETRATION_MAX_MM = 6.0    # clip; observed contact depth tops out near 6.3
SHEAR_MAX_PX = 15.0         # clip; observed marker displacement tops near 12.5
TILE = 128                  # per-gel tile, matches tactile_gel_256x256
GELS = ["left_gsmini", "right_gsmini"]

TASK_PROMPTS = {
    "lift_can": "lift the can",
    "lift_bottle": "lift the bottle",
    "insert_HDMI": "insert the HDMI connector",
    "insert_hole": "insert the peg into the hole",
    "insert_tube": "insert the tube",
    "pull_out_key": "pull out the key",
    "put_bottle_in_shelf": "put the bottle in the shelf",
    "grasp_classify": "grasp the object and classify it",
}

# UniVTac CameraCfg: focal_length=1.94mm, horizontal_aperture=2.688mm, 480x270.
CAM_W, CAM_H = 480, 270
FX = 1.94 / 2.688 * CAM_W


def quat_to_R(q: np.ndarray) -> np.ndarray:
    """(...,4) wxyz -> (...,3,3). Isaac/UniVTac stores scalar-first."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], axis=-1).reshape(*q.shape[:-1], 3, 3)


def R_to_rotvec(R: np.ndarray) -> np.ndarray:
    """(...,3,3) -> (...,3) axis-angle.

    Delegates to scipy, which is correct at BOTH singularities. The previous
    hand-rolled version claimed in its docstring to be "guarded near 0 and pi"
    but only ever guarded theta < 1e-6. At theta -> pi the antisymmetric part it
    read from vanishes (R becomes symmetric) while its denominator 2*sin(theta)
    -> 0, so it divided ~0 by ~0.

    That was not a theoretical concern: this arm sits AT theta = pi (median
    ||rotvec|| = 3.14050 over 152,880 frames). 18 frames blew up to ~1e8, which
    poisoned the dataset-wide normalization statistics for state dims 3-5
    (global_std [3.0e6, 5.8e4, 3.1e5] instead of O(1)). Every NORMAL frame then
    normalized to ~1e-3 with a dynamic range of 2e-6 against a +/-5 input scale,
    i.e. the model received no wrist-orientation proprioception at all, silently,
    for the entire run.

    Verified on the worst frame (lift_can ep68 f0): old ||rotvec|| = 8.05e8,
    new = 3.141593; round-trip max|R(rotvec) - R| = 1.1e-15 over the episode.

    NOTE the residual: at theta = pi, axis and -axis encode the SAME rotation,
    so the sign is genuinely ambiguous and consecutive frames can flip. That is a
    property of axis-angle at the singularity, not a bug here; see
    canonicalize_rotvec_signs below.
    """
    return Rotation.from_matrix(R).as_rotvec()


def canonicalize_rotvec(rv: np.ndarray) -> np.ndarray:
    """[T,3] -> [T,3]: collapse the axis-angle double cover to one branch.

    r and -(2*pi - |r|) * r/|r| are the SAME rotation. This arm sits AT theta =
    pi, where those two encodings are numerically as far apart as it is possible
    to be, so the recorded orientation is starkly BIMODAL: over 30,391 frames,
    13,088 land near -3.14 and 17,208 near +3.14, with essentially nothing in
    between. The real physical variation is only about +/-0.2 rad and is buried
    underneath that spurious binary flip.

    Forcing the first component positive removes it. Measured, on state dims 3-5:

        std                 z-scored per-dim range
        [2.98, 0.36, 0.79]  [ 2.11, 14.93,  5.05]   scipy, as-is
        [0.20, 0.36, 0.60]  [ 9.82, 11.21,  3.79]   + this canonicalization

    i.e. dim 3's usable dynamic range improves 4.7x and its std drops 15x,
    because the bimodality WAS the variance.

    *** OFF BY DEFAULT, and deliberately so. *** The deployment server derives
    its proprio rotvec from the live pose with the same double cover, so an
    uncanonicalized dataset MATCHES it and needs no coordination. Turning this
    on is a change to the state representation that the serving side must mirror
    exactly, or proprio silently becomes wrong for the ~43% of poses on the other
    branch. Enable with --canonicalize-rotvec only in lockstep with deployment.
    """
    rv = np.asarray(rv, dtype=np.float64).copy()
    n = np.linalg.norm(rv, axis=1, keepdims=True)
    alt = -rv / np.maximum(n, 1e-9) * (2.0 * np.pi - n)
    flip = rv[:, 0] < 0
    rv[flip] = alt[flip]
    return rv


def build_tactile_gt(f: h5py.File, T: int) -> np.ndarray:
    """-> [T, 2, 3, TILE, TILE] float32 in [-1, 1]: (d, sx, sy) per gel."""
    out = np.full((T, len(GELS), 3, TILE, TILE), -1.0, np.float32)
    for gi, gel in enumerate(GELS):
        # --- d: penetration from the height map -------------------------
        hm = f[f"/tactile/{gel}/depth"][:]                      # [T,240,320] mm
        pen = np.clip((GEL_REST_MM - hm) / PENETRATION_MAX_MM, 0.0, 1.0)
        for t in range(T):
            d = cv2.resize(pen[t], (TILE, TILE), interpolation=cv2.INTER_AREA)
            out[t, gi, 0] = d * 2.0 - 1.0

        # --- sx, sy: rasterize sparse marker displacement ----------------
        m = f[f"/tactile/{gel}/marker"][:]                      # [T,2,N,2]
        rest, cur = m[:, 0], m[:, 1]
        disp = np.clip((cur - rest) / SHEAR_MAX_PX, -1.0, 1.0)
        H_src, W_src = hm.shape[1], hm.shape[2]
        gx = np.clip((rest[..., 0] / W_src * TILE), 0, TILE - 1).astype(np.int32)
        gy = np.clip((rest[..., 1] / H_src * TILE), 0, TILE - 1).astype(np.int32)
        for t in range(T):
            for c in (0, 1):
                acc = np.zeros((TILE, TILE), np.float32)
                cnt = np.zeros((TILE, TILE), np.float32)
                np.add.at(acc, (gy[t], gx[t]), disp[t, :, c])
                np.add.at(cnt, (gy[t], gx[t]), 1.0)
                # Blur both numerator and count, then divide: densifies the
                # sparse marker field without letting empty cells pull it to 0.
                acc = cv2.GaussianBlur(acc, (0, 0), 3.0)
                cnt = cv2.GaussianBlur(cnt, (0, 0), 3.0)
                out[t, gi, 1 + c] = np.clip(acc / np.maximum(cnt, 1e-6), -1, 1)
    return out


def write_mp4(frames_bgr: np.ndarray, path: Path, fps: int) -> None:
    """[T,H,W,3] BGR (as cv2.imdecode returns) -> MATHEMATICALLY LOSSLESS .mp4.

    Two changes from the original, both load-bearing:

    1. libx264rgb / rgb24 / qp=0 instead of libx264 / yuv420p / crf=18.
       The source pixels are already JPEG-decoded, i.e. lossy once. Re-encoding
       at crf 18 stacked a SECOND generation of loss on top: measured against
       the source frames, the old path drifted by mean 1.84 / max 47 counts per
       channel. That residual is pure noise the model has to fit around.
       Measured alternatives, decoded back through decord (the loader's backend):
           libx264    yuv420p crf18 -> 0.06 MB  max err 47   (status quo)
           libx264    yuv444p qp0   -> 2.85 MB  max err  2   (RGB<->YUV rounding)
           libx264rgb rgb24   qp0   -> 5.77 MB  max err  0   <- bit-exact
       yuv444p is NOT lossless: qp=0 removes the quantization but not the
       colour-space conversion. libx264rgb skips that conversion entirely.
       Still H.264-in-MP4, so the LeRobot/decord read path is unchanged.

    2. PyAV instead of a subprocess ffmpeg, so no ffmpeg binary is needed.
       PyAV is already a hard dependency of the vendored LeRobot video_utils.

    NOTE the input stays BGR. cv2.imdecode(IMREAD_COLOR) returns BGR and the old
    code correctly declared `-pix_fmt bgr24` to match, so the stored colour order
    was never wrong -- verified against a converted episode: decord output vs
    true RGB gave mean 2.39, vs swapped gave mean 25.50. Do not "fix" this.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    T, H, W, _ = frames_bgr.shape
    container = av.open(str(path), "w")
    stream = container.add_stream("libx264rgb", rate=fps)
    stream.width, stream.height = W, H
    stream.pix_fmt = "rgb24"
    stream.options = {"qp": "0", "preset": "veryfast"}
    for t in range(T):
        rgb = np.ascontiguousarray(frames_bgr[t][..., ::-1])
        for pkt in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()


def convert_episode(h5_path: Path, out: Path, ep: int, fps: int,
                    canon_rotvec: bool = False):
    with h5py.File(h5_path, "r") as f:
        T = int(f["/step"].shape[0])
        ee = f["/embodiment/ee"][:].astype(np.float64)       # [T,7] pos+quat(wxyz)
        joint = f["/embodiment/joint"][:].astype(np.float64)  # [T,9]

        pos, quat = ee[:, :3], ee[:, 3:]
        R = quat_to_R(quat)
        grip = joint[:, 7:9]                                  # two finger joints

        # state: [pos(3), rotvec(3), fingerL, fingerR]  (LIBERO's 8-D layout)
        # The ACTION rotvec below needs no canonicalization: R[t]^T R[t+1] is a
        # small inter-frame rotation, nowhere near the theta = pi singularity.
        # The STATE rotvec sits right on it -- see canonicalize_rotvec, off by
        # default because enabling it requires a matching deployment change.
        srv = R_to_rotvec(R)
        if canon_rotvec:
            srv = canonicalize_rotvec(srv)
        state = np.concatenate([pos, srv, grip], axis=1).astype(np.float32)

        # action: [dpos(3), drotvec(3), gripper] -- last step repeats a zero move
        dpos = np.zeros((T, 3)); drot = np.zeros((T, 3))
        dpos[:-1] = pos[1:] - pos[:-1]
        drot[:-1] = R_to_rotvec(np.einsum("tji,tjk->tik", R[:-1], R[1:]))
        action = np.concatenate(
            [dpos, drot, grip[:, :1]], axis=1).astype(np.float32)

        gel_pose = np.concatenate(
            [f[f"/tactile/{g}/pose"][:].astype(np.float32) for g in GELS], axis=1)

        for src, dst in (("head", "cam_high"), ("wrist", "cam_left_wrist")):
            raw = f[f"/observation/{src}/rgb"][:]
            frames = np.stack([
                cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for b in raw])
            write_mp4(frames, out / "videos" / "chunk-000" /
                      f"observation.images.{dst}" / f"episode_{ep:06d}.mp4", fps)

        gt = build_tactile_gt(f, T)

    np.save(out / "tactile_gt" / f"episode_{ep:06d}.npy", gt.astype(np.float16))
    np.save(out / "gel_pose" / f"episode_{ep:06d}.npy", gel_pose.astype(np.float32))

    df = pd.DataFrame({
        "observation.state": list(state),
        "action": list(action),
        "gel_pose": list(gel_pose),
        "timestamp": (np.arange(T) / fps).astype(np.float32),
        "frame_index": np.arange(T, dtype=np.int64),
        "episode_index": np.full(T, ep, dtype=np.int64),
        "index": np.arange(T, dtype=np.int64),
        "task_index": np.zeros(T, dtype=np.int64),
    })
    pq = out / "data" / "chunk-000" / f"episode_{ep:06d}.parquet"
    pq.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(pq)
    return T, state, action


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="isaac45/<task> dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--canonicalize-rotvec", action="store_true",
                    help="Collapse the axis-angle double cover in observation.state "
                         "(see canonicalize_rotvec). Improves conditioning a lot, but "
                         "the deployment server must apply the IDENTICAL transform. "
                         "Off by default so the dataset matches the current server.")
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    task = src.name
    out.mkdir(parents=True, exist_ok=True)
    for d in ("data/chunk-000", "meta", "tactile_gt", "gel_pose"):
        (out / d).mkdir(parents=True, exist_ok=True)

    eps = sorted(src.glob("hdf5/*.hdf5"), key=lambda p: int(p.stem))
    if a.limit:
        eps = eps[: a.limit]

    prompt = TASK_PROMPTS.get(task, task.replace("_", " "))
    rows, stats, total = [], [], 0
    for i, h5 in enumerate(eps):
        T, state, action = convert_episode(h5, out, i, a.fps,
                                           canon_rotvec=a.canonicalize_rotvec)
        rows.append({"episode_index": i, "tasks": [prompt], "length": T})
        stats.append({"episode_index": i, "stats": {
            "observation.state": {
                "min": state.min(0).tolist(), "max": state.max(0).tolist(),
                "mean": state.mean(0).tolist(), "std": state.std(0).tolist(),
                "count": [T]},
            "action": {
                "min": action.min(0).tolist(), "max": action.max(0).tolist(),
                "mean": action.mean(0).tolist(), "std": action.std(0).tolist(),
                "count": [T]},
        }})
        total += T
        print(f"[{task}] ep {i}/{len(eps)}  T={T}", flush=True)

    with open(out / "meta" / "episodes.jsonl", "w") as fh:
        for r in rows: fh.write(json.dumps(r) + "\n")
    # episodes_stats.jsonl is HARD-REQUIRED: without it LeRobot decides the repo
    # is remote and fails with a misleading HF-Hub 401.
    with open(out / "meta" / "episodes_stats.jsonl", "w") as fh:
        for r in stats: fh.write(json.dumps(r) + "\n")
    with open(out / "meta" / "tasks.jsonl", "w") as fh:
        fh.write(json.dumps({"task_index": 0, "task": prompt}) + "\n")

    def vid(k):
        return {"dtype": "video", "shape": [CAM_H, CAM_W, 3],
                "names": ["height", "width", "channel"],
                "info": {"video.fps": float(a.fps), "video.codec": "h264",
                         "video.pix_fmt": "rgb24", "video.is_depth_map": False,
                         "has_audio": False}}
    info = {
        "codebase_version": "v2.1", "robot_type": "univtac_single_arm",
        "total_episodes": len(rows), "total_frames": total, "total_tasks": 1,
        "total_videos": len(rows) * 2, "total_chunks": 1, "chunks_size": 1000,
        "fps": a.fps, "splits": {"train": f"0:{len(rows)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "depth_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mkv",
        "features": {
            "observation.images.cam_high": vid("cam_high"),
            "observation.images.cam_left_wrist": vid("cam_left_wrist"),
            "observation.state": {"dtype": "float32", "shape": [8], "names": None},
            "action": {"dtype": "float32", "shape": [7], "names": None},
            "gel_pose": {"dtype": "float32", "shape": [14], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    with open(out / "meta" / "info.json", "w") as fh:
        json.dump(info, fh, indent=1)

    # Intrinsics for BOTH cams. The pointmap stream needs this file; MoGe also
    # reads it so its metric point map lands on the right pixel grid.
    K = {c: {"fx": FX, "fy": FX, "cx": CAM_W / 2, "cy": CAM_H / 2,
             "width": CAM_W, "height": CAM_H, "univtac_camera_name": n}
         for c, n in (("cam_high", "head"), ("cam_left_wrist", "wrist"))}
    with open(out / "meta" / "camera_intrinsics.json", "w") as fh:
        json.dump(K, fh, indent=2)
    print(f"DONE {task}: {len(rows)} episodes, {total} frames -> {out}")


if __name__ == "__main__":
    main()
