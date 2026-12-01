#!/usr/bin/env python
"""Replace the simulator depth of a LeRobot twin dataset by MoGe-3 monocular depth predicted from its own RGB.

For every episode and camera: decode the stored RGB mp4 (512x512, true RGB) -> MoGe-3 (ViT-G) metric depth with the
dataset's known horizontal FOV -> uint16 millimetres (invalid/masked -> 0, clip 65535) -> FFV1 gray16le .mkv under the
same relative path in OUT_ROOT (videos/chunk-XXX/observation.depth_ffv1.<cam>/episode_NNNNNN.mkv).  Everything else
(RGB, parquet, meta) is linked by scripts/assemble_moge3_dataset.sh.

Sharded by episode index modulo --nshards; resumable (an output whose decoded frame count equals the RGB frame count is
skipped).  Per-episode stats go to OUT_ROOT/moge3_build/stats_shard<k>.jsonl.  --compare N additionally writes, for N
frames of the first episode of each camera, the ratio and error of MoGe depth vs the stored simulator depth.

Run (one process per GPU):
  CUDA_VISIBLE_DEVICES=<g> python scripts/build_moge3_depth.py --src data/twin/SocketCupsBlocks2500_D \
      --out data/twin/SocketCupsBlocks2500_D_moge3 --shard <g> --nshards 8 [--batch 16]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch

CAMS = ("cam_high", "cam_left_wrist")
FFMPEG = os.environ.get("FFMPEG_BIN", "ffmpeg")


def decode_rgb(path: Path) -> np.ndarray:
    c = av.open(str(path))
    frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    c.close()
    return np.stack(frames)  # [N,512,512,3] uint8


def count_frames(path: Path) -> int:
    try:
        c = av.open(str(path)); n = sum(1 for _ in c.decode(video=0)); c.close(); return n
    except Exception:
        return -1


def decode_depth(path: Path) -> np.ndarray:
    c = av.open(str(path)); fr = [f.to_ndarray(format="gray16le") for f in c.decode(video=0)]; c.close()
    return np.stack(fr)


def encode_depth(depth_mm: np.ndarray, out_path: Path, fps: int = 20) -> None:
    n, h, w = depth_mm.shape
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.mkv")
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray16le", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-c:v", "ffv1", "-level", "3", "-g", "1", "-pix_fmt", "gray16le",
           "-threads", "2", str(tmp)]
    payload = np.ascontiguousarray(depth_mm, dtype="<u2").tobytes()
    proc = subprocess.run(cmd, input=payload, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode()[-2000:])
    os.replace(tmp, out_path)


def fov_x_deg(intrinsics: dict, cam: str) -> float:
    k = intrinsics[cam]
    return math.degrees(2.0 * math.atan(0.5 * k["width"] / k["fx"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="flexpi/checkpoints/moge-3-vitg/model.pt")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--episodes", default=None, help="comma list or a-b range (default: all)")
    ap.add_argument("--resolution-level", type=int, default=6)
    ap.add_argument("--refine-steps", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--compare", type=int, default=0, help="compare N frames of the first episode per camera with the stored sim depth")
    ap.add_argument("--max-depth-mm", type=int, default=65535)
    ap.add_argument("--max-frames", type=int, default=0, help="benchmark only: process at most N frames per episode")
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    info = json.load(open(src / "meta" / "info.json"))
    intr = json.load(open(src / "meta" / "camera_intrinsics.json"))
    chunks = int(info["chunks_size"])
    episodes = [json.loads(l)["episode_index"] for l in open(src / "meta" / "episodes.jsonl")]
    if a.episodes:
        if "-" in a.episodes:
            lo, hi = map(int, a.episodes.split("-")); sel = set(range(lo, hi + 1))
        else:
            sel = set(int(x) for x in a.episodes.split(","))
        episodes = [e for e in episodes if e in sel]
    episodes = [e for e in episodes if e % a.nshards == a.shard]
    stats_dir = out / "moge3_build"; stats_dir.mkdir(parents=True, exist_ok=True)
    stats_f = open(stats_dir / f"stats_shard{a.shard}.jsonl", "a")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    from moge.model.v3 import MoGeModel
    model = MoGeModel.from_pretrained(a.ckpt).to(device).eval()
    fovs = {cam: fov_x_deg(intr, cam) for cam in CAMS}
    print(f"[shard {a.shard}/{a.nshards}] {len(episodes)} episodes, device {device}, fov_x {fovs}, "
          f"res_level {a.resolution_level}, batch {a.batch}, fp16 {not a.no_fp16}", flush=True)

    @torch.no_grad()
    def infer_batch(rgb_u8: np.ndarray, cam: str) -> np.ndarray:
        x = torch.from_numpy(rgb_u8).to(device).permute(0, 3, 1, 2).float() / 255.0   # [B,3,H,W]
        o = model.infer(x, fov_x=torch.full((x.shape[0],), fovs[cam], device=device), resolution_level=a.resolution_level,
                        refine_steps=a.refine_steps, apply_mask=True, use_fp16=not a.no_fp16)
        d = o["depth"].float()                      # [B,H,W] metres, inf/nan where masked
        m = o["mask"] if "mask" in o else torch.isfinite(d)
        d = torch.where(m & torch.isfinite(d), d, torch.zeros_like(d))
        mm = torch.clamp(torch.round(d * 1000.0), 0, a.max_depth_mm).to(torch.int32).cpu().numpy().astype(np.uint16)
        return mm

    compared = {cam: False for cam in CAMS}
    for ep in episodes:
        chunk = ep // chunks
        for cam in CAMS:
            rel = Path("videos") / f"chunk-{chunk:03d}"
            rgb_p = src / rel / f"observation.images.{cam}" / f"episode_{ep:06d}.mp4"
            dst = out / rel / f"observation.depth_ffv1.{cam}" / f"episode_{ep:06d}.mkv"
            n_rgb = count_frames(rgb_p)
            if dst.exists() and count_frames(dst) == n_rgb:
                continue
            t0 = time.time()
            rgb = decode_rgb(rgb_p)
            assert rgb.shape[0] == n_rgb, (rgb.shape, n_rgb)
            if a.max_frames:
                rgb = rgb[: a.max_frames]; n_rgb = rgb.shape[0]
            depth = np.empty((n_rgb, rgb.shape[1], rgb.shape[2]), dtype=np.uint16)
            for i in range(0, n_rgb, a.batch):
                depth[i:i + a.batch] = infer_batch(rgb[i:i + a.batch], cam)
            encode_depth(depth, dst, fps=int(info["fps"]))
            n_back = count_frames(dst)
            valid = depth > 0
            row = dict(ep=ep, cam=cam, n=n_rgb, n_encoded=n_back, seconds=round(time.time() - t0, 2),
                       valid_frac=float(valid.mean()), med_mm=float(np.median(depth[valid])) if valid.any() else None,
                       p01_mm=float(np.percentile(depth[valid], 1)) if valid.any() else None,
                       p99_mm=float(np.percentile(depth[valid], 99)) if valid.any() else None)
            if a.compare and not compared[cam]:
                sim_p = src / rel / f"observation.depth_ffv1.{cam}" / f"episode_{ep:06d}.mkv"
                sim = decode_depth(sim_p)[: a.compare].astype(np.float32)
                mo = depth[: a.compare].astype(np.float32)
                m = (sim > 0) & (mo > 0) & (sim < 2000)
                ratio = mo[m] / sim[m]
                row["compare"] = dict(frames=int(a.compare), median_ratio=float(np.median(ratio)),
                                      p10_ratio=float(np.percentile(ratio, 10)), p90_ratio=float(np.percentile(ratio, 90)),
                                      abs_rel_err=float(np.mean(np.abs(mo[m] - sim[m]) / sim[m])),
                                      abs_rel_err_after_global_scale=float(np.mean(np.abs(mo[m] / np.median(ratio) - sim[m]) / sim[m])),
                                      rmse_mm=float(np.sqrt(np.mean((mo[m] - sim[m]) ** 2))))
                compared[cam] = True
            stats_f.write(json.dumps(row) + "\n"); stats_f.flush()
            print(f"[shard {a.shard}] ep {ep} {cam}: {n_rgb} frames in {row['seconds']} s "
                  f"({row['seconds'] / max(1, n_rgb) * 1000:.0f} ms/frame), valid {row['valid_frac']:.3f}, med {row['med_mm']} mm"
                  + (f", compare {row['compare']}" if "compare" in row else ""), flush=True)
            if n_back != n_rgb:
                raise RuntimeError(f"frame count mismatch for {dst}: {n_back} != {n_rgb}")
    print(f"[shard {a.shard}] done", flush=True)


if __name__ == "__main__":
    main()
