#!/usr/bin/env python
"""MoGe-3 depth exactly as in the twin datasets the real-robot checkpoints were trained on.

Training depth = MoGe-3 (ViT-G, `Ruicheng/moge-3-vitg`) metric depth predicted from the SAME 512x512 true-RGB crop the
policy sees for that camera, with the camera's known horizontal field of view, converted to uint16 millimetres
(masked / non-finite -> 0, clipped to 65535).  It is the same computation as `infer_batch` in
twin/twingen/scripts/build_moge3_depth.py, which produced the training depth.

At deployment, run exactly this on the live RGB crops and feed the result through the policy's pointmap path in place
of sensor depth.  Do NOT rescale the output (the policy learned MoGe's raw metric scale) and do NOT feed RealSense depth.

Library use:
    from moge_depth import Moge3Depth
    md = Moge3Depth("moge-3-vitg/model.pt", device="cuda")     # loads once (5.0 GB checkpoint)
    depth_mm = md(rgb_u8, cam="cam_high")                      # rgb_u8: uint8 [512,512,3] RGB (or [B,512,512,3])
                                                               # -> uint16 [512,512] mm (or [B,512,512])
CLI smoke test:
    python moge_depth.py --ckpt moge-3-vitg/model.pt --rgb crop.png --cam cam_left_wrist --out depth16.png

Environment used to build the training data: python 3.11, torch 2.7.1+cu128, triton 3.4.0 (triton 3.3.x and 3.9
break MoGe's refinement kernels), moge 3.0.0 (`pip install git+https://github.com/microsoft/MoGe`), utils3d_moge 1.7,
fp16 autocast.  Checkpoint: Ruicheng/moge-3-vitg `model.pt` (5,003,249,242 bytes).
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch

# Settings used for every training frame.
RESOLUTION_LEVEL = 6
REFINE_STEPS = 1
MAX_DEPTH_MM = 65535

# Horizontal FOV of the 512x512 dataset crops, fov_x = 2*atan(0.5*width/fx) with camera_intrinsics.json (512-px frame).
FOV_X_DEG = {
    "cam_high": 43.35457231053435,        # fx 644.0426666666666
    "cam_left_wrist": 43.065994294650956,  # fx 648.7978666666667
}


def fov_x_deg_from_intrinsics(intrinsics: dict, cam: str) -> float:
    k = intrinsics[cam]
    return math.degrees(2.0 * math.atan(0.5 * k["width"] / k["fx"]))


class Moge3Depth:
    def __init__(self, ckpt: str, device: str = "cuda", use_fp16: bool | None = None,
                 fov_x_deg: dict[str, float] | None = None):
        from moge.model.v3 import MoGeModel  # moge 3.0.0
        self.device = device
        self.model = MoGeModel.from_pretrained(ckpt).to(device).eval()
        # Training ran fp16 autocast on CUDA; on CPU fp16 is unsupported/slow, so default to fp32 there.
        self.use_fp16 = (device.startswith("cuda")) if use_fp16 is None else use_fp16
        self.fov = dict(FOV_X_DEG if fov_x_deg is None else fov_x_deg)

    @torch.no_grad()
    def __call__(self, rgb_u8: np.ndarray, cam: str) -> np.ndarray:
        single = rgb_u8.ndim == 3
        if single:
            rgb_u8 = rgb_u8[None]
        assert rgb_u8.dtype == np.uint8 and rgb_u8.shape[1:] == (512, 512, 3), rgb_u8.shape
        x = torch.from_numpy(np.ascontiguousarray(rgb_u8)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        o = self.model.infer(x, fov_x=torch.full((x.shape[0],), self.fov[cam], device=self.device),
                             resolution_level=RESOLUTION_LEVEL, refine_steps=REFINE_STEPS,
                             apply_mask=True, use_fp16=self.use_fp16)
        d = o["depth"].float()                                  # [B,H,W] metres; inf/nan where masked
        m = o["mask"] if "mask" in o else torch.isfinite(d)
        d = torch.where(m & torch.isfinite(d), d, torch.zeros_like(d))
        mm = torch.clamp(torch.round(d * 1000.0), 0, MAX_DEPTH_MM).to(torch.int32).cpu().numpy().astype(np.uint16)
        return mm[0] if single else mm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="MoGe-3 ViT-G model.pt")
    ap.add_argument("--rgb", required=True, help="512x512 RGB crop (png/jpg) of one camera")
    ap.add_argument("--cam", required=True, choices=sorted(FOV_X_DEG))
    ap.add_argument("--out", required=True, help="16-bit PNG, millimetres")
    ap.add_argument("--intrinsics", default=None, help="camera_intrinsics.json (optional; defaults are the dataset's)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    from PIL import Image
    rgb = np.asarray(Image.open(a.rgb).convert("RGB"), dtype=np.uint8)
    fov = None
    if a.intrinsics:
        intr = json.load(open(a.intrinsics))
        fov = {c: fov_x_deg_from_intrinsics(intr, c) for c in FOV_X_DEG}
    md = Moge3Depth(a.ckpt, device=a.device, fov_x_deg=fov)
    depth = md(rgb, a.cam)
    Image.fromarray(depth.astype(np.uint16), mode="I;16").save(a.out)
    v = depth[depth > 0]
    print(f"{a.cam}: valid {v.size / depth.size:.3f}, median {np.median(v) if v.size else 0:.0f} mm, "
          f"p1 {np.percentile(v, 1) if v.size else 0:.0f} mm, p99 {np.percentile(v, 99) if v.size else 0:.0f} mm -> {a.out}")


if __name__ == "__main__":
    main()
