"""FastAPI policy server for 4DTac under UniVTac evaluation.

Run with `envs/eval/bin/python` (torch 2.7.1 + numpy 1.26.4 + flex-pi + MoGe-3).
The Isaac Lab eval process talks to it over HTTP, because Isaac Lab pins
torch 2.5.1 and transformers 5.x while flex-pi pins torch 2.7.1 and
transformers 4.49 -- the two stacks cannot share an interpreter. This mirrors
UniVTac's own `policy/smolvla/smolvla_server.py`, which exists for exactly the
same reason.

The server holds BOTH the policy and MoGe-3, so a request carries only raw
observations and returns an action chunk. Keeping MoGe on this side matters:
the gel geometry must be produced from the same code path, with the same
constants, that produced the cached geometry during training.

    envs/eval/bin/python -m univtac_policy.FlexPiTactile.flexpi_server \
        --ckpt <run>/checkpoints/weights/step_XXXXXX.pt --port 8730
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request

GELS = ["left_gsmini", "right_gsmini"]

# The NEW 4DTac arm's feature builder. Imported, never restated -- see _tactile_vis.
# Loaded lazily so the baseline arm does not need the flexpi model package on the
# path at import time.
_MC = None


def _mc():
    """scripts/tactile/build_moge_cache.py as a module (its MoGe import is inside
    main(), so importing it here costs nothing and pulls in no CUDA)."""
    global _MC
    if _MC is None:
        import importlib.util
        here = Path(__file__).resolve()
        cand = [here.parents[2] / "scripts/tactile/build_moge_cache.py"]
        src = next((c for c in cand if c.is_file()), None)
        if src is None:
            raise FileNotFoundError(f"build_moge_cache.py not found; tried {cand}")
        spec = importlib.util.spec_from_file_location("_moge_cache_ref", src)
        _MC = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_MC)
    return _MC

# The T5 cache is keyed by the sha256 of the FULL instruction that training
# used, so the prompt has to be rebuilt exactly -- the simulator's own
# `task.instruction` string is not what was cached. These are the per-task
# strings scripts/tactile/convert_univtac_to_lerobot.py wrote into
# meta/tasks.jsonl, wrapped in flex-pi's DEFAULT_PROMPT. All 8 verified to hash
# into the cache.
DEFAULT_PROMPT = ("A video recorded from a robot's point of view executing "
                  "the following instruction: {task}")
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
TILE = 128
GEL_EXTENT_M = (0.0186, 0.0143)
RELIEF_M = 0.006
# Measured from the dataset over 1427 frames spanning all 8 tasks: the pads sit
# at an exact offset in the EE frame, residual RMS 6.2e-9 m. See
# deploy_policy.py::_gel_poses.
GEL_Y0 = 0.03159
GEL_Z = 0.11841
HEAD_POS = np.array([0.554, 1.0, 0.150], np.float64)
HEAD_QUAT_WXYZ = np.array([0.0, 0.0, 0.707, 0.707], np.float64)


def quat_to_R(q):
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y),
    ], axis=-1).reshape(*q.shape[:-1], 3, 3)


def R_to_rotvec(R):
    tr = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0)/2.0, -1.0, 1.0)
    th = np.arccos(tr)
    v = np.stack([R[..., 2, 1]-R[..., 1, 2],
                  R[..., 0, 2]-R[..., 2, 0],
                  R[..., 1, 0]-R[..., 0, 1]], axis=-1)
    small = th < 1e-6
    den = np.where(small, 1.0, 2.0*np.sin(th))
    return np.where(small[..., None], v*0.5, v/den[..., None]*th[..., None])


def _decode(b64, shape, dtype):
    return np.frombuffer(base64.b64decode(b64), dtype=dtype).reshape(shape)


class Server:
    def __init__(self, a):
        os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", a.diffsynth_base)
        import hydra
        from hydra import compose, initialize_config_dir
        with initialize_config_dir(config_dir=str(Path(a.flexpi_repo)/"configs"),
                                   version_base=None):
            self.cfg = compose(config_name="train", overrides=[f"task={a.task_config}"])
        self.model = hydra.utils.instantiate(self.cfg.model, _convert_="all")
        self.model.load_checkpoint(a.ckpt, optimizer=None, strict_shape=False)
        self.model.eval()
        # [pointmap] FLEXPI_POINTMAP=1: feed MoGe pseudo-depth to the pointmap stream as training did
        self.pointmap_on = os.environ.get("FLEXPI_POINTMAP", "") == "1"
        if self.pointmap_on:
            self.depth_scale = float(json.loads(Path(a.moge_scale_json).read_text())["moge_metric_scale"])
            self.depth_max_mm = float(os.environ.get("FLEXPI_DEPTH_MAX_M", "4.0")) * 1000.0
            print(f"[server] POINTMAP ON: MoGe depth x{self.depth_scale:.4f}, clip {self.depth_max_mm:.0f} mm", flush=True)
        self.device = self.model.device
        self.tactile_on = (not self.model._tactile_globally_off) and not a.no_tactile
        self.tac_present = self.tac_joint = self.tactile_on
        print(f"[server] tactile stream: {'ON' if self.tactile_on else 'OFF (baseline arm)'}",
              flush=True)

        self.moge = None
        self._moge_cache = {}          # [pointmap] per-request MoGe outputs keyed by id(frame)
        if self.tactile_on:
            from moge.model.v3 import MoGeModel
            self.moge = MoGeModel.from_pretrained(a.moge_ckpt).to(self.device).eval()
            self.moge_scale = float(json.loads(Path(a.moge_scale_json).read_text())
                                    ["moge_metric_scale"])
            print(f"[server] MoGe-3 loaded, metric scale {self.moge_scale:.4f}", flush=True)
        if os.environ.get("FLEXPI_POINTMAP", "") == "1" and self.moge is None:   # [pointmap] baseline arm
            from moge.model.v3 import MoGeModel
            self.moge = MoGeModel.from_pretrained(a.moge_ckpt).to(self.device).eval()


        self.stats = json.loads(Path(a.dataset_stats).read_text())
        # State re-wrap the checkpoint was trained with (data.*.action_state_transforms
        # -> WrapAngleBranchCut). Read from the run's own config.yaml beside the stats
        # so a checkpoint trained without it keeps the raw (-pi, pi] rotvec. The
        # transform's docstring: any path that builds `state` itself MUST apply it.
        self.state_wraps = []
        run_cfg = Path(a.dataset_stats).with_name("config.yaml")
        if run_cfg.is_file():
            import yaml

            def _walk(o):
                if isinstance(o, dict):
                    for k, v in o.items():
                        if k == "action_state_transforms" and isinstance(v, list):
                            for t in v:
                                if isinstance(t, dict) and str(t.get("_target_", "")).endswith("WrapAngleBranchCut"):
                                    w = (tuple(int(d) for d in t.get("dims", (3,))), float(t.get("center", np.pi)))
                                    if w not in self.state_wraps:
                                        self.state_wraps.append(w)
                        else:
                            _walk(v)
                elif isinstance(o, list):
                    for x in o:
                        _walk(x)
            _walk(yaml.safe_load(run_cfg.read_text()))
        print(f"[flexpi_server] state re-wrap from {run_cfg if run_cfg.is_file() else 'none'}: "
              f"{self.state_wraps or 'off'}", flush=True)
        self.text_cache = Path(a.text_embed_cache)
        self.num_inference_steps = a.num_inference_steps
        self._ctx_cache = {}

        T = self._head_cam_to_world()
        self.R_wc, self.t_wc = T[:3, :3].T, T[:3, 3]

        # Per-episode state for the NEW 4DTac arm. `causal_features` is defined over
        # the episode prefix, so the server is no longer stateless; _episode_reset
        # drops this at every episode boundary.
        self._ep_id = None
        self._pose_hist = []
        self.vis_arm = bool(getattr(a, "tactile_vis", False))
        if self.vis_arm:
            from flexpi.models.visual_tactile_encoder import (  # noqa: F401
                causal_features, collapse_gel_axis)
            globals()["causal_features"] = causal_features
            globals()["collapse_gel_axis"] = collapse_gel_axis
            print("[server] 4DTac arm: 3-stage (tactile_vis, 26-D cond, head+wrist, "
                  "stateful per episode)", flush=True)

    @staticmethod
    def _head_cam_to_world():
        # UniVTac pins the head camera in envs/_base_task.py with convention
        # "opengl" (-Z forward, +Y up); MoGe works in OpenCV (+Z fwd, +Y down).
        R_gl = quat_to_R(HEAD_QUAT_WXYZ)
        T = np.eye(4)
        T[:3, :3] = R_gl @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = HEAD_POS
        return T

    def _gel_poses_from_req(self, req, ee, grip):
        """Prefer the sim's own per-gel poses; fall back to FK reconstruction.

        Training read `/tactile/<gel>/pose` verbatim (left, then right) and the
        two gels carry MIRRORED quaternions. The FK fallback below gives both
        gels the EE orientation, which silently mis-places both gel grids and
        feeds GelDeltaHead a `tactile_cond` the model never saw. Kept only so a
        client that cannot supply poses still runs.
        """
        gp = req.get("gel_poses")
        if gp is not None and len(gp) == 2:
            return [np.asarray(p, np.float64).reshape(-1)[:7] for p in gp]
        if not getattr(self, "_warned_fk_gel", False):
            print("[server] WARNING: no gel_poses in request; falling back to FK "
                  "reconstruction (both gels get the EE quaternion)", flush=True)
            self._warned_fk_gel = True
        return self._gel_poses(ee, grip)

    def _gel_poses(self, ee, grip):
        R = quat_to_R(ee[3:])
        y = GEL_Y0 + grip
        return [np.concatenate([ee[:3] + R @ np.array([0.0, s*y, GEL_Z]), ee[3:]])
                for s in (+1.0, -1.0)]

    @torch.no_grad()
    def _gel_geometry(self, head_rgb, gel_poses):
        """Must stay byte-for-byte equivalent to label_moge_geometry.py."""
        H, W = head_rgb.shape[:2]
        # NO channel flip here. The offline labeller flips because cv2.imdecode
        # hands it BGR; UniVTac hands us RGB already, so flipping would feed
        # MoGe BGR and silently shift every geometry estimate away from what the
        # cached tactile_geom was built from.
        # rgb[None] + permute(0,3,1,2), matching label_moge_geometry.py's expression.
        # MoGe's fp16 path is stride-sensitive: permute(2,0,1) on the same frame
        # shifts its points by a median 0.63 mm (p95 3.91 mm) against a 6 mm relief
        # full-scale, with an identical mask. This deviated from the labeller for
        # every OLD-arm round up to and including 4dtac5k-rep2; those numbers were
        # produced with the unfixed path.
        x = torch.from_numpy(np.ascontiguousarray(head_rgb)[None]).to(self.device)
        x = x.permute(0, 3, 1, 2).float() / 255.0
        o = self.moge.infer(x, refine_steps=3, apply_mask=True,
                            use_fp16=True, resolution_level=7)
        pts = np.nan_to_num(o["points"].float().cpu().numpy()[0], nan=0.0) * self.moge_scale
        nrm = o["normal"].float().cpu().numpy()[0]
        msk = o["mask"].cpu().numpy()[0]
        fx = 1.94 / 2.688 * W
        cx, cy = W/2.0, H/2.0

        ys = np.linspace(-GEL_EXTENT_M[1]/2, GEL_EXTENT_M[1]/2, TILE)
        xs = np.linspace(-GEL_EXTENT_M[0]/2, GEL_EXTENT_M[0]/2, TILE)
        gy, gx = np.meshgrid(ys, xs, indexing="ij")
        local = np.stack([gx, gy, np.zeros_like(gx)], -1).reshape(-1, 3)

        out = np.zeros((len(GELS), 4, TILE, TILE), np.float32)
        for gi, pose in enumerate(gel_poses):
            R = quat_to_R(pose[3:])
            gw = local @ R.T + pose[:3]
            gc = (gw - self.t_wc) @ self.R_wc.T
            n_c = self.R_wc @ R[:, 2]
            z = np.maximum(gc[:, 2], 1e-6)
            u = np.clip((gc[:, 0]/z*fx + cx).round().astype(np.int32), 0, W-1)
            v = np.clip((gc[:, 1]/z*fx + cy).round().astype(np.int32), 0, H-1)
            surf, nn, ok = pts[v, u], nrm[v, u], msk[v, u]
            sd = ((surf - gc) * n_c[None, :]).sum(1)
            ref = float(np.median(sd[ok])) if ok.any() else 0.0
            relief = np.where(ok, np.clip((sd - ref)/RELIEF_M, -1.0, 1.0), 1.0)
            out[gi, 0] = relief.reshape(TILE, TILE)
            out[gi, 1:] = np.where(ok[:, None], nn, 0.0).reshape(TILE, TILE, 3).transpose(2, 0, 1)
        return out

    # ---- NEW 4DTac (3-stage) pseudo-tactile: tactile_vis + 26-D cond ----------
    #
    # Mirrors scripts/tactile/build_moge_cache.py by IMPORTING its geometry rather
    # than restating it. The handoff's requirement is that training, the stage-2
    # dataset and this server agree byte for byte; the only way to guarantee that
    # is to call the same code, so quat_to_R, project_gel_midpoint,
    # head_cam_to_world, wrist_cam_to_world and pool_to_grid all come from the
    # builder, and causal_features from the model package. Nothing here is a
    # re-derivation.
    @torch.no_grad()
    def _moge(self, rgb):
        """[H,W,3] uint8 RGB -> (points, normals, mask) in the camera frame.

        Same settings as the cache builder (refine_steps=3, apply_mask=True,
        fp16, resolution_level=7). RGB is already RGB from UniVTac -- see the
        note in _gel_geometry; flipping here would shift every estimate.
        """
        # Build the tensor EXACTLY as build_moge_cache.py does: rgb[None] then
        # permute(0,3,1,2). This is not cosmetic. MoGe's fp16 path is sensitive to
        # the input's stride pattern, and the obvious alternative
        # (permute(2,0,1).unsqueeze(0)) yields points differing by up to 0.86 m on
        # an identical frame -- measured, with identical masks, and .contiguous()
        # does NOT fix it. Both tensors hold the same values; only the layout the
        # kernels see differs. Deviating here silently breaks train/deploy parity.
        # [fix 2026-10-08] FLEXPI_MOGE_SWAP_RB=1: give MoGe the R/B-swapped frame. Both training caches saw that order:
        # the pointmap labels (label_moge_geometry.py flips cv2-decoded HDF5 frames; stored depth matches the flipped
        # frame to 0.4-1.3 mm, the as-is frame only to 61-77 mm median) and moge_tac (built from the R/B-swapped mp4s).
        # Default off so earlier runs stay reproducible. The cache key below is still id(rgb), so pointmap and tactile
        # keep sharing one MoGe pass.
        if os.environ.get("FLEXPI_MOGE_SWAP_RB", "") == "1":
            x = torch.from_numpy(np.ascontiguousarray(rgb[..., ::-1])[None]).to(self.device)
        else:
            x = torch.from_numpy(np.ascontiguousarray(rgb)[None]).to(self.device)
        x = x.permute(0, 3, 1, 2).float() / 255.0
        k = id(rgb)
        c = self._moge_cache.get(k)
        if c is None:
            o = self.moge.infer(x, refine_steps=3, apply_mask=True,
                                use_fp16=True, resolution_level=7)
            c = {"points": o["points"].float().cpu().numpy()[0],
                 "normal": o["normal"].float().cpu().numpy()[0],
                 "mask": o["mask"].cpu().numpy()[0],
                 "depth": o["depth"].float().cpu().numpy()[0]}
            self._moge_cache[k] = c
        return (c["points"], c["normal"], c["mask"])

    @torch.no_grad()
    def _tactile_vis(self, head_rgb, wrist_rgb, pose14, task_name):
        """-> [2 views, 392 tokens, 7], the per-frame slice of the moge_tac cache.

        MoGe runs on the FULL frame for both cameras and the HEAD pointmap is
        cropped afterwards: feeding MoGe a crop makes it return points in the
        crop's own estimated camera frame, which invalidates camera->world.
        """
        B = _mc()
        cam = B.HEAD_CAMS.get(task_name, B._BASE)
        R_hw, t_hw = B.head_cam_to_world(cam)
        sc = B.MOGE_SCALE.get(task_name, 1.307)          # PER TASK, not the global
        H_, W_ = head_rgb.shape[:2]

        hp, hn, hm = self._moge(head_rgb)
        wp, wn, wm = self._moge(wrist_rgb)
        hp, wp = hp * sc, wp * sc

        pose = np.asarray(pose14, np.float64).reshape(1, 14)
        uv = B.project_gel_midpoint(pose, cam, W_, H_)[0]
        Rw_w, tw_w = B.wrist_cam_to_world(pose[0])

        Hi, Wi = hm.shape
        C = B.CROP
        cu = int(np.clip(uv[0], C // 2, Wi - C // 2))
        cv_ = int(np.clip(uv[1], C // 2, Hi - C // 2))
        sl = (slice(cv_ - C // 2, cv_ + C // 2), slice(cu - C // 2, cu + C // 2))

        views = [(hp[sl], hn[sl], hm[sl], R_hw, t_hw),
                 (wp, wn, wm, Rw_w, tw_w)]
        out = np.zeros((B.GELS, 2, B.GRID * B.GRID, B.CH), np.float32)
        for v, (pts, nrm, msk, Rcw, tcw) in enumerate(views):
            pw = np.nan_to_num(pts, nan=0.0, posinf=0.0, neginf=0.0) @ Rcw.T + tcw
            nw = np.nan_to_num(nrm, nan=0.0, posinf=0.0, neginf=0.0) @ Rcw.T
            ok = np.asarray(msk, bool) & np.isfinite(pts).all(-1)
            for g in range(B.GELS):
                Rg = B.quat_to_R(pose[0, g * 7 + 3: g * 7 + 7])
                tg = pose[0, g * 7: g * 7 + 3]
                pg = (pw - tg) @ Rg
                if B.RANGE_M[v] is None:
                    r = np.linalg.norm(pg, axis=-1)
                    med = np.median(r[ok]) if ok.any() else 1.0
                    pg = pg / max(med, 1e-6)             # wrist: scale-free
                    near, norm = ok, 1.0
                else:
                    near = ok & (np.linalg.norm(pg, axis=-1) < B.RANGE_M[v])
                    norm = B.POS_NORM[v]
                out[g, v] = B.pool_to_grid(pg, nw @ Rg, near, norm)
        # cache layout is [T, gel, view, P, C]; collapse to [T, view, gel*P, C]
        return collapse_gel_axis(out[None].astype(np.float16))[0]

    def _episode_reset(self, episode_id):
        """Drop the per-episode buffer when the harness crosses an episode boundary.

        Without this, sep_min (the object-width proxy) and the EMAs carry over from
        the previous episode for the whole run. That neither crashes nor looks
        wrong -- it just degrades every episode after the first.
        """
        # One history PER episode id: a server serves several eval workers whose /infer
        # calls interleave, so a single buffer reset on id change wiped them on every call.
        hists = self.__dict__.setdefault("_hists", {})
        new = episode_id not in hists
        if new:
            hists[episode_id] = []
            while len(hists) > 32:                       # drop the oldest finished episodes
                hists.pop(next(iter(hists)))
        self._ep_id = episode_id
        self._pose_hist = hists[episode_id]
        return new

    def _tactile_cond26(self, pose14):
        """[14 gel pose] + [12 causal prefix features] = 26.

        causal_features is imported from the model package, never reimplemented:
        stage-1 training, the stage-2 dataset and this server must agree on its
        ordering and scaling exactly, and a disagreement loads cleanly through
        strict=True while rendering a wrong canvas.
        """
        self._pose_hist.append(np.asarray(pose14, np.float64).reshape(14))
        prefix = np.stack(self._pose_hist)               # [n, 14]
        f = causal_features(prefix)[-1].copy()
        return np.concatenate([prefix[-1], f]).astype(np.float32)

    def _context(self, instruction, task_name=None):
        """Cached T5 embedding, keyed on the instruction TRAINING used.

        Resolves by task name first: the simulator's `task.instruction` differs
        from the string the converter wrote, and a mismatch is a hard failure
        (there is no text encoder in the model to fall back on).
        """
        if task_name in TASK_PROMPTS:
            instruction = DEFAULT_PROMPT.format(task=TASK_PROMPTS[task_name])
        elif not instruction.startswith("A video recorded"):
            instruction = DEFAULT_PROMPT.format(task=instruction)
        if instruction in self._ctx_cache:
            return self._ctx_cache[instruction]
        import hashlib
        h = hashlib.sha256(instruction.encode()).hexdigest()
        hits = list(self.text_cache.glob(f"{h}.*.pt"))
        if not hits:
            raise HTTPException(500, f"no cached T5 embedding for {instruction!r} "
                                     f"(hash {h[:12]}) in {self.text_cache}")
        blob = torch.load(hits[0], map_location=self.device)
        ctx = (blob["context"] if isinstance(blob, dict) else blob)
        ctx = ctx.unsqueeze(0).to(self.device, torch.float32)
        # The cache stores all 128 T5 slots; only the first `mask` rows are real
        # text, the rest hold pad-token embeddings (non-zero). Training zeroes
        # those rows and still passes an all-ones mask, so mirror that exactly —
        # feeding the pad rows as live text costs ~2x the action error.
        if isinstance(blob, dict) and blob.get("mask") is not None:
            keep = blob["mask"].to(self.device).reshape(1, -1, 1) > 0
            ctx = ctx * keep
        mask = torch.ones(ctx.shape[:2], dtype=torch.bool, device=self.device)
        self._ctx_cache[instruction] = (ctx, mask)
        return ctx, mask

    @torch.no_grad()
    def infer(self, req):
        self._moge_cache = {}
        import cv2
        from flexpi.per_cam_compose import compose_from_per_cam

        head = _decode(req["head_rgb"], req["rgb_shape"], np.uint8)
        wrist = _decode(req["wrist_rgb"], req["rgb_shape"], np.uint8)
        if os.environ.get("FLEXPI_JPEG_ROUNDTRIP", "") == "1":     # match the recorder's JPEG generation
            import cv2
            def _jpeg(x):
                ok, enc = cv2.imencode(".jpg", np.ascontiguousarray(x))
                return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else x
            head, wrist = _jpeg(head), _jpeg(wrist)
        ee = np.asarray(req["ee"], np.float64)
        grip = float(req["gripper_qpos"])

        def to_cam(img):
            t = torch.from_numpy(cv2.resize(img, (320, 256),
                                            interpolation=cv2.INTER_AREA).copy())
            return (t.permute(2, 0, 1).float()/127.5 - 1.0).unsqueeze(1).unsqueeze(0).to(self.device)

        # The training mp4s have R and B swapped (the converter piped RGB frames
        # to ffmpeg as bgr24), so the model only knows swapped colours. Feed it
        # the same. Drop this once the dataset is re-encoded as rgb24.
        per_cam = {"cam_high": to_cam(head[..., ::-1]),
                   "cam_left_wrist": to_cam(wrist[..., ::-1])}
        per_cam["cam_right_wrist"] = torch.full_like(per_cam["cam_high"], -1.0)

        pcd = None
        if self.pointmap_on:   # [pointmap] same recipe as label_moge_geometry.py (see module note)
            pcd = {}
            for cam, img in (("cam_high", head), ("cam_left_wrist", wrist)):
                self._moge(img)
                d = np.nan_to_num(self._moge_cache[id(img)]["depth"] * self.depth_scale, nan=0.0, posinf=0.0, neginf=0.0)
                mm = np.clip(d * 1000.0, 0, self.depth_max_mm).astype(np.uint16)
                pcd[cam] = torch.from_numpy(mm.astype(np.int32)).reshape(1, 1, *mm.shape).to(self.device)
            pcd["cam_right_wrist"] = torch.zeros_like(pcd["cam_left_wrist"])   # synthetic zero slot
        geom = cond = vis = None
        if self.tactile_on:
            poses = self._gel_poses_from_req(req, ee, grip)
            if self.vis_arm:
                # NEW 4DTac (3-stage). Stateful: the episode buffer must be dropped
                # at the boundary or sep_min carries over and the object-width proxy
                # is wrong for the rest of the run, silently.
                self._episode_reset(req.get("episode_id"))
                pose14 = np.concatenate(poses).astype(np.float64)
                # Causal cond terms are per-frame: append the poses of the frames executed
                # since the last /infer (client sends them; the last one is `pose14`).
                for _p in (req.get("gel_pose_hist") or [])[:-1]:
                    self._pose_hist.append(np.asarray(_p, np.float64).reshape(14))
                if len(self._pose_hist) < 40:
                    print(f"[server] cond prefix: {len(self._pose_hist)+1} poses after this /infer (hist sent {len(req.get('gel_pose_hist') or [])})", flush=True)
                v = self._tactile_vis(head, wrist, pose14, req.get("task_name"))
                vis = torch.from_numpy(v.astype(np.float32)
                                       ).unsqueeze(0).unsqueeze(0).to(self.device)
                cond = torch.from_numpy(self._tactile_cond26(pose14)
                                        ).view(1, 1, -1).to(self.device)
                geom = {}          # VisualTactileRenderer consumes no per-gel geometry
            else:
                g = self._gel_geometry(head, poses)
                geom = {n: torch.from_numpy(g[i]).unsqueeze(0).unsqueeze(0).to(self.device)
                        for i, n in enumerate(["gel_left", "gel_right"])}
                cond = torch.from_numpy(np.concatenate(poses).astype(np.float32)
                                        ).view(1, 1, -1).to(self.device)

        video = compose_from_per_cam(per_cam, **self.model._layout_kwargs())
        ctx, ctx_mask = self._context(req.get("instruction", ""),
                                      req.get("task_name"))

        st = self.stats["state"]["default"]
        raw = np.concatenate([ee[:3], R_to_rotvec(quat_to_R(ee[3:])),
                              [grip, grip]])          # 8-D, matches shape_meta.state
        for dims, center in self.state_wraps:   # same formula as WrapAngleBranchCut.forward
            for d in dims:
                raw[d] = np.remainder(raw[d] - center + np.pi, 2 * np.pi) - np.pi + center
        nrm = ((raw - np.asarray(st["global_mean"]))
               / np.maximum(np.asarray(st["global_std"]), 1e-6))
        pro = np.zeros(32, np.float32)
        pro[[0, 1, 2, 3, 4, 5, 18, 19]] = nrm

        pred = self.model.infer_action(
            prompt=None, input_image=video[:, :, 0],
            action_horizon=self.cfg.data.train.num_frames - 1,
            # Must match what training built (robot_video_dataset:
            # range(0, num_frames, action_video_freq_ratio) -> 9 frames), which is
            # also what the LIBERO eval computes. At 1 the video/DINO streams
            # collapse to the anchor frame and the action tokens attend to no
            # predicted future, which shrinks the predicted actions ~2-3x.
            num_video_frames=(int(self.cfg.data.train.num_frames) - 1)
            // int(self.cfg.data.train.action_video_freq_ratio) + 1,
            proprio=torch.from_numpy(pro).unsqueeze(0).to(self.device),
            context=ctx, context_mask=ctx_mask,
            per_cam=per_cam, per_cam_depth=pcd,
            camera_intrinsics=self._K(),
            num_inference_steps=self.num_inference_steps,
            tactile_geom=geom, tactile_cond=cond, tactile_vis=vis,
            present_tactile=self.tac_present, joint_tactile=self.tac_joint,
            present_video=True, present_dino=True, present_pointmap=self.pointmap_on,
            joint_video=True, joint_dino=True, joint_pointmap=self.pointmap_on,
        )
        at = self.stats["action"]["default"]
        a = pred["action"].detach().float().cpu().numpy()[:, [0, 1, 2, 3, 4, 5, 18]]
        a = (a * np.maximum(np.asarray(at["global_std"]), 1e-6)
             + np.asarray(at["global_mean"]))         # 7-D raw [dpos, drotvec, grip]
        return {"action": a.tolist(), "tactile": bool(self.tactile_on)}

    def _K(self):
        W, H = 480, 270
        fx = 1.94/2.688*W
        K = torch.tensor([[fx, 0, W/2.], [0, fx, H/2.], [0, 0, 1.]], dtype=torch.float32)
        # cam_high and cam_left_wrist are real; cam_right_wrist is the synthetic
        # zero slot, for which training stores IDENTITY, not the real K. Inert
        # while the pointmap stream is off (only that encoder reads K), but it
        # would silently misproject the synthetic slot once depth is fed.
        return torch.stack([K, K, torch.eye(3, dtype=torch.float32)]).unsqueeze(0).to(self.device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--port", type=int, default=8730)
    _flexpi = Path(__file__).resolve().parents[2] / "flexpi"
    p.add_argument("--flexpi-repo", default=str(_flexpi))
    p.add_argument("--task-config", default="univtac_4dtac")
    p.add_argument("--diffsynth-base", default=str(_flexpi / "checkpoints"))
    p.add_argument("--moge-ckpt", default=str(_flexpi / "checkpoints/moge-3-vitl/model.pt"))
    p.add_argument("--moge-scale-json", default=str(_flexpi / "data/univtac_lerobot/moge_scale.json"))
    p.add_argument("--dataset-stats", required=True)
    p.add_argument("--text-embed-cache", default=str(_flexpi / "data/text_embeds_cache/univtac"))
    p.add_argument("--num-inference-steps", type=int, default=4)
    p.add_argument("--tactile-vis", action="store_true",
                   help="4DTac: build the renderer inputs (MoGe-3 on head AND wrist, pooled "
                        "into each pad's frame) and the 26-D kinematic condition, keeping "
                        "per-episode state for its causal terms. Required for 4DTac checkpoints.")
    p.add_argument("--no-tactile", action="store_true",
                   help="baseline arm: run the same checkpoint with the stream off")
    a = p.parse_args()

    srv = Server(a)
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"ok": True, "tactile": srv.tactile_on}

    @app.post("/infer")
    async def infer(request: Request):
        # Log the traceback server-side: FastAPI turns an unhandled exception
        # into a bare 500 with no detail, which makes remote debugging blind.
        import traceback
        try:
            return srv.infer(await request.json())
        except Exception:
            traceback.print_exc()
            raise

    print(f"[server] listening on :{a.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="info")


if __name__ == "__main__":
    main()
