#!/usr/bin/env python3
"""Policy server for the real-robot (UR5) experiments.

Loads a twin-trained run directory (config.yaml + dataset_stats.json + checkpoints/weights/step_N.pt) and serves
`infer` requests over a ZeroMQ REP socket (msgpack frames, see wire.py). The robot-side runner (run_robot.py) sends
the 512x512 crops, the MoGe-3 depth of those crops, the 8-D state and, for flex-pi + 4DTac, the pseudo-tactile inputs
built on the robot side (robot/tactile.py); the server returns the next 32-action chunk in raw units.

Deployment overrides of the training config (nothing beyond the run directory is needed):
    model.tactile_expert.init=random  model.tactile_expert.n0_path=null  model.load_text_encoder=false
    model.skip_dit_load_from_pretrain=true  model.action_dit_pretrained_path=null
The prompt context is read from a cache of umT5 encodings (`<run>/text_cache`, see docs/REAL_ROBOT.md).

Streams per request (every stream was dropped at random in training, so these combinations are in distribution):
    RGB (video + DINO) always; point map when --pointmap on (depth = MoGe-3 of the live crops, never sensor depth);
    tactile when --tactile on (given as conditioning: present_tactile=True, joint_tactile=False).

Usage:
    python real/policy_server.py --run-dir flexpi/checkpoints/4dtac/real_4dtac --tactile on --port 5565
    python real/policy_server.py --run-dir flexpi/checkpoints/4dtac/real_flexpi --port 5566

Message types: ping | info | infer {cam_high, cam_left_wrist, depth_high_mm?, depth_wrist_mm?, state8, task,
tactile_vis?, tactile_cond?, action_prefix?}. The socket has no authentication: it binds to loopback by default.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (HERE, REPO / "flexpi" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import model_io as IO  # noqa: E402

TACTILE_MOT_RE = re.compile(r"^mixtures\.tactile\.")
TACTILE_TOP_KEYS = ("tt_patch_embedding", "tt_head", "tactile_encoder")
EVAL_KW = dict(negative_prompt="", text_cfg_scale=1.0, num_inference_steps=4, sigma_shift=None, seed=42,
               rand_device="cpu", tiled=False)
VISUAL_KW = dict(present_video=True, present_dino=True, present_pointmap=True, joint_video=True, joint_dino=True,
                 joint_pointmap=True)


class Timer:
    def __init__(self):
        self.d = {}

    @contextmanager
    def __call__(self, name):
        t0 = time.perf_counter()
        yield
        self.d[name] = self.d.get(name, 0.0) + time.perf_counter() - t0


class PolicyRunner:
    def __init__(self, run_dir, step: int = 5000, text_cache=None, device: str = "cuda", pointmap: str = "on",
                 tactile: str = "off", codec_crf: int = 22, flexpi_root=None, log=print):
        import torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from flexpi.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
        self.torch, self.log, self.device = torch, log, device
        self.run_dir, self.step = Path(run_dir).resolve(), int(step)
        self.ckpt = self.run_dir / "checkpoints" / "weights" / f"step_{self.step:06d}.pt"
        self.stats_path = self.run_dir / "dataset_stats.json"
        self.text_cache = Path(text_cache).resolve() if text_cache else self.run_dir / "text_cache"
        for p in (self.ckpt, self.stats_path, self.run_dir / "config.yaml", self.run_dir / "camera_intrinsics.json"):
            if not p.exists():
                raise FileNotFoundError(p)
        self.intrinsics = json.loads((self.run_dir / "camera_intrinsics.json").read_text())
        self.pointmap, self.tactile_mode, self.codec_crf = pointmap, tactile, int(codec_crf)
        if tactile == "on" and pointmap != "on":
            raise ValueError("--tactile on needs --pointmap on (the tactile inputs are built from the MoGe-3 depth)")
        # ./checkpoints/<model_id>/... (Wan2.2 VAE, DINOv3) resolve against the flexpi root or DIFFSYNTH_MODEL_BASE_PATH
        os.chdir(str(Path(flexpi_root).resolve() if flexpi_root else REPO / "flexpi"))
        cfg = OmegaConf.load(self.run_dir / "config.yaml")
        OmegaConf.set_struct(cfg, False)
        cfg.model.load_text_encoder = False
        cfg.model.skip_dit_load_from_pretrain = True
        cfg.model.action_dit_pretrained_path = None
        te = cfg.model.get("tactile_expert")
        self.has_tactile = bool(te is not None and te.get("enabled", False))
        if self.has_tactile:
            cfg.model.tactile_expert.init = "random"          # every tactile weight comes from the checkpoint
            cfg.model.tactile_expert.n0_path = None
        elif tactile == "on":
            raise ValueError(f"{self.run_dir} has no tactile expert: serve it with --tactile off")
        t0 = time.perf_counter()
        self.model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=device)
        payload = self.model.load_checkpoint(str(self.ckpt))
        self.model = self.model.to(device).eval()
        if hasattr(self.model, "prepare_for_inference"):
            self.model.prepare_for_inference(torch_compile=False, torch_compile_mode="reduce-overhead", quantization=None)
        self.tactile_check = self._assert_tactile_loaded(payload) if self.has_tactile else None
        del payload
        self.t_load = time.perf_counter() - t0
        self.processor = instantiate(cfg.data.train.processor).eval()
        self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(self.stats_path)))
        nf, ratio = int(cfg.data.train.num_frames), int(cfg.data.train.action_video_freq_ratio)
        self.action_horizon, self.num_video_frames = nf - 1, (nf - 1) // ratio + 1
        assert str(cfg.model.composite_layout) == IO.LAYOUT_NAME, cfg.model.composite_layout
        self.layout = IO.Layout()
        self.K = torch.from_numpy(IO.intrinsics_stack(self.intrinsics)).to(device)
        self.infer_sig = set(inspect.signature(self.model.infer_action).parameters)
        self.contexts = {}
        self.log(f"[server] {self.run_dir.name} step {self.step} loaded in {self.t_load:.1f}s; pointmap={pointmap} "
                 f"tactile={tactile} codec_crf={self.codec_crf}")

    def _assert_tactile_loaded(self, payload: dict) -> dict:
        """Every tactile-expert, tactile-head and renderer tensor of the built model must equal the checkpoint's."""
        torch = self.torch
        msd, ck = self.model.mot.state_dict(), payload["mot"]
        keys = sorted(k for k in msd if TACTILE_MOT_RE.match(k))
        missing = [k for k in keys if k not in ck]
        if missing:
            raise RuntimeError(f"{len(missing)} tactile-expert keys absent from the checkpoint: {missing[:5]}")
        diff = [k for k in keys if not torch.equal(msd[k].detach().cpu(), ck[k].to(msd[k].dtype))]
        if diff:
            raise RuntimeError(f"{len(diff)} tactile-expert tensors differ from the checkpoint: {diff[:5]}")
        rep = {"mot_tactile_keys": len(keys)}
        for key in TACTILE_TOP_KEYS:
            mod = getattr(self.model, key, None)
            if mod is None or key not in payload:
                raise RuntimeError(f"{key} missing from the model or the checkpoint")
            sd, cks = mod.state_dict(), payload[key]
            if set(sd) != set(cks) or any(not torch.equal(sd[k].detach().cpu(), cks[k].to(sd[k].dtype)) for k in sd):
                raise RuntimeError(f"{key}: tensors differ from the checkpoint")
            rep[f"{key}_tensors"] = len(sd)
        return rep

    def context(self, task: str):
        if task not in self.contexts:
            ctx, mask = IO.load_text_context(self.text_cache, task)
            self.contexts[task] = (ctx.unsqueeze(0).to(self.device), mask.unsqueeze(0).to(self.device))
        return self.contexts[task]

    def stream_kw(self) -> dict:
        kw = dict(VISUAL_KW)
        if self.pointmap == "off":
            kw.update(present_pointmap=False, joint_pointmap=False)
        if self.has_tactile:
            kw.update(present_tactile=self.tactile_mode == "on", joint_tactile=False)
        return kw

    def infer(self, msg: dict) -> dict:
        torch = self.torch
        T = Timer()
        with T("total"):
            with T("codec"):
                fa = IO.h264_roundtrip(np.asarray(msg["cam_high"], np.uint8), self.codec_crf)
                fw = IO.h264_roundtrip(np.asarray(msg["cam_left_wrist"], np.uint8), self.codec_crf)
            with T("inputs"):
                comp, per_cam = self.layout.rgb_tensors(fa, fw, self.device, self.model.torch_dtype)
                pcd = None
                if self.pointmap == "on":
                    pcd = IO.depth_tensors(np.asarray(msg["depth_high_mm"]), np.asarray(msg["depth_wrist_mm"]), self.device)
                proprio = IO.normalize_proprio(np.asarray(msg["state8"], np.float32), self.processor).to(self.device)
                ctx, mask = self.context(str(msg["task"]))
            tac_kw = {}
            if self.has_tactile and self.tactile_mode == "on":
                vis = np.ascontiguousarray(np.asarray(msg["tactile_vis"], np.float32))
                cond = np.ascontiguousarray(np.asarray(msg["tactile_cond"], np.float32))
                if vis.shape != (2, 392, 7) or cond.shape != (26,) or not (np.isfinite(vis).all() and np.isfinite(cond).all()):
                    raise ValueError(f"tactile_vis {vis.shape} / tactile_cond {cond.shape}: expected finite (2, 392, 7) / (26,)")
                tac_kw = dict(tactile_vis=torch.from_numpy(vis).view(1, 1, 2, 392, 7).to(self.device),
                              tactile_cond=torch.from_numpy(cond).view(1, 1, 26).to(self.device), tactile_geom={})
            kw = dict(input_image=comp, action_horizon=self.action_horizon, proprio=proprio, per_cam=per_cam,
                      per_cam_depth=pcd, camera_intrinsics=self.K, context=ctx, context_mask=mask,
                      num_video_frames=self.num_video_frames, **tac_kw, **EVAL_KW, **self.stream_kw())
            prefix = msg.get("action_prefix")
            if prefix is not None:          # real-time chunking: continue the actions the robot has committed
                if "action_inpaint" not in self.infer_sig:
                    raise ValueError("this flexpi build has no action_inpaint")
                kw["action_inpaint"] = IO.action_inpaint_tensors(prefix, self.processor, self.action_horizon,
                                                                 int(self.model.action_expert.action_dim), self.device)
            with T("infer"):
                with torch.no_grad():
                    out = self.model.infer_action(**kw)
                torch.cuda.synchronize()
            raw7 = IO.denormalize_action(out["action"], self.processor)[0].astype(np.float32)     # [32, 7]
        return {"ok": True, "actions_raw7": raw7, "timing": T.d}

    def info(self) -> dict:
        return {"ok": True, "run_dir": self.run_dir.name, "step": self.step, "tactile": self.has_tactile,
                "tactile_mode": self.tactile_mode, "pointmap": self.pointmap, "codec_crf": self.codec_crf,
                "stream_kw": self.stream_kw(), "action_horizon": self.action_horizon, "t_load_s": self.t_load,
                "tactile_check": self.tactile_check}

    def handle(self, msg: dict) -> dict:
        try:
            t = msg.get("type", "infer")
            if t == "ping":
                return {"ok": True, "pong": time.time()}
            if t == "info":
                return self.info()
            if t == "infer":
                return self.infer(msg)
            return {"ok": False, "error": f"unknown message type {t!r}"}
        except Exception as e:      # the client gets the traceback; the server keeps serving
            return {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}


def serve(runner: PolicyRunner, port: int, bind: str, stop=None):
    import zmq
    from wire import pack, unpack
    sock = zmq.Context.instance().socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(f"{bind}:{port}")
    runner.log(f"[server] listening on {bind}:{port}")
    try:
        while stop is None or not stop.is_set():
            if sock.poll(500) == 0:
                continue
            sock.send(pack(runner.handle(unpack(sock.recv()))))
    finally:
        sock.close(linger=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--step", type=int, default=5000)
    ap.add_argument("--text-cache", default=None, help="umT5 context cache (default: <run-dir>/text_cache)")
    ap.add_argument("--pointmap", default="on", choices=("on", "off"))
    ap.add_argument("--tactile", default="off", choices=("on", "off"))
    ap.add_argument("--codec-crf", type=int, default=22, help="x264 CRF of the training videos (twin datasets: 22)")
    ap.add_argument("--port", type=int, default=5565)
    ap.add_argument("--bind", default="tcp://127.0.0.1", help="loopback by default: the socket has no authentication")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import signal
    import threading
    runner = PolicyRunner(a.run_dir, a.step, a.text_cache, a.device, a.pointmap, a.tactile, a.codec_crf)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    serve(runner, a.port, a.bind, stop=stop)


if __name__ == "__main__":
    main()
