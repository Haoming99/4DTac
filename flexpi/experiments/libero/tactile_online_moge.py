"""[moge_tac] Online MoGe-3 pseudo-tactile inputs for the flex-pi + 4DTac LIBERO checkpoint.

The checkpoint was trained on `moge_tac` tokens built offline by scripts/tactile/libero_moge_cache.py and gel poses
from scripts/tactile/libero_gel_pose.py. This module rebuilds, at every policy step, the SAME definition from the
live simulator by IMPORTING those two scripts instead of restating them:

  * gel poses   -- libero_gel_pose.gel_poses_from_hand on the live hand pose in the ROBOT BASE frame and the two
                   finger joint openings (|q|), exactly what the training gel_pose/episode_*.npy hold
                   (that script ran FK on the dataset's joint_state/gripper_state, i.e. robot0_joint_pos /
                   robot0_gripper_qpos, which are these qpos entries);
  * RGB         -- agentview and robot0_eye_in_hand rendered at 512x512 through robosuite's MjSim.render (the
                   training frames' grid; the policy's own cameras stay at 256). The raw OpenGL buffer is put in the
                   LeRobot disk convention ([::-1, ::-1], get_libero_image's), then libero_moge_cache.unmirror is
                   applied, exactly as the offline cache did to the decoded mp4 frames;
  * codec       -- the training frames were decoded x264 crf-18 yuv420p mp4s; raw renders make MoGe-3 read the scene
                   3.4 % nearer on average (median-depth ratio render/mp4 0.966, 80 % of 128 frames below 1), which
                   the per-task scale (calibrated on mp4 frames) does not undo. A single-frame x264 crf-18 round trip
                   removes that bias (ratio 1.000, 49 % below 1), so input_codec="h264" is the default;
  * MoGe-3      -- libero_moge_cache.Moge (same checkpoint, refine_steps=3, apply_mask, fp16, resolution_level=7);
  * scale       -- the per-task constant from the training run's moge_scale.json ("<suite>/<task>"), written by
                   libero_moge_cache.py --calibrate (median GT/MoGe depth on agentview, 3 demos x 8 frames per
                   task). It is NOT re-estimated at eval time: training multiplied every frame by this constant;
  * tokens      -- libero_moge_cache.episode_tokens (crop 168 around the projected gel midpoint on agentview,
                   wrist extrinsics = hand_from_gel(pose) @ T_hand_wrist, gel-frame pooling/grids/normalisers of
                   scripts/tactile/build_moge_cache.py) on a 1-frame episode;
  * geometry    -- T_base_agentview and T_hand_wrist read LIVE from the sim (same formulas as
                   libero_extract_geometry.py), so LIBERO-Plus camera perturbations are followed; on the standard
                   scenes they equal libero_geometry.json (checked at reset, logged). geometry_source="json" uses
                   the training file instead;
  * tactile_cond-- [14 gel pose] + causal_features over the episode prefix, one prefix entry per policy step
                   (= one LeRobot frame), one prefix entry per policy step.

MoGe + token math run in a child process (moge_tac_worker.py) under the MoGe env the cache was built with
(MOGE_TAC_PY): MoGe-3's refinement needs triton >= 3.4, the
eval env pins triton 3.3.1. The child is started once per eval process and lives on the same GPU.
"""
import atexit
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

_REPO = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = Path(os.environ.get("MOGE_TAC_SCRIPTS_DIR", _REPO / "scripts" / "tactile"))
MOGE_EVAL = Path(os.environ.get("MOGE_TAC_DIR", _REPO / "scripts" / "eval" / "libero"))
RES = 512
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_gel_pose_module():
    """scripts/tactile/libero_gel_pose.py (FK gel mount: gel_poses_from_hand, FINGERS)."""
    return _load("libero_gel_pose", SCRIPTS_DIR / "libero_gel_pose.py")


class MogeTacWorker:
    """Client of moge_tac_worker.py (one child process per eval process)."""
    _inst = None

    @classmethod
    def get(cls):
        if cls._inst is None or cls._inst.p.poll() is not None:
            cls._inst = cls()
        return cls._inst

    def __init__(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import moge_tac_worker as W
        self.W = W
        py = os.environ["MOGE_TAC_PY"]
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
        self.p = subprocess.Popen([py, "-s", str(Path(W.__file__).resolve())], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, env=env, bufsize=0)
        self.info = json.loads(W.recv(self.p.stdout))
        print(f"[moge_tac] worker pid {self.p.pid} ready: {self.info}", flush=True)
        atexit.register(self.close)

    def tokens(self, rgb_av_disk, rgb_wr_disk, pose, g, scale, unmirror=True):
        W = self.W
        hdr = {"scale": float(scale), "unmirror": bool(unmirror),
               "T_base_agentview": np.asarray(g["T_base_agentview"]).tolist(),
               "T_hand_wrist": np.asarray(g["T_hand_wrist"]).tolist()}
        f = self.p.stdin
        W.send(f, json.dumps(hdr).encode())
        for a in (rgb_av_disk, rgb_wr_disk, np.asarray(pose, np.float32)):
            W.send(f, W.a2b(a))
        rep = json.loads(W.recv(self.p.stdout))
        if not rep["ok"]:
            raise RuntimeError("moge_tac worker failed:\n" + rep["err"])
        self.last_t = rep["t"]
        return W.b2a(W.recv(self.p.stdout))

    def close(self):
        try:
            if self.p.poll() is None:
                self.p.stdin.close()
                self.p.wait(timeout=20)
        except Exception:
            try:
                self.p.kill()
            except Exception:
                pass


_SCENE = re.compile(r"^[A-Z_]+SCENE\d+_")


def base_task_key(suite, task_name, keys):
    """Map a LIBERO / LIBERO-Plus task name (bddl stem, e.g. 'KITCHEN_SCENE3_turn_on_..._table_1' or
    '<base>_view_..._initstate_...') to the training key '<suite>/<language>' (longest matching base task)."""
    base_suite = next((s for s in SUITES if suite == s or suite.startswith(s + "_")), suite)
    text = _SCENE.sub("", Path(str(task_name)).stem).replace("_", " ").strip()
    cands = [k for k in keys if k.startswith(base_suite + "/")]
    hit = [k for k in cands if text == k.split("/", 1)[1] or text.startswith(k.split("/", 1)[1] + " ")]
    if not hit:
        raise KeyError(f"no training task matches {suite}/{task_name!r} (text {text!r})")
    return max(hit, key=len)


def _T(xmat, xpos):
    T = np.eye(4)
    T[:3, :3] = np.asarray(xmat).reshape(3, 3)
    T[:3, 3] = xpos
    return T


class OnlineTactileMoGe:
    wants_obs = True             # eval loop passes obs to observe(): gel poses from robot0_joint_pos/gripper_qpos
    def __init__(self, suite, task_name, *, scale_json=MOGE_EVAL / "moge_scale.json",
                 geometry_json=MOGE_EVAL / "libero_geometry.json", geometry_source="live",
                 scale_override=None, unmirror=True, input_codec="h264"):
        from flexpi.models.visual_tactile_encoder import causal_features, collapse_gel_axis
        self._causal, self._collapse = causal_features, collapse_gel_axis
        self.GP = load_gel_pose_module()
        scales = json.load(open(scale_json))
        self.geo_json = json.load(open(geometry_json))
        self.key = base_task_key(suite, task_name, scales.keys())
        self.scale = float(scales[self.key] if scale_override is None else scale_override)
        assert geometry_source in ("live", "json"), geometry_source
        self.geometry_source = geometry_source
        self.unmirror = bool(unmirror)            # False only for the negative control of the replay test
        assert input_codec in ("none", "h264"), input_codec
        self.input_codec = input_codec           # "h264": x264 crf-18 yuv420p round trip, like the training mp4s
        self.worker = MogeTacWorker.get()        # MoGe on the process's CUDA device 0 (CUDA_VISIBLE_DEVICES)
        self.m = self.d = None
        self.hist = []
        self.timing = []                          # seconds per features() call (render + IPC + MoGe + tokens)
        self.timing_worker = []                   # of which inside the MoGe worker (2 MoGe passes + tokens)

    # -- scene ---------------------------------------------------------------------------------------------
    def reset(self, env):
        """Call after env.set_init_state(): LIBERO regenerates the scene on every reset."""
        self.m = env.sim.model._model
        self.d = mujoco.MjData(self.m)                     # private data: never touches the env's own state
        nid = lambda t, n: mujoco.mj_name2id(self.m, t, n)
        J, B, C = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_CAMERA
        self.f_adr = [self.m.jnt_qposadr[nid(J, n)] for n in self.GP.FINGERS]
        self.arm_adr = [self.m.jnt_qposadr[nid(J, n)] for n in self.GP.ARM]
        self.bid = {n: nid(B, n) for n in ("robot0_base", "robot0_right_hand")}
        self.cid = {n: nid(C, n) for n in ("agentview", "robot0_eye_in_hand")}
        assert min(self.bid.values()) >= 0 and min(self.cid.values()) >= 0, (self.bid, self.cid)
        self._sync(env)
        live = self._geometry()
        ref = self.geo_json.get(self.key)
        self.geo_check = None
        if ref is not None:
            self.geo_check = dict(
                agentview_mm=float(np.abs(np.asarray(ref["T_base_agentview"])[:3, 3] - live["T_base_agentview"][:3, 3]).max() * 1e3),
                agentview_rot=float(np.abs(np.asarray(ref["T_base_agentview"])[:3, :3] - live["T_base_agentview"][:3, :3]).max()),
                wrist_mm=float(np.abs(np.asarray(ref["T_hand_wrist"])[:3, 3] - live["T_hand_wrist"][:3, 3]).max() * 1e3))
        self.hist = []
        self.timing = []
        self.timing_worker = []

    def _sync(self, env):
        self.d.qpos[:] = env.sim.data.qpos
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)

    def _geometry(self):
        """Same quantities as libero_extract_geometry.py, read from the live scene (base frame, GL camera)."""
        inv = np.linalg.inv
        Tb = _T(self.d.xmat[self.bid["robot0_base"]], self.d.xpos[self.bid["robot0_base"]])
        Th = _T(self.d.xmat[self.bid["robot0_right_hand"]], self.d.xpos[self.bid["robot0_right_hand"]])
        Ta = _T(self.d.cam_xmat[self.cid["agentview"]], self.d.cam_xpos[self.cid["agentview"]])
        Tw = _T(self.d.cam_xmat[self.cid["robot0_eye_in_hand"]], self.d.cam_xpos[self.cid["robot0_eye_in_hand"]])
        return dict(T_base_agentview=inv(Tb) @ Ta, T_hand_wrist=inv(Th) @ Tw, T_base_hand=inv(Tb) @ Th)

    # -- gel poses / prefix ----------------------------------------------------------------------------------
    def pose14(self, env, obs=None):
        """Gel poses. With `obs`, the arm/finger joints are taken from obs["robot0_joint_pos"] /
        obs["robot0_gripper_qpos"] -- the values the dataset's joint_state / gripper_state (and hence the training
        gel_pose) were recorded from. They lag sim.data.qpos after env.step by up to ~1e-3 rad (measured), which
        moves the gels by ~0.4 mm; without obs, the live qpos is used."""
        self._sync(env)
        if obs is not None:
            self.d.qpos[self.arm_adr] = np.asarray(obs["robot0_joint_pos"], np.float64)
            self.d.qpos[self.f_adr] = np.asarray(obs["robot0_gripper_qpos"], np.float64)
            mujoco.mj_kinematics(self.m, self.d)
        g = self._geometry()
        q = np.abs(np.asarray([self.d.qpos[a] for a in self.f_adr], np.float64))
        return self.GP.gel_poses_from_hand(g["T_base_hand"][None], q[None, 0], q[None, 1])[0]

    def observe(self, env, obs=None):
        """Append this step's gel pose to the episode prefix (once per policy step, before acting)."""
        self.hist.append(self.pose14(env, obs))

    # -- tokens ------------------------------------------------------------------------------------------------
    def render_disk(self, env, cam):
        """[512,512,3] uint8 in the LeRobot disk convention (= get_libero_image's [::-1, ::-1] of the raw buffer)."""
        rgb = env.sim.render(width=RES, height=RES, camera_name=cam)
        return np.ascontiguousarray(np.asarray(rgb)[::-1, ::-1])

    def tokens_from_disk_frames(self, rgb_av_disk, rgb_wr_disk, pose, g=None):
        """[2 gel, 2 view, 196, 7] f16 from disk-convention frames -- the code path shared with the replay test."""
        if g is None:
            g = self.geo_json[self.key]
        return self.worker.tokens(rgb_av_disk, rgb_wr_disk, pose, g, self.scale, self.unmirror)

    def tokens(self, env, pose):
        self._sync(env)
        g = self._geometry() if self.geometry_source == "live" else self.geo_json[self.key]
        fa, fw = self.render_disk(env, "agentview"), self.render_disk(env, "robot0_eye_in_hand")
        if self.input_codec == "h264":
            fa, fw = h264_roundtrip(fa), h264_roundtrip(fw)
        return self.tokens_from_disk_frames(fa, fw, pose, g)

    def features(self, env):
        """-> (tactile_vis [2, 392, 7] f32, tactile_cond [26] f32) for the latest observed step."""
        assert self.hist, "call observe(env) before features(env)"
        t0 = time.perf_counter()
        pose = self.hist[-1]
        prefix = np.stack(self.hist).astype(np.float32)
        tok = self.tokens(env, pose)
        vis = self._collapse(tok[None])[0].astype(np.float32)
        cond = np.concatenate([pose.astype(np.float32), self._causal(prefix)[-1]]).astype(np.float32)
        self.timing.append(time.perf_counter() - t0)
        self.timing_worker.append(self.worker.last_t)
        return vis, cond


def h264_roundtrip(img, crf=18):
    """[H,W,3] u8 -> the same frame after an x264 (preset medium, crf 18, yuv420p) encode/decode: the codec of the
    LeRobot videos the training tokens were computed from (their SEI: x264 core 163, crf=18.0, yuv420p). A single
    frame is an I-frame; the dataset's frames are mostly P/B frames at the same crf."""
    import av
    import io as _io
    buf = _io.BytesIO()
    with av.open(buf, "w", format="mp4") as c:
        s = c.add_stream("libx264", rate=20)
        s.width, s.height, s.pix_fmt = img.shape[1], img.shape[0], "yuv420p"
        s.options = {"crf": str(crf), "preset": "medium"}
        for p in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="rgb24")):
            c.mux(p)
        for p in s.encode():
            c.mux(p)
    buf.seek(0)
    with av.open(buf) as c:
        return next(iter(c.decode(video=0))).to_ndarray(format="rgb24")
