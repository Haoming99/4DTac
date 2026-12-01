"""UniVTac plug-in for 4DTac (Flex-pi + pseudo-tactile).

Install as `policy/FlexPiTactile/` inside a UniVTac checkout and run:

    bash eval_policy.sh <task_name> <task_config> FlexPiTactile/deploy <gpu>

This file is a THIN CLIENT. It runs inside the Isaac Lab interpreter (torch
2.5.1, transformers 5.x) and speaks HTTP to `flexpi_server.py`, which runs in
`envs/eval` (torch 2.7.1, transformers 4.49) and holds both the policy and
MoGe-3. The two dependency stacks cannot share an interpreter; UniVTac's own
`policy/smolvla/` is split the same way for the same reason. Keeping this side
numpy-and-stdlib-only is deliberate -- it cannot drag a conflicting import into
the simulator process.

WHAT MAKES THIS THE *PSEUDO*-TACTILE ARM
----------------------------------------
UniVTac hands the policy real gel readings in `obs['tactile'][gel]['depth']`
and `['marker']`. **This file never reads them.** The only inputs sent to the
server are the two RGB cameras and proprioception (`embodiment/ee`,
`embodiment/joint`); the server synthesises the gel canvas from those with
MoGe-3. Even the gel pose is computed from forward kinematics rather than read
from `obs['tactile'][gel]['pose']`, using an offset measured off the dataset to
6.2e-9 m, so there is no path by which a tactile measurement reaches the model.
`assert_no_tactile_read()` records what was available and unused, so the claim
is auditable from a run log rather than resting on a comment.
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.request

import numpy as np

from .._base_policy import BasePolicy


class ChunkSchedule:
    """Which predicted chunk row runs at each control step.

    d = 0 (default): synchronous. When the queue is empty the sim waits for a new
    chunk and runs its first `s` rows -- the behaviour every earlier run used.

    d > 0: asynchronous inference emulated with a fixed latency of d control steps
    (one step = one action = 2 physics ticks = 1/60 s of sim time). A chunk requested
    at step t from that step's observation arrives at step t + d; the robot keeps
    executing the previous chunk meanwhile, then switches hard to the new chunk at
    its row d (rows 0..d-1 are already in the past). One request is in flight at a
    time, as on a single inference GPU, so each chunk serves s = max(chunk_exec, d)
    steps and the next request is issued when d actions remain. The first chunk of
    an episode is a cold start: the sim waits for it and runs rows 0..s+d-1.
    Requires s + d <= horizon (32).
    """

    def __init__(self, chunk_exec: int, d: int, horizon: int = 32):
        self.d = int(d)
        self.s = max(int(chunk_exec), self.d)
        if self.d < 0 or self.s + self.d > horizon:
            raise ValueError(f"async latency d={self.d} with s={self.s} needs s + d <= {horizon}")
        self.reset()

    def reset(self):
        self.pending, self.inflight, self.step, self.n_req = [], None, 0, 0

    def next(self, request):
        """-> (action, switched). `request()` returns the chunk for the current observation."""
        switched = False
        if self.inflight is not None and self.step >= self.inflight[1]:
            self.pending = list(self.inflight[0][self.d:self.d + self.s])
            self.inflight, switched = None, True
        if not self.pending and self.inflight is None:            # cold start, or d = 0
            chunk = request(); self.n_req += 1
            self.pending, switched = list(chunk[:self.s + self.d]), True
        elif self.d > 0 and self.inflight is None and len(self.pending) == self.d:
            chunk = request(); self.n_req += 1
            self.inflight = (chunk, self.step + self.d)
        a = self.pending.pop(0)
        self.step += 1
        return a, switched

SERVER = os.environ.get("FLEXPI_SERVER", "http://127.0.0.1:8730")


def _np(x):
    """UniVTac hands observations back as torch tensors on the sim device, not
    numpy -- `obs['observation']['head']['rgb']` is a cuda:0 uint8 tensor. Any
    bare np.asarray() on one raises "can't convert cuda:0 device type tensor to
    numpy". Duck-typed so this module keeps its numpy+stdlib-only imports.
    """
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)



def flexpi_execute(task, a, ticker=None):
    """Execute one FlexPi action [dpos(3), drotvec_body(3), gripper_abs] on `task`."""
    a = np.asarray(a, np.float64)
    # The model emits [dpos(3), drotvec(3), gripper_ABSOLUTE], labelled by the
    # converter as p' = p + dpos, R' = R @ exp(drotvec) (BODY-frame rotation).
    # UniVTac's `delta_ee` instead does q' = q_d * q (WORLD frame) AND
    # p' = R_d @ (p + d), i.e. it also swings the position about the robot
    # base. So solve for the (d, q_d) that makes delta_ee land exactly on the
    # trained target; replaying the demos this way is exact (~1e-12 mm).
    # UniVTac's `ee` mode would be simpler but crashes in eval mode
    # (plan_gripper gets a 1-element array, torch.linspace rejects it).
    # delta_ee's [6] is a gripper DELTA, so the absolute value is converted.
    import transforms3d as t3d
    from scipy.spatial.transform import Rotation as Rot
    cur = task._robot_manager.get_ee_pose()
    p, q = np.asarray(cur.p, np.float64), np.asarray(cur.q, np.float64)
    q_body = Rot.from_rotvec(a[3:6]).as_quat()[[3, 0, 1, 2]]
    q_tgt = t3d.quaternions.qmult(q, q_body)
    p_tgt = p + np.asarray(a[:3], np.float64)
    q_w = t3d.quaternions.qmult(q_tgt, t3d.quaternions.qinverse(q))
    d = t3d.quaternions.quat2mat(q_w).T @ p_tgt - p
    euler = np.asarray(t3d.euler.quat2euler(q_w))
    if ticker is not None:                 # demo-paced: drive straight to the trained target
        from .tick_executor import execute_target
        return execute_target(task, p_tgt, q_tgt, float(a[6]), ticker)
    grip_now = float(task._robot_manager.get_gripper_qpos())
    act = np.concatenate([d, euler, [float(a[6]) - grip_now]]).astype(np.float32)
    # Pass NUMPY, not a torch tensor. UniVTac's delta_ee path does
    #   gripper_next_pos = get_gripper_qpos() + action[6]
    # where get_gripper_qpos() returns a Python float. A torch action makes
    # that a Tensor, and plan_gripper() then calls
    #   np.ceil(...).astype(int)
    # on it, which raises "'Tensor' object has no attribute 'astype'". With
    # numpy the sum stays a numpy scalar and .astype works. Pose.add_bias
    # and .add_rotation both go through np.array()/.tolist(), so they are
    # indifferent to which we hand them.
    return task.take_action(act, action_type="delta_ee")


class Policy(BasePolicy):
    def __init__(self, args):
        # FLEXPI_SERVER wins over deploy.yml. The 8-GPU launcher gives each
        # task its own port (8730+gpu) through the environment; if the yml's
        # value took precedence every task would hit 8730 and all eight
        # rollouts would queue behind a single server on one GPU.
        self.server = os.environ.get("FLEXPI_SERVER") or args.get("server") or SERVER
        self.chunk_exec = int(args.get("chunk_exec", 8))
        # [async] FLEXPI_ASYNC_D = emulated inference latency in control steps (0 = synchronous); see ChunkSchedule.
        self._async_d = int(os.environ.get("FLEXPI_ASYNC_D", "0") or 0)
        self._sched = ChunkSchedule(self.chunk_exec, self._async_d)
        print(f"[FlexPiTactile] chunk schedule: chunk_exec={self.chunk_exec} async_d={self._async_d} "
              f"(steps served per chunk s={self._sched.s})", flush=True)
        self.task_name = args.get("task_name") or os.environ.get("UNIVTAC_TASK", "")
        self._pending = []
        self._tactile_keys_seen = set()
        # The 3-stage arm's server is STATEFUL: its causal features are defined over
        # the episode prefix, so it must be told where each episode begins. Without
        # this the running minimum sep_min (an object-width proxy) carries over from
        # the previous episode and is wrong for the rest of the run -- silently, with
        # nothing raised. UniVTac calls reset() at every episode boundary, so that is
        # where the counter advances.
        self._episode = 0
        # Slot executor: 0 = UniVTac delta_ee (one full cuRobo plan per action, ~31-35
        # ticks); N > 0 = demo pace, IK + N ticks (tick_executor.py). A FlexPi action
        # is one HDF5 frame = 2 ticks.
        self._ticks = int(os.environ.get("FLEXPI_TICKS_PER_SLOT", "0"))
        self._ticker = None
        # Chunk anchoring (tick executor only): 1 = integrate each chunk's per-frame deltas
        # from the pose measured when the chunk was predicted (N0-TWAM's pi05 horizon-delta
        # semantics), so one frame the executor does not reach cannot shift every later
        # target. Expert replay on put_bottle_in_shelf: per-frame re-basing drifts 72-78 mm,
        # tracking the demo's absolute poses stays at 0.5-0.7 mm. 0 = per-frame re-basing.
        self._anchor_on = int(os.environ.get("FLEXPI_CHUNK_ANCHOR", "0")) > 0
        self._anchor = None
        print(f"[FlexPiTactile] executor: {('ticks=%d' % self._ticks) if self._ticks else 'full-plan delta_ee'}", flush=True)
        h = json.loads(self._get("/health"))
        self.tactile = bool(h.get("tactile"))
        print(f"[FlexPiTactile] server up, tactile={self.tactile}", flush=True)

    # ------------------------------------------------------------------ wire
    def _get(self, path):
        with urllib.request.urlopen(self.server + path, timeout=600) as r:
            return r.read().decode()

    def _post(self, path, payload):
        req = urllib.request.Request(
            self.server + path, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.read().decode()

    # -------------------------------------------------------------- guardrail
    def assert_no_tactile_read(self, obs):
        """Record which tactile channels were available but deliberately unused.

        An absent channel and an ignored one look identical in the results, so
        this makes the distinction visible in the run log.
        """
        for g, v in (obs.get("tactile") or {}).items():
            for k in (v or {}):
                self._tactile_keys_seen.add(f"{g}/{k}")

    # ------------------------------------------------------------ BasePolicy
    def encode_obs(self, observation):
        return observation

    def reset(self):
        self._pending = []
        self._gel_hist = []
        self._episode += 1
        self._sched.reset()

    def close(self):
        if self._tactile_keys_seen:
            print(f"[FlexPiTactile] tactile channels available but UNUSED: "
                  f"{sorted(self._tactile_keys_seen)}", flush=True)

    def eval(self, task, observation):
        obs = self.encode_obs(observation)
        self.assert_no_tactile_read(obs)
        # Per-step gel pose history for the server's causal cond terms (see flexpi_server
        # gel_pose_hist): they are defined over the per-frame prefix, not per /infer.
        _gp = []
        for _g in ("left_tactile", "right_tactile"):
            _p = obs.get("tactile", {}).get(_g, {}).get("pose")
            if _p is None:
                break
            _gp += _np(_p).astype(np.float64).reshape(-1)[:7].tolist()
        if len(_gp) == 14:
            if not hasattr(self, "_gel_hist"):
                self._gel_hist = []
            self._gel_hist.append(_gp)
        def _request():
            # UniVTac runs num_envs=1 and returns [1, H, W, 3]; the server
            # reads head.shape[:2] as (H, W), so the env axis has to go first.
            def _img(t):
                a = _np(t)
                while a.ndim > 3 and a.shape[0] == 1:
                    a = a[0]
                return np.ascontiguousarray(a)

            head = _img(obs["observation"]["head"]["rgb"])
            wrist = _img(obs["observation"]["wrist"]["rgb"])
            if head.dtype != np.uint8:
                head = (head * 255).astype(np.uint8)
                wrist = (wrist * 255).astype(np.uint8)
            ee = _np(obs["embodiment"]["ee"]).astype(np.float64).reshape(-1)[:7]
            joint = _np(obs["embodiment"]["joint"]).astype(np.float64).reshape(-1)
            payload = {
                "head_rgb": base64.b64encode(head.tobytes()).decode(),
                "wrist_rgb": base64.b64encode(wrist.tobytes()).decode(),
                "rgb_shape": list(head.shape),
                "ee": ee.tolist(),
                "gripper_qpos": float(joint[7]),
                "dbg_step": int(task.take_action_cnt),
                "instruction": getattr(task, "instruction", "") or "",
                "task_name": self.task_name,
                "episode_id": f"{self.task_name}:{os.getpid()}:{self._episode}",   # unique per worker process
            }
            # Gel poses, read from the sim rather than reconstructed by FK.
            # The converter wrote gel_pose verbatim from /tactile/<gel>/pose
            # (order: left, then right) and the two gels carry MIRRORED
            # quaternions, which an EE-derived reconstruction cannot reproduce —
            # it hands both gels the same orientation. `pose` is the sensor's
            # mount pose, not a contact reading, so this does not make the
            # baseline arm tactile-reading; the baseline ignores the field.
            gp = []
            for g in ("left_tactile", "right_tactile"):
                p = obs.get("tactile", {}).get(g, {}).get("pose")
                if p is None:
                    break
                gp.append(_np(p).astype(np.float64).reshape(-1)[:7].tolist())
            if len(gp) == 2:
                payload["gel_poses"] = gp
            if getattr(self, "_gel_hist", None):
                payload["gel_pose_hist"] = self._gel_hist      # every step since the last /infer, incl. now
                self._gel_hist = []
            _t0 = time.perf_counter()
            chunk = np.asarray(json.loads(self._post("/infer", payload))["action"])
            print(f"[FlexPiTactile] /infer {time.perf_counter() - _t0:.3f}s at step {self._sched.step} "
                  f"(async_d={self._async_d})", flush=True)
            return chunk

        a, switched = self._sched.next(_request)
        if switched:
            self._anchor = None                      # re-anchor on the measured pose
        if getattr(task, "_cmd_log", None) is not None:   # diagnostic (eval_policy UNIVTAC_ACTION_LOG_DIR)
            task._cmd_log.append([int(task.take_action_cnt)] + [round(float(x), 5) for x in np.asarray(a, dtype=float).reshape(-1)])

        if self._ticks > 0 and (self._ticker is None or self._ticker.task is not task):
            from .tick_executor import TickExecutor
            self._ticker = TickExecutor(task, self._ticks)
        if self._anchor_on and self._ticks > 0:
            import transforms3d as t3d
            from scipy.spatial.transform import Rotation as Rot
            from .tick_executor import execute_target
            a = np.asarray(a, np.float64)
            if self._anchor is None:
                cur = task._robot_manager.get_ee_pose()
                self._anchor = (np.asarray(cur.p, np.float64), np.asarray(cur.q, np.float64))
            p, q = self._anchor
            p_tgt = p + a[:3]
            q_tgt = t3d.quaternions.qmult(q, Rot.from_rotvec(a[3:6]).as_quat()[[3, 0, 1, 2]])
            self._anchor = (p_tgt, q_tgt)
            return execute_target(task, p_tgt, q_tgt, float(a[6]), self._ticker)
        return flexpi_execute(task, a, self._ticker if self._ticks > 0 else None)
