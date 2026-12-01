#!/usr/bin/env python3
"""Closed-loop trial on the UR5 + Robotiq 2F-85 with two D435 cameras (reference implementation).

One request is in flight at a time. Each observation is taken at an action boundary k_obs while the arm keeps moving:
the two 512x512 crops, their MoGe-3 depth (--pointmap on), the 8-D state of that tick and, for flex-pi + 4DTac
(--tactile on), the pseudo-tactile inputs built from the state history and the depth. The reply (32 actions starting at
k_obs) is spliced into the executor's queue at its planning frontier (robot/executor.py).

    python real/policy_server.py --run-dir flexpi/checkpoints/4dtac/real_4dtac --tactile on        # GPU machine
    python real/run_robot.py --config real/config/robot.json --run-dir flexpi/checkpoints/4dtac/real_4dtac \\
        --task blocks --tactile on --moge-ckpt <moge-3-vitg/model.pt>

At the end of the trial the operator records success; the result goes to <out>/<timestamp>_<model>_<task>/result.json
(summarise with real/summarize_trials.py).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "flexpi" / "src"))     # causal_features for the tactile builder

from client import PolicyClient                     # noqa: E402
from robot.camera import RealSenseCamera            # noqa: E402
from robot.convention import TwinConvention         # noqa: E402
from robot.executor import StreamingExecutor        # noqa: E402
from robot.gripper import RobotiqSocket             # noqa: E402

PROMPTS = {"socket": "pick up the charger and plug it into the power strip",
           "cups": "stack the white paper cups together",
           "blocks": "pick up one cube and place it on the other cube"}


class Observer:
    """Crops + MoGe-3 depth + state (+ pseudo-tactile) for one action boundary."""

    def __init__(self, cams, conv, moge=None, tactile=None):
        self.cams, self.conv, self.moge, self.tactile = cams, conv, moge, tactile
        self.states: list[np.ndarray] = []             # state8 of ticks 0, 1, ... (continuous rotvec branch)

    def add_state(self, m: dict):
        s = self.conv.state8(m["p"], m["R"], m["count"])
        self.states.append(s)
        if self.tactile is not None:
            self.tactile.observe(s)

    def observe(self, k: int, task: str) -> dict:
        if len(self.states) != k + 1:
            raise RuntimeError(f"state history holds {len(self.states)} ticks at action {k}")
        obs = dict(task=task, state8=self.states[k].astype(np.float32),
                   cam_high=self.cams["cam_high"].crop(), cam_left_wrist=self.cams["cam_left_wrist"].crop())
        if self.moge is not None:
            obs["depth_high_mm"] = self.moge(obs["cam_high"], cam="cam_high")
            obs["depth_wrist_mm"] = self.moge(obs["cam_left_wrist"], cam="cam_left_wrist")
        if self.tactile is not None:
            obs["tactile_vis"], obs["tactile_cond"] = self.tactile.build(obs["depth_high_mm"], obs["depth_wrist_mm"])
        return obs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="robot.json (see config/robot.example.json)")
    ap.add_argument("--run-dir", required=True, help="the checkpoint directory the server runs (state convention, stats)")
    ap.add_argument("--task", required=True, choices=sorted(PROMPTS))
    ap.add_argument("--server", default="tcp://127.0.0.1:5565")
    ap.add_argument("--pointmap", default="on", choices=("on", "off"))
    ap.add_argument("--tactile", default="off", choices=("on", "off"))
    ap.add_argument("--moge-ckpt", default=None, help="MoGe-3 ViT-G model.pt (needed with --pointmap on)")
    ap.add_argument("--max-actions", type=int, default=1200, help="trial length in 50 ms actions")
    ap.add_argument("--lead", type=int, default=4)
    ap.add_argument("--blend", type=int, default=4)
    ap.add_argument("--move-to-start", action="store_true", help="moveJ to the start joints of robot.json first")
    ap.add_argument("--out", default="logs/real")
    a = ap.parse_args()
    if a.tactile == "on" and a.pointmap != "on":
        ap.error("--tactile on needs --pointmap on")
    if a.pointmap == "on" and not a.moge_ckpt:
        ap.error("--pointmap on needs --moge-ckpt")
    cfg = json.loads(Path(a.config).read_text())
    run_dir = Path(a.run_dir)
    task = PROMPTS[a.task]

    import rtde_control
    import rtde_receive
    client = PolicyClient(a.server)
    info = client.info()
    if (info["tactile_mode"] == "on") != (a.tactile == "on") or info["pointmap"] != a.pointmap:
        raise SystemExit(f"server streams (tactile {info['tactile_mode']}, pointmap {info['pointmap']}) differ from "
                         f"this runner's (tactile {a.tactile}, pointmap {a.pointmap})")
    conv = TwinConvention(run_dir, cfg["gripper"])
    moge = tactile = None
    if a.pointmap == "on":
        from robot.moge_depth import Moge3Depth
        moge = Moge3Depth(a.moge_ckpt, device="cuda")
    if a.tactile == "on":
        from robot.tactile import PseudoTactile
        tactile = PseudoTactile(run_dir, a.task)
    cams = {k: RealSenseCamera(s or None) for k, s in cfg["cameras"].items()}
    r = rtde_receive.RTDEReceiveInterface(cfg["robot_host"])
    c = rtde_control.RTDEControlInterface(cfg["robot_host"])
    if np.abs(np.asarray(c.getTCPOffset(), float)).max() > 1e-6:
        raise SystemExit("set the controller TCP to the flange (all zero): the pinch point is computed from tool0")
    grip = RobotiqSocket(cfg["robot_host"], cfg.get("gripper_port", 63352), speed=cfg["gripper"]["speed"],
                         force=cfg["gripper"]["force"][a.task])
    grip.connect()
    if not grip.activate():
        raise SystemExit("gripper did not activate")
    grip.configure()
    grip.move(0)                                    # open
    time.sleep(1.0)
    if a.move_to_start:
        input("Press Enter to move to the start joints (keep the emergency stop at hand) ")
        c.moveJ(list(cfg["start_joints_rad"]), 0.3, 0.5)
    input(f"Task: {task!r}. Place the objects, then press Enter to start the trial ")

    out = Path(a.out) / f"{time.strftime('%Y%m%d_%H%M%S')}_{run_dir.name}_{a.task}"
    out.mkdir(parents=True, exist_ok=True)
    ex = StreamingExecutor(c, r, grip, conv, cfg, lead=a.lead, blend=a.blend)
    obsr = Observer(cams, conv, moge, tactile)
    conv.reset()
    if tactile is not None:
        tactile.reset()
    log = dict(model=run_dir.name, task=a.task, prompt=task, server=info, pointmap=a.pointmap, tactile=a.tactile,
               lead=a.lead, blend=a.blend, max_actions=a.max_actions, chunks=[])
    stop_reason = "budget"
    try:
        obsr.add_state(ex.measure())                 # tick 0 at rest
        rep = client.infer(**obsr.observe(0, task))
        rows = np.asarray(rep["actions_raw7"], float)
        log["chunks"].append(dict(k_obs=0, latency_s=rep["t_round_trip_s"], splice=None))
        ex.start(rows, 0)
        while ex.running:
            k = len(ex.ticks) - 1                     # latest action boundary with a measured state
            for m in ex.ticks[len(obsr.states):k + 1]:
                obsr.add_state(m)
            if k >= a.max_actions or k < 0:
                time.sleep(0.005)
                if k >= a.max_actions:
                    break
                continue
            rep = client.infer(**obsr.observe(k, task))
            rows = np.asarray(rep["actions_raw7"], float)[: max(0, a.max_actions - k)]
            st = ex.splice(rows, k) if len(rows) else None
            log["chunks"].append(dict(k_obs=k, latency_s=rep["t_round_trip_s"], splice=st))
            print(f"action {k}: inference {rep['t_round_trip_s']:.2f}s, "
                  + (f"spliced at {st['first']} ({st['n_blended']} blended)" if st else "not used"), flush=True)
        while ex.running:                             # let the committed actions run out
            time.sleep(0.01)
        if ex.violation:
            stop_reason = f"stopped: {ex.violation}"
    except KeyboardInterrupt:
        stop_reason = "operator stop"
    finally:
        ex.stop()
    log.update(stop_reason=stop_reason, n_actions=len(ex.ticks))
    print(f"Trial ended ({stop_reason}) after {len(ex.ticks)} actions.")
    ans = ""
    while ans not in ("y", "n"):
        ans = input("Success? [y/n] ").strip().lower()
    log["success"] = ans == "y"
    (out / "result.json").write_text(json.dumps(log, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"saved {out / 'result.json'}")
    for cam in cams.values():
        cam.close()
    grip.disconnect()
    c.stopScript()


if __name__ == "__main__":
    main()
