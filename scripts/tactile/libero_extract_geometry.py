#!/usr/bin/env python3
"""Extract the LIBERO scene/robot geometry the N0-geom pseudo-tactile pipeline needs.

Run in envs/libero_fk (mujoco 3.3.2, robosuite 1.4.1) with
  PYTHONPATH=<LIBERO checkout>

For every task of the four suites it builds the scene WITHOUT renderers and records, in the
robot BASE frame (the frame every downstream quantity is expressed in):
  - agentview camera pose (MuJoCo/OpenGL convention: -Z forward, +Y up) and fovy
  - the robot0_eye_in_hand camera pose relative to the hand body (constant, rigid to the hand)
  - base pose in world, so world-frame dataset quantities (ee_state) can be checked
Output: one JSON keyed by "<suite>/<task language>".
"""
import json
import sys

import mujoco
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import TASK_MAPPING
from libero.libero.envs.bddl_utils import get_problem_info

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def body_T(m, d, name):
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
    T = np.eye(4)
    T[:3, :3] = d.xmat[i].reshape(3, 3)
    T[:3, 3] = d.xpos[i]
    return T


def cam_T(m, d, name):
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, name)
    T = np.eye(4)
    T[:3, :3] = d.cam_xmat[i].reshape(3, 3)
    T[:3, 3] = d.cam_xpos[i]
    return T, float(m.cam_fovy[i])


def main(out_path):
    bd = benchmark.get_benchmark_dict()
    out = {}
    for suite in SUITES:
        b = bd[suite]()
        for k in range(b.n_tasks):
            t = b.get_task(k)
            bddl = f"{get_libero_path('bddl_files')}/{t.problem_folder}/{t.bddl_file}"
            problem = get_problem_info(bddl)["problem_name"]
            env = TASK_MAPPING[problem](
                bddl_file_name=bddl, robots=["Panda"], has_renderer=False,
                has_offscreen_renderer=False, use_camera_obs=False, camera_heights=512,
                camera_widths=512, control_freq=20)
            env.reset()
            m, d = env.sim.model._model, env.sim.data._data
            mujoco.mj_forward(m, d)
            T_base = body_T(m, d, "robot0_base")
            T_hand = body_T(m, d, "robot0_right_hand")
            T_av, fovy_av = cam_T(m, d, "agentview")
            T_wr, fovy_wr = cam_T(m, d, "robot0_eye_in_hand")
            inv = np.linalg.inv
            out[f"{suite}/{t.language}"] = dict(
                suite=suite, task_id=k, problem=problem,
                T_world_base=T_base.tolist(),
                T_base_agentview=(inv(T_base) @ T_av).tolist(), fovy_agentview=fovy_av,
                T_hand_wrist=(inv(T_hand) @ T_wr).tolist(), fovy_wrist=fovy_wr,
            )
            print(suite, k, problem, "base", np.round(T_base[:3, 3], 4),
                  "agentview(base)", np.round((inv(T_base) @ T_av)[:3, 3], 4), "fovy", fovy_av,
                  flush=True)
            env.close()
    json.dump(out, open(out_path, "w"), indent=1)
    print("wrote", out_path, len(out), "tasks")


if __name__ == "__main__":
    main(sys.argv[1])
