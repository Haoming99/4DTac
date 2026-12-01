#!/usr/bin/env python3
"""Stage A of the LIBERO N0-geom pipeline: virtual gel-pad poses from forward kinematics.

Run in envs/libero_fk (mujoco 3.3.2, robosuite 1.4.1) with
  PYTHONPATH=<LIBERO checkout>

LIBERO has no tactile sensors, so each Panda finger carries a virtual gel mounted the way UniVTac
mounts its GelSight Minis (fitted exactly from UniVTac's gel_pose vs EE state, zero residual):
in the hand frame the gel-camera origin sits at (0, +-(GEL_Y0 + q), z) with a fixed mirrored
orientation. Lateral offset and orientation are UniVTac's; the gel face (28 mm inward of the
gel camera along -y) then lands on the Panda finger-pad plane (+-(3.5 mm + q)). Along the
approach axis the gel is centred on LIBERO's finger pads (93.4 mm) rather than UniVTac's
118.4 mm, since that is where LIBERO objects are touched.

Everything is written in the ROBOT BASE frame (UniVTac's world has the Franka base at the
origin with the table near z = 0; LIBERO's world frame differs per scene).

Output per suite:  gel_pose/episode_%06d.npy  [T, 14] f32  (left xyz, wxyz | right xyz, wxyz)
"""
import argparse
import glob
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as Rot

GEL_Y0_L, GEL_Y0_R = 0.0316, 0.0318      # UniVTac fit: L y = q + 0.0316, R y = -(q + 0.0318)
GEL_Z = 0.0934                           # LIBERO finger-pad centre along the approach axis
R_REL_L = Rot.from_rotvec([1.2092, -1.2092, 1.2092])    # UniVTac fit, hand -> left gel
R_REL_R = Rot.from_rotvec([-1.2092, 1.2092, 1.2092])    # hand -> right gel (mirrored)
ARM = [f"robot0_joint{i}" for i in range(1, 8)]
FINGERS = ["gripper0_finger_joint1", "gripper0_finger_joint2"]


def make_model():
    """Any LIBERO scene: the base->hand chain is the same Panda in all of them."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import TASK_MAPPING
    from libero.libero.envs.bddl_utils import get_problem_info
    t = benchmark.get_benchmark_dict()["libero_10"]().get_task(2)
    bddl = f"{get_libero_path('bddl_files')}/{t.problem_folder}/{t.bddl_file}"
    env = TASK_MAPPING[get_problem_info(bddl)["problem_name"]](
        bddl_file_name=bddl, robots=["Panda"], has_renderer=False,
        has_offscreen_renderer=False, use_camera_obs=False)
    env.reset()
    return env.sim.model._model, env.sim.data._data


def gel_poses_from_hand(T_base_hand, qL, qR):
    """[T,4,4] hand pose (base frame), [T] finger openings -> [T,14] gel poses."""
    Rh = Rot.from_matrix(T_base_hand[:, :3, :3])
    ph = T_base_hand[:, :3, 3]
    out = []
    for sgn, y0, q, Rrel in ((+1, GEL_Y0_L, qL, R_REL_L), (-1, GEL_Y0_R, qR, R_REL_R)):
        local = np.stack([np.zeros_like(q), sgn * (y0 + q), np.full_like(q, GEL_Z)], 1)
        p = ph + Rh.apply(local)
        qx = (Rh * Rrel).as_quat()                         # xyzw
        out += [p, qx[:, [3, 0, 1, 2]]]                    # -> wxyz, UniVTac's convention
    return np.concatenate(out, 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="flexpi/data/libero_mujoco3.3.2_depth")
    ap.add_argument("--geometry", default="scripts/eval/libero/libero_geometry.json")
    ap.add_argument("--suites", nargs="*",
                    default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    geo = json.load(open(a.geometry))
    m, d = make_model()
    jid = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
    arm_adr = [jid(n) for n in ARM]
    f_adr = [jid(n) for n in FINGERS]
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    hand, base = bid("robot0_right_hand"), bid("robot0_base")
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")

    for suite in a.suites:
        root = Path(a.data_root) / f"{suite}_no_noops_lerobot"
        tasks = {json.loads(l)["task_index"]: json.loads(l)["task"]
                 for l in open(root / "meta/tasks.jsonl")}
        (root / "gel_pose").mkdir(exist_ok=True)
        files = sorted(glob.glob(str(root / "data/*/episode_*.parquet")))[: a.limit]
        err = []
        for f in files:
            tb = pq.read_table(f, columns=["observation.states.joint_state",
                                           "observation.states.gripper_state",
                                           "observation.states.ee_state", "task_index"])
            J = np.stack(tb.column(0).to_numpy(zero_copy_only=False)).astype(np.float64)
            G = np.stack(tb.column(1).to_numpy(zero_copy_only=False)).astype(np.float64)
            E = np.stack(tb.column(2).to_numpy(zero_copy_only=False)).astype(np.float64)
            g = geo[f"{suite}/{tasks[int(tb.column(3)[0].as_py())]}"]
            T_wb = np.asarray(g["T_world_base"])
            Th = np.zeros((len(J), 4, 4))
            site_b = np.zeros((len(J), 3))
            for t in range(len(J)):
                d.qpos[arm_adr] = J[t]
                d.qpos[f_adr] = G[t]
                mujoco.mj_kinematics(m, d)
                Tb = np.eye(4); Tb[:3, :3] = d.xmat[base].reshape(3, 3); Tb[:3, 3] = d.xpos[base]
                Thw = np.eye(4); Thw[:3, :3] = d.xmat[hand].reshape(3, 3); Thw[:3, 3] = d.xpos[hand]
                Th[t] = np.linalg.inv(Tb) @ Thw
                site_b[t] = (np.linalg.inv(Tb) @ np.r_[d.site_xpos[site], 1.0])[:3]
            gp = gel_poses_from_hand(Th, np.abs(G[:, 0]), np.abs(G[:, 1]))
            np.save(root / "gel_pose" / Path(f).name.replace(".parquet", ".npy"), gp)
            # check: FK grip site in world vs the recorded ee_state position
            site_w = site_b @ T_wb[:3, :3].T + T_wb[:3, 3]
            err.append(np.linalg.norm(site_w - E[:, :3], axis=1).max())
        err = np.asarray(err) * 1000
        print(f"{suite}: {len(files)} episodes | FK grip-site vs ee_state max err mm: "
              f"median {np.median(err):.2f}, worst {err.max():.2f}", flush=True)


if __name__ == "__main__":
    main()
