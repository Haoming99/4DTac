"""Stage-0 pseudo-tactile for LIBERO, aligned frame-by-frame to flex-pi's LeRobot set.

For one task: replay every raw demo under mujoco 3.3.2 the way the no-noops set was
regenerated (set_init_state(states[0]), step the actions, skip no-ops, keep
successes), match the kept replays IN ORDER to that task's LeRobot episodes by
length + per-frame joint/gripper state, then render the two virtual gel cameras on
the matched states and write, per LeRobot episode index:

  gel_pose/episode_%06d.npy           [T,14]            f32  (OpenCV gel-camera pose, wxyz)
  gel_geom_gt/episode_%06d.npy        [T,2,4,128,128]   f16  (relief, nx, ny, nz)
  pseudo_tactile_gt/episode_%06d.npy  [T,2,3,128,128]   f16  (d, sx, sy); sx = sy = -1 (shear
                                                                 is a fixed function of d -> dropped)
plus align/<task>.json with the mapping and the per-episode state residuals.

  MUJOCO_GL=egl python libero_stage0.py --suite libero_spatial --task-idx 0 [--max-demos 3]
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import h5py
import mujoco
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import libero_gel_smoke as G  # camera spec, depth->tiles, canvas (validated in the smoke test)

TOL_JOINT = 2e-3      # rad, max per-frame |joint diff| to accept a match
TOL_GRIP = 2e-3       # m
SETTLE_STEPS = 10
LOOKAHEAD = 6


def is_noop(a, prev):
    if prev is None:
        return np.linalg.norm(a[:-1]) < 1e-4
    return np.linalg.norm(a[:-1]) < 1e-4 and a[-1] == prev[-1]


def task_text_from_file(p):
    stem = Path(p).stem.replace("_demo", "")
    stem = re.sub(r"^[A-Z_]+SCENE\d+_", "", stem)       # libero_10/90 scene prefix
    return stem.replace("_", " ")


def lerobot_episodes(root, task_text):
    eps = [json.loads(l) for l in open(root / "meta" / "episodes.jsonl")]
    return [e for e in eps if e["tasks"][0] == task_text]


def lerobot_states(root, ep):
    f = next(root.glob(f"data/chunk-*/episode_{ep:06d}.parquet"))
    d = pd.read_parquet(f, columns=["observation.states.joint_state", "observation.states.gripper_state"])
    return np.stack(d["observation.states.joint_state"].to_numpy()), np.stack(d["observation.states.gripper_state"].to_numpy())


def make_env(bddl):
    from flexpi.utils.libero_setup import prepare_libero
    prepare_libero()
    # No robosuite rendering at all: its offscreen EGL context, switched against our
    # depth Renderer's on every step, aborted 28/40 processes and hung 5 (core dumps,
    # measured). Physics does not depend on rendering, so the replay is unchanged.
    from libero.libero.envs.env_wrapper import ControlEnv
    env = ControlEnv(bddl_file_name=bddl, use_camera_obs=False, has_renderer=False, has_offscreen_renderer=False)
    env.seed(0)
    return env


def replay(env, demo):
    """Returns (kept qpos list, kept joint [T,7], kept gripper [T,2], success)."""
    acts, states = demo["actions"][:], demo["states"][:]
    env.reset()
    obs = env.set_init_state(states[0])
    # flex-pi's regeneration settles the scene for 10 dummy steps (gripper open)
    # before recording -- measured: 10 gives a bit-exact joint match (0.00000 rad),
    # 0/5/15/20 do not. Same as LIBERO eval's num_steps_wait.
    for _ in range(SETTLE_STEPS):
        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    qpos, jt, gr = [], [], []
    prev, done, ever = None, False, False
    for a in acts:
        if is_noop(a, prev):
            continue
        prev = a
        qpos.append(env.sim.data.qpos.copy())
        jt.append(np.asarray(obs["robot0_joint_pos"], np.float64)); gr.append(np.asarray(obs["robot0_gripper_qpos"], np.float64))
        obs, r, done, info = env.step(a.tolist())
        ever = ever or bool(done)
    # flex-pi keeps a demo if the task succeeded at ANY step, with all its frames
    # (measured: libero_10 mug/microwave demo_6 replays to 317 frames = LeRobot ep 81,
    # success only mid-episode); judging by the last step alone dropped it.
    return qpos, np.array(jt), np.array(gr), ever


def render_episode(m, d, r, opt, cams, qpos_list):
    T = len(qpos_list)
    pose = np.zeros((T, 14), np.float32); geom = np.zeros((T, 2, 4, 128, 128), np.float16)
    tac = np.full((T, 2, 3, 128, 128), -1, np.float16)
    for t, q in enumerate(qpos_list):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
        for gi, cid in enumerate(cams):
            r.update_scene(d, camera=cid, scene_option=opt)
            tile, _ = G.depth_to_tiles(r.render().copy())
            geom[t, gi] = tile
            tac[t, gi, 0] = G.canvas(tile)[0]           # d only; sx, sy stay -1
            R_cv = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1, -1, -1]); qq = np.zeros(4); mujoco.mju_mat2Quat(qq, R_cv.ravel())
            pose[t, gi * 7: gi * 7 + 7] = np.r_[d.cam_xpos[cid], qq]
    return pose, geom, tac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--task-idx", type=int, required=True)
    ap.add_argument("--raw-root", default="data/libero_raw")
    ap.add_argument("--lerobot-root", default="flexpi/data/libero_mujoco3.3.2_depth")
    ap.add_argument("--out-root", default="data/libero_stage0")
    ap.add_argument("--max-demos", type=int, default=0)
    a = ap.parse_args()

    raw_files = sorted((Path(a.raw_root) / a.suite).glob("*.hdf5"))
    lr = Path(a.lerobot_root) / f"{a.suite}_no_noops_lerobot"
    tasks = sorted({json.loads(l)["task"] for l in open(lr / "meta" / "tasks.jsonl")})
    raw = raw_files[a.task_idx]; text = task_text_from_file(raw)
    eps = lerobot_episodes(lr, text)
    assert eps, f"no LeRobot episodes for task text {text!r}"
    out = Path(a.out_root) / f"{a.suite}_no_noops_lerobot"
    for sub in ("gel_pose", "gel_geom_gt", "pseudo_tactile_gt", "align"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    f = h5py.File(raw, "r")
    from flexpi.utils.libero_setup import prepare_libero
    prepare_libero()
    from libero.libero import get_libero_path
    bddl = f["data"].attrs["bddl_file_name"]
    bddl = os.path.join(get_libero_path("bddl_files"), *bddl.split("bddl_files/")[-1].split("/"))
    env = make_env(bddl)
    opt = mujoco.MjvOption(); opt.geomgroup[:] = 0; opt.geomgroup[0] = 1; opt.sitegroup[:] = 0

    demos = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
    if a.max_demos:
        demos = demos[: a.max_demos]
    j, mapping = 0, []
    for dk in demos:
        if j >= len(eps):
            break
        qpos, jt, gr, ok = replay(env, f["data"][dk])
        rec = dict(demo=dk, replay_len=len(qpos), success=ok)
        if not ok:
            rec["matched"] = None; mapping.append(rec); continue
        # In-order match with lookahead: one replay/regeneration disagreement on success
        # would otherwise shift every later pairing (measured: 1/37 on one task).
        hit = None
        for jj in range(j, min(j + LOOKAHEAD, len(eps))):
            e = eps[jj]; lj, lg = lerobot_states(lr, e["episode_index"])
            if len(lj) == len(jt):
                dj, dg = float(np.abs(lj - jt).max()), float(np.abs(lg - gr).max())
            else:
                dj = dg = float("inf")
            if dj < TOL_JOINT and dg < TOL_GRIP:
                hit = jj; break
        rec.update(lerobot_ep=e["episode_index"], lerobot_len=len(lj), max_joint_diff=dj, max_grip_diff=dg)
        if hit is not None:
            rec["skipped_lerobot"] = [x["episode_index"] for x in eps[j:hit]]
            j = hit
            # LIBERO regenerates the scene XML on every reset and fixture poses live in
            # the XML, not in qpos: a render model built before this replay's reset puts
            # the cabinet 11 mm off (measured). Rebuild from the model the replay ran on.
            m, d, _ = G.build_render_model(env)
            r = mujoco.Renderer(m, G.H, G.W); r.enable_depth_rendering()
            cams = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, n) for n in ("gel_left", "gel_right")]
            pose, geom, tac = render_episode(m, d, r, opt, cams, qpos)
            r.close()
            n = f"episode_{e['episode_index']:06d}.npy"
            np.save(out / "gel_pose" / n, pose); np.save(out / "gel_geom_gt" / n, geom); np.save(out / "pseudo_tactile_gt" / n, tac)
            rec["matched"] = True
            rec["contact_frames"] = int(((tac[:, :, 0] > -0.99).reshape(len(tac), -1).any(1)).sum())
            j += 1
        else:
            rec["matched"] = False
        mapping.append(rec)
        print(json.dumps(rec), flush=True)
    summ = dict(suite=a.suite, task=text, raw=raw.name, lerobot_eps=len(eps), matched=sum(1 for x in mapping if x.get("matched")),
                unmatched_lerobot=sorted(set([e["episode_index"] for e in eps[j:]] + [x for r in mapping for x in r.get("skipped_lerobot", [])])), mapping=mapping)
    json.dump(summ, open(out / "align" / f"task{a.task_idx:02d}.json", "w"), indent=1)
    print("SUMMARY", a.suite, a.task_idx, "matched", summ["matched"], "/", len(eps), flush=True)


if __name__ == "__main__":
    main()
