#!/usr/bin/env python
"""4DTac stage 0 for the digital twin (SocketCups2000_C): replay every kept trace on the gel-camera model and write,
per dataset episode index (traces are already named by it):

  gel_pose/episode_%06d.npy           [T,14]           f32  OpenCV gel-camera poses, left | right, xyz + wxyz,
                                                             robot-base (= world) frame  (LIBERO convention)
  wrist_cam_pose/episode_%06d.npy     [T,7]            f32  OpenCV pose of the dataset wrist camera (FK)
  pseudo_tactile_gt/episode_%06d.npy  [T,2,3,128,128]  f16  (d, sx, sy): contact + UniVTac shear (the n0geom target)
  gel_geom_gt/episode_%06d.npy        [T,2,4,128,128]  f16  (relief, n) -- only for --geom-episodes (diagnostics)
plus cams.json (fixed camera pose + dataset intrinsics) and report_<task>.jsonl (contact frames per gel / phase).

  MUJOCO_GL=egl python scripts/twin_stage0.py --tasks socket_c,cups_c --out data/twin/tactile/stage0
  ... --smoke [--episodes 0,1000]   checks + PNG panels, nothing else written
The replay is Phase B's (task.apply_layout(model_only=True) once, then per frame qpos -> kinematic_update), so the
gel cameras see exactly the world of the rendered dataset frames."""
import argparse, json, multiprocessing as mp, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import twin_gel as G

_W = {}


def _init(task_name, out, geom_eps, counter):
    with counter.get_lock():
        wid = counter.value; counter.value += 1
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(wid % int(os.environ.get("TWIN_GPUS", "8")))
    try:
        os.nice(10)
    except OSError:
        pass
    import mujoco
    from twingen.tasks.base import get_task
    if "r" in _W:                      # one EGL renderer per process: a second one breaks the shared context
        _W.pop("r").close()
    task = get_task(task_name)
    m, d, info, cams, opt, counts = G.build_gel_model(task)
    r = mujoco.Renderer(m, G.H, G.W)
    r.enable_depth_rendering()
    from twingen import constants as C
    wcam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, C.CAM_WRIST)
    _W.update(task=task, m=m, d=d, info=info, cams=cams, opt=opt, r=r, wcam=wcam, out=Path(out), geom_eps=set(geom_eps),
              counts=counts)


def render_trace(path, want_geom=False):
    import mujoco
    from twingen import scene as S
    task, m, d, info, cams, opt, r = (_W[k] for k in ("task", "m", "d", "info", "cams", "opt", "r"))
    with np.load(path, allow_pickle=False) as z:
        qpos = z["qpos"]; phase = z["phase"]; layout = json.loads(z["layout"].item())
    T = len(qpos)
    mujoco.mj_resetData(m, d)
    task.apply_layout(m, d, info, layout, model_only=True)
    pose = np.zeros((T, 14), np.float32)
    wpose = np.zeros((T, 7), np.float32)
    tac = np.full((T, 2, 3, 128, 128), -1, np.float16)
    geom = np.zeros((T, 2, 4, 128, 128), np.float16) if want_geom else None
    hitf = np.zeros((T, 2), np.float32)
    for t in range(T):
        d.qpos[:] = qpos[t]
        S.kinematic_update(m, d)
        for gi, cid in enumerate(cams):
            r.update_scene(d, camera=cid, scene_option=opt)
            tile, hf = G.depth_to_tiles(r.render().copy())
            tac[t, gi] = G.canvas(tile)
            hitf[t, gi] = hf
            if want_geom:
                geom[t, gi] = tile
            p, q, _ = G.cv_pose(d, cid)
            pose[t, gi * 7: gi * 7 + 7] = np.r_[p, q]
        p, q, _ = G.cv_pose(d, _W["wcam"])
        wpose[t] = np.r_[p, q]
    return dict(pose=pose, wpose=wpose, tac=tac, geom=geom, hitf=hitf, phase=phase, T=T, layout=layout)


def _save(path, arr):
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def do_episode(path):
    path = Path(path)
    ep = int(path.stem.split("_")[1])
    out = _W["out"]
    names = {k: out / k / f"episode_{ep:06d}.npy" for k in ("gel_pose", "wrist_cam_pose", "pseudo_tactile_gt")}
    want_geom = ep in _W["geom_eps"]
    if all(p.exists() for p in names.values()) and (not want_geom or (out / "gel_geom_gt" / f"episode_{ep:06d}.npy").exists()):
        return None
    t0 = time.time()
    o = render_trace(path, want_geom)
    _save(names["gel_pose"], o["pose"]); _save(names["wrist_cam_pose"], o["wpose"])
    _save(names["pseudo_tactile_gt"], o["tac"])
    if want_geom:
        _save(out / "gel_geom_gt" / f"episode_{ep:06d}.npy", o["geom"])
    contact = (o["tac"][:, :, 0] > -0.99).reshape(o["T"], 2, -1).any(-1)          # [T,2]
    area = (o["tac"][:, :, 0] > -0.5).reshape(o["T"], 2, -1).mean(-1)
    sep = np.linalg.norm(o["pose"][:, 0:3] - o["pose"][:, 7:10], axis=1)
    by_phase = {}
    for ph in np.unique(o["phase"]):
        sel = o["phase"] == ph
        by_phase[int(ph)] = [int(sel.sum()), int(contact[sel].any(1).sum())]
    return {"episode": ep, "T": o["T"], "contact_frames": contact.sum(0).tolist(), "any_contact_frames": int(contact.any(1).sum()),
            "max_area": area.max(0).round(4).tolist(), "sep_mm": [round(float(sep.min()) * 1e3, 2), round(float(sep.max()) * 1e3, 2)],
            "frame0_hit": o["hitf"][0].round(4).tolist(), "phase_frames_contact": by_phase, "sec": round(time.time() - t0, 1)}


def write_cams(task_name, out, ds_root):
    """Fixed-camera pose at the capture pose and the dataset intrinsics (for twin_moge_tac.py)."""
    import mujoco
    from twingen import scene as S, constants as C
    from twingen.tasks.base import get_task
    task = get_task(task_name)
    m = S.load_model(task); d = mujoco.MjData(m); S.capture_reset(m, d)
    res = {}
    for cam in (C.CAM_FIXED, C.CAM_WRIST):
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        p, q, Rcv = G.cv_pose(d, cid)
        res[cam] = {"p": p.tolist(), "q_wxyz": q.tolist(), "R": Rcv.tolist()}
    from twingen import lerobot_writer as LW
    K = LW.camera_intrinsics()          # what finalize writes to meta/camera_intrinsics.json (no dependency on finalize)
    j = {"frame": "robot base = world (ur5_base at the origin, identity rotation); OpenCV camera axes (x right, y down, z forward)",
         "fixed_camera": res[C.CAM_FIXED], "wrist_camera_at_capture_pose": res[C.CAM_WRIST],
         "dataset_cam_keys": {"cam_high": C.CAM_FIXED, "cam_left_wrist": C.CAM_WRIST}, "intrinsics_512": K,
         "gel_camera": {"H": G.H, "W": G.W, "fx": G.FX, "cx": G.CX, "cy": G.CY, "near_m": G.NEAR, "far_m": G.FAR,
                        "relief_m": G.RELIEF_M, "cam_back_m": G.CAM_BACK, "pos_in_pad": list(G.CAM_POS),
                        "quat_in_pad_wxyz": list(G.CAM_QUAT), "pads": [b for b, _ in G.GELS]}}
    (Path(out) / "cams.json").write_text(json.dumps(j, indent=1))
    return j


def smoke(task_name, eps, out):
    """Checks on a few episodes: face-centre projection, free air at frame 0, contact vs phase, sep, PNG panels."""
    import cv2, mujoco
    from twingen import scene as S
    from twingen import constants as C
    ctr = mp.Value("i", 0)
    _init(task_name, out, [], ctr)
    m, d, info, cams = _W["m"], _W["d"], _W["info"], _W["cams"]
    task = _W["task"]
    print(f"[{task_name}] gel model: {_W['counts']}  fovy {G.FOVY:.3f}  znear*extent {m.vis.map.znear * m.stat.extent:.4f}")
    rows = []
    sm = Path(out) / "smoke"; sm.mkdir(parents=True, exist_ok=True)
    for ep in eps:
        path = C.run_root(task_name) / "traces" / f"episode_{ep:06d}.npz"
        o = render_trace(path, want_geom=True)
        # face-centre projection at frame 0 and at the most closed frame
        sep = np.linalg.norm(o["pose"][:, 0:3] - o["pose"][:, 7:10], axis=1)
        with np.load(path) as z:
            qpos = z["qpos"]
        for t in (0, int(np.argmin(sep))):
            d.qpos[:] = qpos[t]; S.kinematic_update(m, d)
            for gi, (body, _) in enumerate(G.GELS):
                b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
                face = d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.array([0.0, G.PAD_FACE_Y, G.PAD_CENTRE_Z])
                p, q, Rcv = G.cv_pose(d, cams[gi])
                pc = Rcv.T @ (face - p)
                print(f"  ep {ep} t {t:3d} gel{gi}: face centre in cam z {pc[2]*1e3:.2f} mm  u {G.FX*pc[0]/pc[2]+G.CX:.2f}  v {G.FX*pc[1]/pc[2]+G.CY:.2f}"
                      f"  sep {sep[t]*1e3:.1f} mm")
        contact = (o["tac"][:, :, 0] > -0.99).reshape(o["T"], 2, -1).any(-1)
        ph = o["phase"]
        names = getattr(sys.modules.get(type(task).__module__), "PHASE_NAMES", None)
        seq = []
        for t in range(o["T"]):
            if not seq or seq[-1][0] != int(ph[t]):
                seq.append([int(ph[t]), t, t, 0])
            seq[-1][2] = t; seq[-1][3] += int(contact[t].any())
        print(f"  ep {ep}: T {o['T']}  frame-0 hit fraction {o['hitf'][0].round(4).tolist()}  contact frames L/R {contact.sum(0).tolist()}"
              f"  sep {sep.min()*1e3:.1f}..{sep.max()*1e3:.1f} mm")
        for p_, a, b, c in seq:
            nm = (names[p_ % 10] if names and p_ % 10 < len(names) else str(p_)) if names else str(p_)
            print(f"     phase {p_:3d} {nm:10s} frames {a:3d}-{b:3d}  contact frames {c}")
        # panel: the 6 frames with the largest contact area (both gels: d, relief, nz)
        area = (o["tac"][:, :, 0] > -0.5).reshape(o["T"], 2, -1).mean(-1).sum(1)
        top = sorted(np.argsort(-area)[:6].tolist()) if area.max() > 0 else [0]
        tiles = []
        for t in top:
            row = []
            for gi in range(2):
                for img in (o["tac"][t, gi, 0], o["geom"][t, gi, 0], o["geom"][t, gi, 3]):
                    u8 = (np.clip((img.astype(np.float32) + 1) / 2, 0, 1) * 255).astype(np.uint8)
                    row.append(cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO))
            r_ = np.concatenate(row, 1)
            cv2.putText(r_, f"t={t} ph={int(ph[t])}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            tiles.append(r_)
        cv2.imwrite(str(sm / f"{task_name}_ep{ep:06d}.png"), np.concatenate(tiles, 0))
        rows.append({"episode": ep, "contact_frames": contact.sum(0).tolist(), "frame0_hit": o["hitf"][0].tolist(),
                     "sep_mm": [float(sep.min() * 1e3), float(sep.max() * 1e3)], "phases": seq})
    json.dump(rows, open(sm / f"{task_name}_smoke.json", "w"), indent=1)


def parse_eps(s, all_eps):
    if not s:
        return all_eps
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += [e for e in all_eps if int(a) <= e <= int(b)]
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="socket_c,cups_c")
    ap.add_argument("--out", default="data/twin/tactile/stage0")
    ap.add_argument("--dataset", required=True, help="twin LeRobot dataset root (for camera intrinsics)")
    ap.add_argument("--episodes", default="")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--geom-episodes", default="0-4,1000-1004")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    from twingen import constants as C
    out = Path(a.out)
    for sub in ("gel_pose", "wrist_cam_pose", "pseudo_tactile_gt", "gel_geom_gt"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for task_name in a.tasks.split(","):
        traces = sorted((C.run_root(task_name) / "traces").glob("episode_*.npz"))
        all_eps = [int(p.stem.split("_")[1]) for p in traces]
        if a.smoke:
            eps = parse_eps(a.episodes, all_eps[:1]) if a.episodes else all_eps[:2]
            eps = [e for e in eps if e in all_eps]
            smoke(task_name, eps, out)
            continue
        write_cams(task_name, out, a.dataset if Path(a.dataset, "meta").exists() else None)
        eps = set(parse_eps(a.episodes, all_eps))
        todo = [str(p) for p, e in zip(traces, all_eps) if e in eps]
        geom_eps = parse_eps(a.geom_episodes, all_eps)
        print(f"[{task_name}] {len(todo)} traces -> {out} ({a.workers} workers)", flush=True)
        ctx = mp.get_context("spawn")
        ctr = ctx.Value("i", 0)
        t0 = time.time(); n = 0
        with ctx.Pool(a.workers, initializer=_init, initargs=(task_name, str(out), geom_eps, ctr)) as pool, \
                open(out / f"report_{task_name}.jsonl", "a") as rep:
            for res in pool.imap_unordered(do_episode, todo, chunksize=1):
                n += 1
                if res is not None:
                    rep.write(json.dumps(res) + "\n"); rep.flush()
                if n % 100 == 0:
                    print(f"[{task_name}] {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
        print(f"[{task_name}] done {n} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
