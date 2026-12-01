#!/usr/bin/env python
"""4DTac stage-1 input for the digital twin: MoGe-3 gel-frame geometry tokens (moge_tac) from SocketCups2000_C_moge3.

Same output contract and pooling as the LIBERO / UniVTac MoGe caches the moge-cos2g renderer was trained on
(4D-Tactile-WAM scripts/tactile/build_moge_cache.py; moge_eval/hm_scripts/libero_moge_cache.py):
    moge_tac/episode_%06d.npy  [T, 2 gel, 2 view, 196, 7] f16
    per 14 x 14 token: mean position in the gel-camera frame / norm, mean normal in the gel frame, valid fraction
  view 0 = fixed (head) camera: a 182 x 182 px window (13 px cells) centred on the projected gel midpoint -- the angular
           field of UniVTac's 96 px at fx 346 and LIBERO's 168 px at fx 618 (twin fx 644 -> 178, rounded to 13 x 14);
           metric: depth x per-task MoGe scale (median sim / MoGe depth, `scale`), range gate 0.30 m, norm 0.10 m;
  view 1 = wrist camera: the full frame at stride 2 (256 x 256), scale-free (positions divided by their median radius
           per frame and gel), because a metric gate is meaningless for a camera 10-30 cm from the objects.
Geometry source: the dataset's own MoGe-3 depth stream (the depth the pointmap stream reads), not a second MoGe pass;
points are back-projected with the dataset intrinsics, normals by finite differences (LIBERO's depth_tac builder).
Extrinsics from forward kinematics (stage 0): gel poses, the per-frame wrist-camera pose and the fixed-camera pose, all
in the robot-base (= world) frame -- exact, no rigid-hand assumption (the Robotiq pad midpoint moves 13 mm along the
tool axis over the stroke).

  twin_moge_tac.py scale --sim DS --moge DSM --out scale.json
  twin_moge_tac.py check --sim DS --stage0 STAGE0       pad-face pixels vs simulator depth (poses / image conventions)
  twin_moge_tac.py build --moge DSM --stage0 STAGE0 --scale scale.json --out OUT [--workers N] [--episodes a-b]
"""
import argparse, json, multiprocessing as mp, os, sys, time
from pathlib import Path
import av
import numpy as np

GRID, CH = 14, 7
CROP = 182
RANGE_HEAD = 0.30
POS_NORM_HEAD = 0.10
STRIDE_WRIST = 2
CAMS = ("cam_high", "cam_left_wrist")
EPS_PER_TASK = 1000
TASKS = tuple(os.environ.get("TWIN_TASKS", "socket_c,cups_c").split(","))   # task_index order (env: spawn workers inherit it)


def task_of(ep):
    return TASKS[int(ep) // EPS_PER_TASK]


def q2R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def decode_depth(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="gray16le") for f in c.decode(video=0)])


def depth_path(root, ep, cam):
    return Path(root) / f"videos/chunk-{ep // EPS_PER_TASK:03d}/observation.depth_ffv1.{cam}/episode_{ep:06d}.mkv"


def backproject(z, fx, fy, cx, cy, u0=0, v0=0):
    """planar depth [h,w] (m) of the window whose top-left pixel is (u0, v0) -> camera points [h,w,3] (OpenCV)."""
    h, w = z.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    return np.stack([(u + u0 - cx) / fx * z, (v + v0 - cy) / fy * z, z], -1)


def normals(P, ok):
    """finite-difference normals facing the camera; valid only where the pixel and its right / lower neighbours are."""
    dx = np.zeros_like(P); dy = np.zeros_like(P)
    dx[:, :-1] = P[:, 1:] - P[:, :-1]; dy[:-1] = P[1:] - P[:-1]
    n = np.cross(dx, dy)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    n[n[..., 2] > 0] *= -1
    okn = ok.copy(); okn[:, :-1] &= ok[:, 1:]; okn[:-1] &= ok[1:]; okn[:, -1] = False; okn[-1] = False
    return n, okn


def pool_to_grid(pts_gel, nrm_gel, mask, norm, grid=GRID):
    """Verbatim build_moge_cache.pool_to_grid: [H,W,3],[H,W,3],[H,W] -> [grid*grid, 7]."""
    H, W = mask.shape
    hs, ws = H // grid, W // grid
    p = pts_gel[:hs * grid, :ws * grid].reshape(grid, hs, grid, ws, 3)
    n = nrm_gel[:hs * grid, :ws * grid].reshape(grid, hs, grid, ws, 3)
    m = mask[:hs * grid, :ws * grid].reshape(grid, hs, grid, ws).astype(np.float32)
    cnt = m.sum(axis=(1, 3))
    w = m[..., None]
    pm = (p * w).sum(axis=(1, 3)) / np.maximum(cnt[..., None], 1.0)
    nm = (n * w).sum(axis=(1, 3)) / np.maximum(cnt[..., None], 1.0)
    nm /= np.maximum(np.linalg.norm(nm, axis=-1, keepdims=True), 1e-9)
    frac = cnt / float(hs * ws)
    out = np.concatenate([pm / norm, nm, frac[..., None]], axis=-1)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).reshape(grid * grid, CH)


def project(pw, R, t, K):
    pc = (pw - t) @ R
    z = np.maximum(pc[..., 2], 1e-6)
    return pc[..., 0] / z * K["fx"] + K["cx"], pc[..., 1] / z * K["fy"] + K["cy"], pc[..., 2]


def load_cams(stage0):
    c = json.load(open(Path(stage0) / "cams.json"))
    K = c["intrinsics_512"]
    return np.asarray(c["fixed_camera"]["R"]), np.asarray(c["fixed_camera"]["p"]), K


# ── per-episode tokens ───────────────────────────────────────────────────────
def episode_tokens(Dh, Dw, gp, wp, Rh, th, K, scale):
    """Dh, Dw [T,512,512] uint16 mm MoGe depth; gp [T,14] gel poses; wp [T,7] wrist-camera poses."""
    T = len(gp)
    Kh, Kw = K["cam_high"], K["cam_left_wrist"]
    H_i, W_i = Dh.shape[1:]
    out = np.zeros((T, 2, 2, GRID * GRID, CH), np.float32)
    mid = (gp[:, 0:3] + gp[:, 7:10]) * 0.5
    uh, vh, _ = project(mid, Rh, th, Kh)
    for t in range(T):
        cu = int(np.clip(uh[t], CROP // 2, W_i - CROP // 2)); cv = int(np.clip(vh[t], CROP // 2, H_i - CROP // 2))
        u0, v0 = cu - CROP // 2, cv - CROP // 2
        zh = Dh[t, v0:v0 + CROP, u0:u0 + CROP].astype(np.float32) * (scale / 1000.0)
        okh = (zh > 0.01) & (zh < 10.0)
        Ph = backproject(zh, Kh["fx"], Kh["fy"], Kh["cx"], Kh["cy"], u0, v0)
        Nh, okh = normals(Ph, okh)
        zw = Dw[t, ::STRIDE_WRIST, ::STRIDE_WRIST].astype(np.float32) / 1000.0
        okw = (zw > 0.005) & (zw < 10.0)
        Pw = backproject(zw, Kw["fx"] / STRIDE_WRIST, Kw["fy"] / STRIDE_WRIST, Kw["cx"] / STRIDE_WRIST, Kw["cy"] / STRIDE_WRIST)
        Nw, okw = normals(Pw, okw)
        Rw, tw = q2R(wp[t, 3:7]), wp[t, 0:3]
        for vi, (P, N, ok, Rc, tc) in enumerate(((Ph, Nh, okh, Rh, th), (Pw, Nw, okw, Rw, tw))):
            pw_ = P @ Rc.T + tc
            nw_ = N @ Rc.T
            for g in range(2):
                Rg = q2R(gp[t, g * 7 + 3: g * 7 + 7]); tg = gp[t, g * 7: g * 7 + 3]
                pg = (pw_ - tg) @ Rg
                if vi == 0:
                    near = ok & (np.linalg.norm(pg, axis=-1) < RANGE_HEAD)
                    out[t, g, vi] = pool_to_grid(pg, nw_ @ Rg, near, POS_NORM_HEAD)
                else:
                    r = np.linalg.norm(pg, axis=-1)
                    med = np.median(r[ok]) if ok.any() else 1.0
                    out[t, g, vi] = pool_to_grid(pg / max(med, 1e-6), nw_ @ Rg, ok, 1.0)
    return out.astype(np.float16)


_W = {}


def _init(moge, stage0, scale, out):
    Rh, th, K = load_cams(stage0)
    _W.update(moge=Path(moge), stage0=Path(stage0), scale=json.load(open(scale)), out=Path(out), Rh=Rh, th=th, K=K)
    try:
        os.nice(10)
    except OSError:
        pass


def _one(ep):
    dst = _W["out"] / f"episode_{ep:06d}.npy"
    if dst.exists():
        return None
    t0 = time.time()
    gp = np.load(_W["stage0"] / "gel_pose" / f"episode_{ep:06d}.npy").astype(np.float64)
    wp = np.load(_W["stage0"] / "wrist_cam_pose" / f"episode_{ep:06d}.npy").astype(np.float64)
    Dh = decode_depth(depth_path(_W["moge"], ep, "cam_high")); Dw = decode_depth(depth_path(_W["moge"], ep, "cam_left_wrist"))
    assert len(Dh) == len(Dw) == len(gp) == len(wp), (ep, len(Dh), len(Dw), len(gp), len(wp))
    tok = episode_tokens(Dh, Dw, gp, wp, _W["Rh"], _W["th"], _W["K"], float(_W["scale"][task_of(ep)]))
    tmp = dst.with_name(dst.stem + ".tmp.npy")
    np.save(tmp, tok); os.replace(tmp, dst)
    head_valid = float(tok[:, :, 0, :, 6].astype(np.float32).mean()); wrist_valid = float(tok[:, :, 1, :, 6].astype(np.float32).mean())
    return {"episode": ep, "T": len(gp), "head_valid_frac": round(head_valid, 4), "wrist_valid_frac": round(wrist_valid, 4),
            "sec": round(time.time() - t0, 1)}


def cmd_build(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    eps = sorted(int(p.stem.split("_")[1]) for p in (Path(a.stage0) / "gel_pose").glob("episode_*.npy"))
    if a.episodes:
        lo, hi = map(int, a.episodes.split("-")); eps = [e for e in eps if lo <= e <= hi]
    print(f"{len(eps)} episodes -> {out} ({a.workers} workers)", flush=True)
    t0 = time.time(); n = 0
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.moge, a.stage0, a.scale, a.out)) as pool, \
            open(out.parent / "moge_tac_report.jsonl", "a") as rep:
        for r in pool.imap_unordered(_one, eps, chunksize=1):
            n += 1
            if r is not None:
                rep.write(json.dumps(r) + "\n"); rep.flush()
            if n % 200 == 0:
                print(f"{n}/{len(eps)} {time.time() - t0:.0f}s", flush=True)
    print(f"DONE {n} episodes in {time.time() - t0:.0f}s", flush=True)


def cmd_scale(a):
    """Per task: median over 3 episodes x 8 frames of median(sim depth / MoGe depth) on the fixed camera (LIBERO's rule)."""
    res = {}
    for ti, task in enumerate(TASKS):
        ratios = []
        for ep in range(ti * EPS_PER_TASK, ti * EPS_PER_TASK + 3):
            sim = decode_depth(depth_path(a.sim, ep, "cam_high")).astype(np.float32)
            mog = decode_depth(depth_path(a.moge, ep, "cam_high")).astype(np.float32)
            idx = np.linspace(0, len(sim) - 1, 8).astype(int)
            s, m = sim[idx], mog[idx]
            ok = (s > 50) & (s < 3000) & (m > 0)
            ratios.append(float(np.median(s[ok] / m[ok])))
        res[task] = float(np.median(ratios))
        res[f"{task}_per_episode"] = ratios
        print(f"{task}: MoGe head scale (sim / MoGe) {res[task]:.4f}  per episode {np.round(ratios, 4).tolist()}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


def cmd_check(a):
    """Pose / image-convention check (LIBERO's --check): project each pad-face centre (28.3 mm in front of its gel
    camera) into both cameras and compare its predicted depth with the simulator depth near that pixel (min |diff|
    over a 9 x 9 patch), for the stored images and for their v / h / vh flips. The stored orientation must give the
    smallest error in both cameras, by a factor >= 3 against every flip, and median errors < 15 mm (fixed camera:
    the inner pad faces are partly hidden behind the pads, ~2 mm per pixel at 1.3 m) and < 5 mm (wrist camera)."""
    Rh, th, K = load_cams(a.stage0)
    st = Path(a.stage0)
    flips = {"": lambda D: D, "v": lambda D: D[:, ::-1], "h": lambda D: D[:, :, ::-1], "vh": lambda D: D[:, ::-1, ::-1]}
    ok = True
    for view, cam in enumerate(CAMS):
        res = {}
        for mode, fl in flips.items():
            errs = []
            for ti, task in enumerate(TASKS):
                for ep in range(ti * EPS_PER_TASK, ti * EPS_PER_TASK + 3):
                    gp = np.load(st / "gel_pose" / f"episode_{ep:06d}.npy").astype(np.float64)
                    wp = np.load(st / "wrist_cam_pose" / f"episode_{ep:06d}.npy").astype(np.float64)
                    D = fl(decode_depth(depth_path(a.sim, ep, cam)).astype(np.float32) / 1000.0)
                    for t in range(0, len(gp), 5):
                        R, tc = (Rh, th) if view == 0 else (q2R(wp[t, 3:7]), wp[t, 0:3])
                        for g in range(2):
                            face = gp[t, g * 7:g * 7 + 3] + q2R(gp[t, g * 7 + 3:g * 7 + 7])[:, 2] * 0.0283
                            u, v, z = project(face, R, tc, K[cam])
                            ui, vi = int(u), int(v)
                            if 4 <= ui < 508 and 4 <= vi < 508 and z > 0.02:
                                errs.append(float(np.min(np.abs(D[t, vi - 4:vi + 5, ui - 4:ui + 5] - z))))
            res[mode] = (float(np.median(errs)) if errs else float("inf"), len(errs))
        print(f"{cam}: median |sim depth - predicted pad-face depth| " + ", ".join(f"{m or 'stored'} {v[0]*1e3:.1f} mm" for m, v in res.items())
              + f" ({res[''][1]} samples)", flush=True)
        best_other = min(v[0] for m, v in res.items() if m)
        lim = 0.015 if view == 0 else 0.005
        cam_ok = res[""][0] < lim and best_other >= 3 * res[""][0]
        print(f"  -> {'PASS' if cam_ok else 'FAIL'} (stored < {lim*1e3:.0f} mm and every flip >= 3x worse)", flush=True)
        ok &= cam_ok
    print("CHECK", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--moge", required=True); b.add_argument("--stage0", required=True)
    b.add_argument("--scale", required=True); b.add_argument("--out", required=True); b.add_argument("--workers", type=int, default=64)
    b.add_argument("--episodes", default="")
    c = sub.add_parser("scale"); c.add_argument("--sim", required=True); c.add_argument("--moge", required=True); c.add_argument("--out", required=True)
    k = sub.add_parser("check"); k.add_argument("--sim", required=True); k.add_argument("--stage0", required=True)
    a = ap.parse_args()
    {"build": cmd_build, "scale": cmd_scale, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
