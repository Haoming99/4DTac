#!/usr/bin/env python
"""Kinematics file for the reference online tactile builder (twin_tactile_online.py), extracted from the twin.

  MUJOCO_GL=egl python scripts/twin_tactile_kin.py --out tactile_kin.npz      (CPU only: no rendering)

The builder needs, per frame, the two gel-camera poses and the wrist-camera pose in the robot base frame.  On the
real cell both follow from the 8-D policy state (pinch pose + open fraction, the dataset's own convention) and the
gripper linkage, so this file stores:
  * the gel-camera poses (OpenCV axes, twin_gel spec: 28.3 mm behind each pad face) in the rq_pinch frame as a
    function of the Robotiq driver angle, sampled by a slow free-air close / open sweep of the twin's gripper
    (hand held at the capture pose by the arm servos) -> knots `driver` [N], `gel_p` [N,2,3], `gel_q` [N,2,4] (wxyz);
  * the wrist-camera pose in the rq_pinch frame and the fixed-camera pose in the base frame of the twin;
  * the state convention p_off / R_fix and DRIVER_CLOSED (open_frac = clip(1 - driver / 0.80, 0, 1))."""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def pose_in(Ra, pa, Rb, pb):
    """pose of b expressed in frame a: (R_a^T R_b, R_a^T (p_b - p_a))."""
    return Ra.T @ Rb, Ra.T @ (pb - pa)


def mat2q(R):
    import mujoco
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel()); return q


def sweep(task_name, n_ramp=3000, n_hold=500):
    import mujoco
    import twin_gel as G
    from twingen import scene as S, constants as C
    from twingen.tasks.base import get_task
    task = get_task(task_name)
    m, d, info, cams, _, _ = G.build_gel_model(task)
    S.capture_reset(m, d)
    drv = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "rq_right_driver_joint"); qa = m.jnt_qposadr[drv]
    ps = info.pinch_site
    rows = []
    sched = [(i / n_ramp) for i in range(n_ramp)] + [1.0] * n_hold + [1.0 - i / n_ramp for i in range(n_ramp)] + [0.0] * n_hold
    for close in sched:
        d.ctrl[:6] = C.CAPTURE_QPOS_ARM
        d.ctrl[6] = C.GRIP_CTRL_MAX * close
        mujoco.mj_step(m, d)
        Rp, pp = d.site_xmat[ps].reshape(3, 3).copy(), d.site_xpos[ps].copy()
        r = [float(d.qpos[qa])]
        for cid in cams:
            p, q, Rcv = G.cv_pose(d, cid)
            R, t = pose_in(Rp, pp, Rcv, p)
            r.append((t, mat2q(R)))
        rows.append(r)
    return rows, m, d, info


def cam_poses(task_name):
    import mujoco
    import twin_gel as G
    from twingen import scene as S, constants as C
    from twingen.tasks.base import get_task
    task = get_task(task_name)
    m = S.load_model(task); info = S.analyze(m, task); d = mujoco.MjData(m); S.capture_reset(m, d)
    ps = info.pinch_site
    Rp, pp = d.site_xmat[ps].reshape(3, 3).copy(), d.site_xpos[ps].copy()
    out = {}
    for key, cam in (("wrist", C.CAM_WRIST), ("fixed", C.CAM_FIXED)):
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        p, q, Rcv = G.cv_pose(d, cid)
        if key == "wrist":
            R, t = pose_in(Rp, pp, Rcv, p); out["wrist_in_pinch"] = np.r_[t, mat2q(R)]
        else:
            out["fixed_in_base"] = np.r_[p, q]
    out["p_off"], out["R_fix"] = np.asarray(info.p_off, float), np.asarray(info.R_fix, float)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--knots", type=int, default=401)
    a = ap.parse_args()
    from twingen import constants as C
    rows, *_ = sweep("socket_d")
    drv = np.array([r[0] for r in rows])
    gp = np.array([[r[1 + g][0] for g in range(2)] for r in rows]); gq = np.array([[r[1 + g][1] for g in range(2)] for r in rows])
    lo, hi = float(drv.min()), float(drv.max())
    knots = np.linspace(lo, hi, a.knots)
    idx = np.clip(np.searchsorted(knots, drv), 0, a.knots - 1)
    KP = np.zeros((a.knots, 2, 3)); KQ = np.zeros((a.knots, 2, 4)); cnt = np.zeros(a.knots)
    ref = gq[np.argmin(np.abs(drv - lo))]
    for i, k in enumerate(idx):
        q = gq[i] * np.sign((gq[i] * ref).sum(-1, keepdims=True) + 1e-12)
        KP[k] += gp[i]; KQ[k] += q; cnt[k] += 1
    ok = cnt > 0
    KP[ok] /= cnt[ok, None, None]; KQ[ok] /= np.linalg.norm(KQ[ok], axis=-1, keepdims=True)
    knots, KP, KQ = knots[ok], KP[ok], KQ[ok]
    # hysteresis / repeatability of the sweep: close vs open branch at the same driver angle
    half = len(rows) // 2
    def interp(dq, dsel):
        return np.stack([np.interp(dq, knots, KP[:, g, c]) for g in range(2) for c in range(3)], -1)
    err = np.abs(interp(drv, None) - gp.reshape(len(gp), -1)).max()
    c = cam_poses("socket_d")
    np.savez(a.out, driver=knots, gel_p=KP, gel_q=KQ, wrist_in_pinch=c["wrist_in_pinch"], fixed_in_base=c["fixed_in_base"],
             p_off=c["p_off"], R_fix=c["R_fix"], driver_closed=np.float64(C.DRIVER_CLOSED),
             meta=np.array(json.dumps({"sweep_steps": len(rows), "driver_range": [lo, hi], "knots": int(len(knots)),
                                       "max_interp_err_m_sweep": float(err),
                                       "gel_camera": "OpenCV axes, twin_gel.CAM_POS / CAM_QUAT on rq_left_pad (gel 0) / rq_right_pad (gel 1)"})))
    print(f"knots {len(knots)} driver [{lo:.4f}, {hi:.4f}]  sweep interp err {err*1e3:.4f} mm")
    print("wrist in pinch:", np.round(c["wrist_in_pinch"], 5).tolist())
    print("fixed in base: ", np.round(c["fixed_in_base"], 5).tolist())


if __name__ == "__main__":
    main()
