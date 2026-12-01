"""Streaming execution of action chunks on a UR5 (ur_rtde) with a Robotiq 2F-85.

Actions are indexed globally: action k is executed in the 50 ms slot [t0 + k dt, t0 + (k + 1) dt). A queue {k: row}
holds the planned rows. The servo thread keeps a planning frontier F at least `lead` actions ahead of the clock: each
planned action integrates the commanded pinch target (convention.step_target), solves IK near the previous joint
target, and is then committed. A new chunk observed at index k_obs replaces the queue from F on (rows already in the
past are skipped); the first `blend` replaced rows are cosine-blended from the old plan to the new one.

At every action boundary the measured state (TCP pose, gripper register) is logged; the runner reads it for the
observation and the pseudo-tactile history (one state per executed 20 Hz tick).

Safety here is minimal: joint-speed and workspace checks on every planned action and a stop on any controller
protective / emergency stop. Supervise the robot at all times and keep the emergency stop at hand.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from .convention import pinch_from_tool0, pose6_to_T, T_to_pose6, tool0_from_pinch

DT = 0.05


def blend_weight(i: int, n: int) -> float:
    """Weight of the NEW row at the i-th replaced index: 0.5 - 0.5 cos(pi (i + 1) / (n + 1))."""
    return float(0.5 - 0.5 * np.cos(np.pi * (i + 1) / (n + 1)))


class StreamingExecutor:
    def __init__(self, rtde_c, rtde_r, gripper, conv, cfg: dict, lead: int = 4, blend: int = 4, servo_hz: float = 125.0):
        self.c, self.r, self.grip, self.conv = rtde_c, rtde_r, gripper, conv
        self.lead, self.blend, self.servo_dt = int(lead), int(blend), 1.0 / float(servo_hz)
        self.max_qd = float(cfg.get("max_joint_speed_rad_s", 1.25))
        self.ws_lo = np.asarray(cfg["workspace_pinch_min_m"], float)
        self.ws_hi = np.asarray(cfg["workspace_pinch_max_m"], float)
        self.lock = threading.RLock()
        self.queue: dict[int, np.ndarray] = {}
        self.q_plan: dict[int, np.ndarray] = {}        # joint target at the END of action k
        self.g_plan: dict[int, int] = {}
        self.F = 0
        self.t0 = None
        self.violation = None
        self.ticks: list[dict] = []                    # measured state at each action boundary k = 0, 1, ...
        self._grip_pos = None
        self._stop = threading.Event()
        self._thread = None
        self._grip_thread = None

    # -- measurement ---------------------------------------------------------------------------------------------
    def measure(self) -> dict:
        tcp = list(self.r.getActualTCPPose())
        p, R = pinch_from_tool0(pose6_to_T(tcp))
        return dict(t=time.monotonic(), q=np.asarray(self.r.getActualQ(), float), p=p, R=R,
                    count=self._grip_pos if self._grip_pos is not None else self.grip.get_pos())

    def safety_ok(self) -> bool:
        return not (self.r.isProtectiveStopped() or self.r.isEmergencyStopped())

    # -- planning ------------------------------------------------------------------------------------------------
    def k_now(self) -> int:
        return -1 if self.t0 is None else int((time.monotonic() - self.t0) // DT)

    def _plan_one(self):
        """Commit action F: integrate the target, IK, checks."""
        k = self.F
        row = self.queue[k]
        self.target = self.conv.step_target(*self.target, row)
        p = self.target[0]
        if np.any(p < self.ws_lo) or np.any(p > self.ws_hi):
            raise RuntimeError(f"action {k}: pinch target {np.round(p, 4).tolist()} leaves the workspace box")
        q_prev = self.q_plan.get(k - 1, self.q_start)
        q = np.asarray(self.c.getInverseKinematics(T_to_pose6(tool0_from_pinch(*self.target)), q_prev.tolist()), float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise RuntimeError(f"action {k}: no IK solution")
        if np.max(np.abs(q - q_prev)) > self.max_qd * DT:
            raise RuntimeError(f"action {k}: joint step {np.max(np.abs(q - q_prev)):.3f} rad exceeds the speed limit")
        self.q_plan[k] = q
        self.g_plan[k] = self.conv.gripper_register(row[6])
        self.F = k + 1

    def start(self, rows, k0: int = 0):
        """At rest: anchor the commanded target to the measured pose and start the clock with the first chunk."""
        m = self.measure()
        self.q_start = m["q"]
        self.target = (m["p"], m["R"])
        with self.lock:
            self.queue = {k0 + i: np.asarray(r, float) for i, r in enumerate(rows)}
            self.F = k0
            for _ in range(self.lead):
                self._plan_one()
            self.t0 = time.monotonic() - k0 * DT
        self._thread = threading.Thread(target=self._servo_loop, daemon=True)
        self._grip_thread = threading.Thread(target=self._grip_loop, daemon=True)
        self._thread.start()
        self._grip_thread.start()

    def splice(self, rows, k_obs: int) -> dict | None:
        rows = np.asarray(rows, float)
        H = len(rows)
        with self.lock:
            off = max(0, self.F - k_obs)
            if off >= H:
                return None
            n_blended = 0
            for j, k in enumerate(range(k_obs + off, k_obs + H)):
                new = rows[k - k_obs]
                if j < self.blend and k in self.queue:
                    w = blend_weight(j, self.blend)
                    self.queue[k] = w * new + (1.0 - w) * self.queue[k]
                    n_blended += 1
                else:
                    self.queue[k] = new.copy()
            for k in [k for k in self.queue if k >= k_obs + H]:
                del self.queue[k]
            return dict(k_obs=int(k_obs), first=int(k_obs + off), offset=int(off), n_blended=n_blended)

    # -- threads -------------------------------------------------------------------------------------------------
    def _servo_loop(self):
        k_logged = -1
        try:
            while not self._stop.is_set():
                t_start = self.c.initPeriod()
                if not self.safety_ok():
                    raise RuntimeError("controller protective or emergency stop")
                tau = (time.monotonic() - self.t0) / DT
                k = int(tau)
                while k_logged < k:                       # boundary of action k_logged + 1 reached: log the state
                    k_logged += 1
                    self.ticks.append(self.measure())
                with self.lock:
                    while self.F < k + self.lead + 1 and self.F in self.queue:
                        self._plan_one()
                    if k not in self.q_plan:              # the plan ran out: hold the last target and stop
                        last = max(self.q_plan) if self.q_plan else None
                        if last is not None and k > last:
                            break
                        q = self.q_start
                    else:
                        q0 = self.q_plan.get(k - 1, self.q_start)
                        q = q0 + (tau - k) * (self.q_plan[k] - q0)
                    self.g_cmd = self.g_plan.get(k)
                self.c.servoJ(q.tolist(), 0.0, 0.0, self.servo_dt, 0.1, 300)
                self.c.waitPeriod(t_start)
        except Exception as e:                            # noqa: BLE001  stop on any failure
            self.violation = f"{type(e).__name__}: {e}"
        finally:
            try:
                self.c.servoStop()
            except Exception:
                pass
            self._stop.set()

    def _grip_loop(self):
        while not self._stop.is_set():
            g = getattr(self, "g_cmd", None)
            if g is not None:
                self.grip.move(g)
            self._grip_pos = self.grip.get_pos()
            time.sleep(0.02)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def stop(self):
        self._stop.set()
        for t in (self._thread, self._grip_thread):
            if t is not None:
                t.join(timeout=2)
