"""Single source of truth for the twingen generator (SocketCups2000_V4 and the
StackBlock regression port).

Everything here is task-independent.  Task-specific numbers (cube sizes, success
tolerances, phase plans, ...) live in twingen/tasks/<task>.py.

Conventions that must match the flex-pi LIBERO training contract are marked.
Verified against:
  - twin/scene/scene_<task>.xml (geometry, cameras, start pose)
  - flex-pi released dataset_stats.json (action/state normalization ranges)
  - flexpi reader code (LeRobot v2.1 contract, gripper 0=close/1=open)
"""
import os
from pathlib import Path

import numpy as np

# ── Paths (env overrides propagate to spawn workers) ─────────────────────────
_REPO = Path(__file__).resolve().parents[3]          # <repo>
TWIN_ROOT = Path(os.environ.get("TWINGEN_TWIN_ROOT", _REPO / "twin" / "scene"))
SCENE_XML = TWIN_ROOT / "scene.xml"
# The released scene (twin/scene) is the one the real-robot training data was rendered in; socket_d, cups_d and
# blocks_d compose from its entry scenes (scene_socket.xml / scene_paper_cups.xml / scene_blocks.xml); read-only.
TWIN_ROOT_V4A = TWIN_ROOT
OUT_ROOT = Path(os.environ.get("TWINGEN_OUT_ROOT", _REPO / "data" / "twin" / "SocketCups2000_D"))
RUNS_ROOT = Path(os.environ.get("TWINGEN_RUNS_ROOT", _REPO / "data" / "twin" / "runs"))
# StackBlock1000_V4 state convention: p_off / R_fix must be reproduced bit-for-bit
# (to 1e-9) by every twingen task scene.  Read-only.
STACKBLOCK_STATE_CONVENTION = Path(os.environ.get("TWINGEN_STATE_CONVENTION", Path(__file__).with_name("state_convention_ref.json")))

# ── Dataset structure ────────────────────────────────────────────────────────
# Episodes per task == chunks_size == task episode offset (task_index * EPS_PER_TASK).
EPS_PER_TASK = int(os.environ.get("TWINGEN_EPS_PER_TASK", "1000"))
CHUNKS_SIZE = EPS_PER_TASK
# Tasks that make up the dataset, in task_index order (blocks is regression-only).
# Override for variant datasets, e.g. TWINGEN_DATASET_TASKS="socket_a,cups" for SocketCups2000_A.
DATASET_TASKS = tuple(t for t in os.environ.get("TWINGEN_DATASET_TASKS", "socket,cups").split(",") if t)
# Run roots of task variants (default: <name><EPS>_v4).  socket_a = Socket1000_A (more upright grasp),
# cups_a = Cups1000_A (drop stacking).
RUN_ROOT_NAMES = {"socket_a": f"socket{EPS_PER_TASK}_a", "cups_a": f"cups{EPS_PER_TASK}_a",
                  "cups_b": f"cups{EPS_PER_TASK}_b",   # cups_b = Cups1000_B (plastic cups, drop stacking)
                  "socket_c": f"socket{EPS_PER_TASK}_c",   # Socket1000_C (lower grasp, randomised strip pose)
                  "cups_c": f"cups{EPS_PER_TASK}_c",       # Cups1000_C (V4 nesting, base cup near the robot, a6 jitter)
                  "socket_d": f"socket{EPS_PER_TASK}_d",   # Socket1000_D (socket_c rules, wrist-aligned twin)
                  "cups_d": f"cups{EPS_PER_TASK}_d",       # Cups1000_D (cups_c rules, wrist-aligned twin)
                  "blocks_d": "blocks500_d"}                # Blocks500_D (cube on cube, wrist-aligned twin, 500 episodes)


def chunk_of(ep: int) -> int:
    return int(ep) // CHUNKS_SIZE


def run_root(task_name: str) -> Path:
    """Per-task run root (ledger, traces, demos, hand mask, gates)."""
    if task_name == "blocks":
        return RUNS_ROOT / "blocks_regression"
    if task_name in RUN_ROOT_NAMES:
        return RUNS_ROOT / RUN_ROOT_NAMES[task_name]
    return RUNS_ROOT / f"{task_name}{EPS_PER_TASK}_v4"


# ── Workers / scheduling knobs ───────────────────────────────────────────────
PHASE_A_WORKERS = int(os.environ.get("TWINGEN_PHASE_A_WORKERS", "64"))
PHASE_B_WORKERS = int(os.environ.get("TWINGEN_PHASE_B_WORKERS", "16"))
GPUS = int(os.environ.get("TWINGEN_GPUS", "8"))
NICE = int(os.environ.get("TWINGEN_NICE", "19"))
FFMPEG_THREADS = int(os.environ.get("TWINGEN_FFMPEG_THREADS", "2"))

# ── Timing ───────────────────────────────────────────────────────────────────
FPS = 20
SIM_DT = 0.002
SUBSTEPS = 25  # 25 * 0.002 s = 0.05 s = one 20 Hz control step (the V4 twin; see substeps_for)
CTRL_DT = 1.0 / FPS


def substeps_for(model) -> int:
    """Physics substeps per control frame for this model's timestep: V4 scenes (2 ms) -> 25, the
    plastic-cups twin (1 ms) -> 50.  The control step is always CTRL_DT = 50 ms."""
    n = CTRL_DT / float(model.opt.timestep)
    k = int(round(n))
    assert abs(n - k) < 1e-6, f"timestep {model.opt.timestep} does not divide the {CTRL_DT} s control step"
    return k
BASE_SEED = 20261030

# ── qpos layout of the robot (identical in every task scene) ─────────────────
ARM_Q = slice(0, 6)
GRIP_Q = slice(6, 14)
ROBOT_NQ = 14

CAPTURE_QPOS_ARM = np.array(
    [4.760540, -1.395010, -1.757528, -1.513225, -4.733972, 0.064530]
)

# ── Scene geometry (from config/*.json) ──────────────────────────────────────
TABLETOP_Z = -0.18784392
TABLE_X_HALF = 0.762
TABLE_Y_MIN, TABLE_Y_MAX = -0.82296, -0.0762

# ── Cameras ──────────────────────────────────────────────────────────────────
CAM_FIXED = "fixed_rgb"    # -> cam_high
CAM_WRIST = "wrist_rgb"    # -> cam_left_wrist
CAM_OVERALL = "overview"   # demo clips only
NATIVE_W, NATIVE_H = 1280, 720
SQUARE_SRC = 720           # square crop side at native scale, centered at principal point
OUT_SIZE = 512             # dataset image/depth size
# native-scale pinhole K (validated to <0.001 px against config/capture.json)
K_NATIVE = {
    CAM_FIXED: dict(fx=905.685, fy=905.296, cx=643.390, cy=365.134),
    CAM_WRIST: dict(fx=912.372, fy=912.116, cx=649.292, cy=362.987),
}
VIS_MARGIN_PX = 12.0       # margin inside the 720-square, native px, for the sampler

# ── Layout sampling (generic) ────────────────────────────────────────────────
REACH_R_RANGE = (0.28, 0.62)   # horizontal radius from base axis
MAX_SAMPLE_TRIES = 20000

# ── Action / state conventions (flex-pi LIBERO contract) ─────────────────────
# action[7] = [dpos/POS_SCALE (3), drotvec/ROT_SCALE (3), gripper]; clip to +/-1.
# gripper: continuous COMMANDED OPEN FRACTION in [0, 1]; 1.0 = open, 0.0 = closed.
POS_SCALE = 0.05   # m per unit  (robosuite OSC_POSE output_max)
ROT_SCALE = 0.5    # rad per unit
ACTION_CLIP = 1.0
GRIP_OPEN, GRIP_CLOSE = 1.0, 0.0
GRIP_CTRL_MAX = 255.0      # ctrl[6] = GRIP_CTRL_MAX * (1 - open_frac)

# state[8] = [pinch pos + P_OFF, rotvec(R_pinch @ R_FIX), +0.042*open, -0.042*open]
# R_FIX / P_OFF map the capture pose onto LIBERO's state distribution so the
# frozen norm stats (z-score, clamp +/-5) stay in range. Computed at runtime from
# the capture pose; persisted to state_convention.json. Raw states also stored.
STATE_LIBERO_FRAME = True
STATE_POS_TARGET = np.array([-0.052, 0.040, 0.777])   # released stats state mean pos
STATE_ROTVEC_TARGET = np.array([np.pi, 0.0, 0.0])     # LIBERO top-down convention
FINGER_STATE_MAX = 0.042   # panda-style open magnitude
DRIVER_CLOSED = 0.80       # robotiq driver qpos at full close (nominal)

# ── Generic expert-plan knobs (plugins may reuse) ────────────────────────────
APPROACH_HEIGHT = 0.05
LIFT_HEIGHT = 0.12
RETREAT_HEIGHT = 0.06
SETTLE_HOLD_S = 0.5
CLOSE_HOLD_S = 0.7
OPEN_HOLD_S = 0.6
SUCCESS_HOLD_S = 3.0
EE_SPEED_CAP = 0.25        # m/s commanded
MINJERK_PEAK = 1.875       # peak/avg velocity ratio of a min-jerk profile

# ── Universal filters (core) ─────────────────────────────────────────────────
ELBOW_MIN = 0.28           # rad from the straight-arm singularity (~16 deg)
QVEL_MAX = 2.09            # rad/s hard cap (120 deg/s)
GRIP_OPEN_QPOS = 0.05      # driver qpos below this = open (success checks)

# ── IK ───────────────────────────────────────────────────────────────────────
IK_DAMP = 0.05
IK_NULL_GAIN = 0.1
IK_STEP_CLAMP = 0.1
IK_POS_TOL = 1e-4
IK_ROT_TOL = 1e-3
IK_MAX_ITERS = 50
PAN_WINDOW = 1.2           # rad around capture pan (q0)
SHOULDER_WINDOW = 1.6      # rad around capture shoulder lift (q1); excludes the elbow-down fold
WRIST1_WINDOW = 2.4        # rad around capture wrist 1 (q3)
WRIST2_WINDOW = 1.0        # rad around capture wrist_2 (q4)

# ── Verification gates ───────────────────────────────────────────────────────
G1_QPOS_TOL = 1e-9
G2_MEAN_MM = 10.0
G2_MAX_MM = 20.0
G2_ROT_DEG = 3.0
SEG_VIS_RATIO = 0.85
SEG_MARGIN_512 = 6.0

# ── Encoding (match flexpi reference writer exactly) ─────────────────────────
RGB_CODEC, RGB_CRF, RGB_GOP, RGB_PIX_FMT = "libx264", 22, 1, "yuv420p"
DEPTH_CODEC_ARGS = ["-c:v", "ffv1", "-level", "3", "-g", "1"]
DEMO_PANE = 360            # demo clips: overview 640x360 | fixed 360x360 | wrist 360x360
DEMO_OVERVIEW_W = 640
DEMO_CRF = 28


def out_fx(cam: str) -> float:
    return K_NATIVE[cam]["fx"] * OUT_SIZE / SQUARE_SRC


def out_fy(cam: str) -> float:
    return K_NATIVE[cam]["fy"] * OUT_SIZE / SQUARE_SRC
