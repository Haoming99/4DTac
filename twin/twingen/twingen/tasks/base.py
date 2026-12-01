"""Task-plugin interface for twingen.

A TaskSpec owns everything task-specific: which twin include files to load,
how to randomise / apply / settle the layout, the expert that produces the
commanded pinch pose + gripper fraction per 20 Hz frame (open-loop or
closed-loop), per-substep contact checks, per-frame checks, the success check,
frame-0 visibility targets, and demo captions / overlays.  The core modules
(scene, controller, simulate, render, verify, orchestrate, lerobot_writer)
never name objects; they only call this interface.

Conventions shared with StackBlock1000_V4 (do not change):
  * FPS 20, SIM_DT 0.002, SUBSTEPS 25.
  * action[7] = [dpos/0.05 m (3), rotvec(dR)/0.5 rad (3, world frame, left
    multiplied), gripper]; clipped to +-1 for the first six channels.
  * gripper channel = COMMANDED OPEN FRACTION in [0, 1]; 1 = open, 0 = closed
    (continuous).  Controller: ctrl[6] = 255 * (1 - a6).
  * state[8] = [pinch_pos + p_off, rotvec(R_pinch @ R_fix), +0.042*open_frac,
    -0.042*open_frac] with p_off / R_fix computed from the capture pose; this
    is identical to StackBlock1000_V4/meta/state_convention.json.
  * Recorded action for frame t is, by construction, exactly what the
    controller consumed:  a_t = normalize(cmd.target_p - ctrl.target_p,
    rotvec(cmd.target_R @ ctrl.target_R.T), cmd.grip)  with ctrl.target_* the
    controller's float32-integrated target.  Replaying the recorded actions
    through the same controller reproduces the episode bit-exactly (gate G1).

`info` is twingen.scene.SceneInfo.  Plugins may rely on these attributes
(provided by scene.analyze):
  pinch_site, pinch_pos0 (3,), pinch_R0 (3,3), p_off (3,), R_fix (3,3),
  arm_geoms (collision geoms of ur5_* bodies), hand_geoms (collision geoms in
  the tool0 subtree, pads included), pad_geoms (the two finger-pad collision
  geoms), hand_vis_geoms (visual geoms of hand + arm, for the occlusion mask),
  table_geom (tabletop_collision), left_driver_qadr (qpos index of the left
  driver joint), cam_fixed, cam_wrist, cam_overview (camera ids),
  tool0_body, and a free dict `objects` that task.analyze() fills with its own
  ids (bodies, geoms, sites, flex ids, qpos slices, subtree body lists).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol
from pathlib import Path

import numpy as np


@dataclass
class Command:
    """What the expert wants for the NEXT control frame."""

    target_p: np.ndarray        # (3,) world position target of rq_pinch
    target_R: np.ndarray        # (3,3) world rotation target of rq_pinch
    grip: float                 # commanded open fraction in [0,1]; 1 = open, 0 = closed
    phase: int                  # task-defined phase id, recorded per frame (uint8)
    done: bool = False          # True on the final frame of the episode (after HOLD)
    fail: Optional[str] = None  # optional: abort the attempt with this reason (core raises FilterViolation)


class Expert(Protocol):
    """Produces one Command per control frame.

    t      : index of the frame being produced (1..max_frames).
    cmd_p  : the controller's currently integrated target position (3,)
    cmd_R  : the controller's currently integrated target rotation (3,3)
             (i.e. what the previous recorded action produced after float32
             rounding).  Closed-loop phases read ground truth from `data` and
             return a target relative to cmd_p / cmd_R; open-loop phases return
             the next sample of their precomputed stream.
    """

    def step(self, t: int, model, data, info, cmd_p: np.ndarray, cmd_R: np.ndarray) -> Command: ...


@dataclass
class SegTarget:
    """One object whose frame-0 visibility is checked in both dataset cameras."""

    label: str
    kind: str                       # 'body-subtree' -> obj_id is a root body id (all geoms of its subtree)
                                    # 'flex'         -> obj_id is a flex id
    obj_id: int
    points_w: np.ndarray            # (N,3) world points whose projected convex hull is the reference area
    min_ratio: float = 0.85         # visible pixels / hull area required
    margin_px: float = 6.0          # every projected point must be this far inside the 512 crop


@dataclass
class ContactVerdict:
    """Result of a per-substep contact check."""

    fail: Optional[str] = None      # failure reason, or None
    stats: dict = field(default_factory=dict)   # running maxima the task wants in the trace header


class TaskSpec(ABC):
    # ---- identity -----------------------------------------------------------
    name: str                       # 'socket' | 'cups' | 'blocks'
    task_index: int                 # column value written to the parquet, index into tasks.jsonl
    task_string: str                # the prompt (byte-identical in tasks.jsonl and on the page)
    seed_salt: str                  # part of the attempt seed string
    max_frames: int                 # 'timeout' failure above this many frames
    includes: tuple[str, ...]       # twin include files (object_assets.xml, objects.xml[, object_constraints.xml])
                                    # relative to the twin root; each replaces the scene.xml <include> of the same basename
    twin_root: Optional[Path] = None   # None = constants.TWIN_ROOT (V4); variant twins set their own root (cups_b)
    twin_scene: str = "scene.xml"   # scene file under the twin root (the wrist-aligned twin has scene_<task>.xml)
    render_flex: bool = True        # False: flexes are not drawn (a task whose visible cup is a <skin>, e.g. cups_b)
    option_overrides: dict[str, str] = {}   # attributes to set on <option ...> (e.g. integrator, solver, iterations, cone)
    settle_steps: int = 150         # physics steps after apply_layout before frame 0
    carry_phases: frozenset = frozenset()   # phases in which an object is held (for task.frame_rule / overlays)

    # ---- seeds ----------------------------------------------------------------
    def seed_string(self, k: int, base_seed: int) -> str:
        """String hashed (sha256) to seed attempt k. Blocks overrides this to stay stackgen-exact."""
        return f"twingen:{self.seed_salt}:{base_seed}:{k}"

    # ---- scene ----------------------------------------------------------------
    @abstractmethod
    def analyze(self, model, info) -> None:
        """Fill info.objects with ids (bodies, geoms, sites, flex ids, qpos slices, subtrees).
        Called once per process after the generic scene analysis."""

    # ---- layout ---------------------------------------------------------------
    @abstractmethod
    def sample_layout(self, rng: np.random.Generator, model, data, info, solver) -> Optional[dict]:
        """Rejection-sample one layout. Returns a JSON-serialisable dict (floats/lists/ints/str only)
        or None if MAX_SAMPLE_TRIES is exhausted. Must include every model modification needed to
        reproduce the scene (e.g. strip body pos/quat, cup parent frames), so that Phase B and G1
        replay can call apply_layout(model, data, info, layout) and get the identical world."""

    @abstractmethod
    def apply_layout(self, model, data, info, layout: dict, model_only: bool = False) -> None:
        """Write the layout into the model (body_pos/body_quat, ...) and, unless model_only, into
        data.qpos (free joints). Called after mj_resetData and the capture-pose pin, before settle.
        Render/verify call it with model_only=True before replaying recorded qpos."""

    @abstractmethod
    def settled_layout(self, model, data, info, layout: dict) -> dict:
        """Measured object poses after the settle (JSON-serialisable). Passed to make_expert."""

    # ---- expert ---------------------------------------------------------------
    @abstractmethod
    def make_expert(self, rng: np.random.Generator, model, data, info, settled: dict) -> Expert:
        """Build the per-episode expert from the settled layout (jitter drawn from rng here)."""

    # ---- per-substep / per-frame checks ---------------------------------------
    @abstractmethod
    def contact_check(self, model, data, info, phase: int, t: int, force_fn: Callable[[int], float]) -> ContactVerdict:
        """Called after every physics substep. Must be vectorised over data.contact (use
        data.contact.geom[:ncon] and data.contact.flex[:ncon]; flex contacts carry geom == -1 and
        the flex id in .flex). The core already fails on mj_warning and on ANY contact involving an
        arm collision geom before calling this; tasks handle hand/pad/object/table/static rules.
        force_fn(i) returns the normal force of contact i (mj_contactForce)."""

    def frame_rule(self, model, data, info, phase: int, t: int) -> Optional[str]:
        """Called once per control frame after the core's elbow-margin and joint-speed checks.
        Task-specific orientation rules go here (e.g. charger-upright, cup tilt). None = ok."""
        return None

    # ---- outcome --------------------------------------------------------------
    @abstractmethod
    def success(self, model, data, info, trace: dict, settled: dict) -> Optional[str]:
        """Return None on success, else a short failure reason. `trace` holds per-frame arrays
        (qpos, action, state, phase, extras) and the per-episode layout."""

    # ---- rendering ------------------------------------------------------------
    @abstractmethod
    def seg_targets(self, model, data, info, layout: dict) -> list[SegTarget]:
        """Objects whose frame-0 visibility is checked in both dataset cameras (data is at frame 0)."""

    def record_extra(self, model, data, info) -> dict:
        """Optional per-frame scalars appended to the trace (e.g. insertion depth, pad force)."""
        return {}

    def caption(self, layout: dict, settled: dict, n_frames: int) -> str:
        return f"{self.name} | {n_frames} frames"

    def overlay(self, t: int, trace: dict) -> str:
        """One line of text drawn on the overview pane of demo clips."""
        return f"{self.name} t={t}"

    def meta(self) -> dict:
        """Extra fields for meta/state_convention.json and the assembly report (e.g. target outlet)."""
        return {}


REGISTRY: dict[str, Callable[[], TaskSpec]] = {}


def register(name: str):
    def deco(cls):
        REGISTRY[name] = cls
        return cls
    return deco


def get_task(name: str) -> TaskSpec:
    """Import the plugin module lazily and instantiate it."""
    import importlib

    if name not in REGISTRY:
        importlib.import_module(f"twingen.tasks.{name}")
    return REGISTRY[name]()
