"""Per-substep contact rules (core: mj_warning + any arm contact; task: the rest),
per-frame kinematic rules (core: elbow margin + joint speed; task: frame_rule),
and flex-aware contact helpers.

Flex contacts carry geom == -1 on the flex side and the flex id in
data.contact.flex; everything here indexes `(geom, flex)` arrays and never
loops over `data.contact` in Python.
"""
from __future__ import annotations

from typing import Callable, Iterable, Optional

import mujoco
import numpy as np

from . import constants as C
from .scene import SceneInfo


class FilterViolation(Exception):
    """Raise anywhere inside an attempt (sampler, expert, checks) to fail it
    with a short reason string."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def geom_lookup(model, geoms: Iterable[int]) -> np.ndarray:
    """Boolean table of length ngeom+1 indexable with contact geom ids, where
    index -1 (flex side) maps to the extra False slot."""
    tab = np.zeros(model.ngeom + 1, dtype=bool)
    ids = np.fromiter((int(g) for g in geoms), dtype=np.int64)
    if ids.size:
        tab[ids] = True
    return tab


class ContactMonitor:
    """contact_cb for DeltaEEController; raises FilterViolation on a rule hit.

    Per substep: mj_warning -> 'mj_warning'; any contact touching an arm
    collision geom (either slot) -> 'arm_contact'; then task.contact_check(...)
    with a cached mj_contactForce accessor.  `verdict.stats` are merged as
    running maxima into `self.stats`."""

    def __init__(self, model, info: SceneInfo, task):
        self.model, self.info, self.task = model, info, task
        self.phase = 0
        self.t = 0
        self.stats: dict = {}
        self._f6 = np.zeros(6)
        self._is_arm = geom_lookup(model, info.arm_geoms)
        self._data = None
        self._fcache: dict = {}

    # force accessor handed to the task (normal force of contact i)
    def force(self, i: int) -> float:
        i = int(i)
        f = self._fcache.get(i)
        if f is None:
            mujoco.mj_contactForce(self.model, self._data, i, self._f6)
            f = abs(float(self._f6[0]))
            self._fcache[i] = f
        return f

    def __call__(self, data):
        if any(w.number for w in data.warning):
            raise FilterViolation("mj_warning")
        self._data = data
        self._fcache = {}
        ncon = int(data.ncon)
        if ncon:
            g = data.contact.geom[:ncon]            # (ncon, 2); -1 on flex sides
            if np.any(self._is_arm[g]):
                raise FilterViolation("arm_contact")
        verdict = self.task.contact_check(self.model, data, self.info, self.phase, self.t, self.force)
        if verdict is None:
            return
        if verdict.fail:
            raise FilterViolation(str(verdict.fail))
        if verdict.stats:
            for k, v in verdict.stats.items():
                v = float(v)
                if v > self.stats.get(k, -np.inf):
                    self.stats[k] = v


def frame_checks(model, data, info: SceneInfo, phase: int, t: int, stats: dict, task=None):
    """Core per-frame rules (elbow margin, joint speed) then task.frame_rule."""
    q = data.qpos[C.ARM_Q]
    if not (-np.pi + 0.05 <= q[2] <= -C.ELBOW_MIN):
        raise FilterViolation("elbow_margin")
    vmax = float(np.max(np.abs(data.qvel[:6])))
    stats["max_qvel"] = max(stats.get("max_qvel", 0.0), vmax)
    stats["min_elbow"] = min(stats.get("min_elbow", np.inf), float(abs(q[2])))
    if vmax > C.QVEL_MAX:
        raise FilterViolation("joint_speed")
    if task is not None:
        reason = task.frame_rule(model, data, info, phase, t)
        if reason:
            raise FilterViolation(str(reason))


def contact_pairs(data, info: SceneInfo = None):
    """Set of frozenset((geom1, geom2)) over live contacts (geom -1 for flex sides)."""
    ncon = int(data.ncon)
    if ncon == 0:
        return set()
    g = data.contact.geom[:ncon]
    return {frozenset((int(a), int(b))) for a, b in g}


def contact_arrays(data):
    """(geom[ncon,2], flex[ncon,2]) views for vectorised task rules."""
    ncon = int(data.ncon)
    return data.contact.geom[:ncon], data.contact.flex[:ncon]


def contact_mask_touching(model, data, geoms: Iterable[int] = (), bodies: Iterable[int] = (),
                          flexes: Iterable[int] = ()) -> np.ndarray:
    """Boolean (ncon, 2): slot i of each contact touches one of the given geoms /
    geoms of the given bodies / flex ids."""
    ncon = int(data.ncon)
    if ncon == 0:
        return np.zeros((0, 2), dtype=bool)
    g = data.contact.geom[:ncon]
    f = data.contact.flex[:ncon]
    tab = geom_lookup(model, geoms)
    bodies = set(int(b) for b in bodies)
    if bodies:
        body_of = model.geom_bodyid
        for gg in range(model.ngeom):
            if int(body_of[gg]) in bodies:
                tab[gg] = True
    m = tab[g]
    flexes = [int(x) for x in flexes]
    if flexes:
        m |= (g < 0) & np.isin(f, flexes)
    return m


def body_contact_force(model, data, body_ids: Iterable[int], flex_ids: Iterable[int] = ()) -> float:
    """Sum of |normal force| (mj_contactForce) over contacts touching any geom of
    the given bodies or (via geom -1 + flex id) any of the given flex ids."""
    ncon = int(data.ncon)
    if ncon == 0:
        return 0.0
    m = contact_mask_touching(model, data, bodies=body_ids, flexes=flex_ids)
    idx = np.nonzero(m.any(axis=1))[0]
    f6 = np.zeros(6)
    total = 0.0
    for i in idx:
        mujoco.mj_contactForce(model, data, int(i), f6)
        total += abs(float(f6[0]))
    return float(total)


def flex_body_ids(model, flex_id: int) -> np.ndarray:
    """Body ids of the vertices of a flex (for subtree-style checks)."""
    a = int(model.flex_vertadr[flex_id])
    n = int(model.flex_vertnum[flex_id])
    return np.unique(model.flex_vertbodyid[a:a + n])
