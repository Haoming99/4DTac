"""Orchestrator CLI: python -m twingen.orchestrate --task {socket,cups,blocks} CMD

CMD: preview | full | phase_b | gates | lengths | finalize_all | audit

Attempt stream is deterministic (attempt k -> seed) and ledger-driven, so
`full` resumes after `preview` without touching episodes 0-19.  Episode
numbering: local episode i of task T -> global ep = T.task_index*EPS_PER_TASK + i
(socket 0-999 -> chunk-000, cups 1000-1999 -> chunk-001).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from . import constants as C  # noqa: E402
from . import render as RND  # noqa: E402
from . import simulate as SIM  # noqa: E402
from .tasks.base import get_task  # noqa: E402

TASK = None          # TaskSpec of this run
RUN_ROOT = None      # per-task run root
LEDGER = TRACES = DEMOS = None
BLOCK = C.PHASE_A_WORKERS
ERROR_ABORT_FRACTION = 0.5   # abort Phase A if more than this fraction of a block raised exceptions


def set_task(name: str):
    global TASK, RUN_ROOT, LEDGER, TRACES, DEMOS
    TASK = get_task(name)
    RUN_ROOT = C.run_root(name)
    LEDGER = RUN_ROOT / "attempts.jsonl"
    TRACES = RUN_ROOT / "traces"
    DEMOS = RUN_ROOT / "demos"
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    if name == "blocks" and "TWINGEN_OUT_ROOT" not in os.environ:
        C.OUT_ROOT = RUN_ROOT / "dataset"   # never write the regression into the real dataset
    return TASK


def ep_offset() -> int:
    return int(TASK.task_index) * C.EPS_PER_TASK


def to_global(local_ep: int) -> int:
    return ep_offset() + int(local_ep)


def trace_path(local_ep: int) -> Path:
    return TRACES / f"episode_{to_global(local_ep):06d}.npz"


def demo_path(local_ep: int) -> str:
    return str(DEMOS / f"episode_{to_global(local_ep):06d}_3up.mp4")


def _ts():
    return time.strftime("%H:%M:%S")


# ── ledger ───────────────────────────────────────────────────────────────────
def _read_ledger():
    entries = []
    if LEDGER.exists():
        with open(LEDGER) as f:
            for line in f:
                entries.append(json.loads(line))
    return entries


def _append_ledger(rows):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _row(out):
    r = {k2: v for k2, v in out.items() if k2 != "trace"}
    if "traceback" in r:
        r["traceback"] = r["traceback"][-1500:]
    return r


def _save_trace(local_ep, out):
    TRACES.mkdir(parents=True, exist_ok=True)
    SIM.save_trace(trace_path(local_ep), out)


def _n_keepers() -> int:
    return len(list(TRACES.glob("episode_*.npz"))) if TRACES.exists() else 0


def _unrendered(local_eps) -> list:
    """Local episodes without a sidecar in OUT_ROOT (sidecar = atomic completion marker)."""
    from . import lerobot_writer as W
    return [ep for ep in local_eps if not W.sidecar_path(C.OUT_ROOT, to_global(ep)).exists()]


# ── Phase A ──────────────────────────────────────────────────────────────────
def phase_a(target_keepers: int):
    from . import layout as L
    L.ensure_masks(TASK)  # build once in the parent (EGL), before workers need it
    entries = _read_ledger()
    next_k = max((e["k"] for e in entries), default=-1) + 1
    # keepers = saved trace files, the source of truth (ledger 'ok' rows include
    # superseded originals of replaced episodes)
    keepers = _n_keepers()
    print(f"[A {_ts()}] task={TASK.name} resume: {keepers} keepers, next attempt k={next_k}, "
          f"workers={C.PHASE_A_WORKERS}, block={BLOCK}", flush=True)
    if keepers >= target_keepers:
        return keepers
    ctx = mp.get_context("spawn")
    with ctx.Pool(C.PHASE_A_WORKERS, initializer=SIM._init_worker, initargs=(TASK.name,)) as pool:
        while keepers < target_keepers:
            ks = list(range(next_k, next_k + BLOCK))
            t0 = time.time()
            results = pool.map(SIM.run_attempt_k, ks, chunksize=1)   # ordered -> deterministic numbering
            rows = []
            n_err = 0
            for out in results:
                row = _row(out)
                if out["status"] == "ok" and keepers < target_keepers:
                    row["episode_index"] = keepers
                    row["episode_global"] = to_global(keepers)
                    _save_trace(keepers, out)
                    keepers += 1
                elif out["status"] == "ok":
                    row["status"] = "surplus"
                elif out["status"] == "error":
                    n_err += 1
                rows.append(row)
            _append_ledger(rows)
            next_k += BLOCK
            n_ok = sum(1 for r in rows if "episode_index" in r)
            reasons = {}
            for r in rows:
                if r["status"] not in ("ok", "surplus"):
                    reasons[r.get("reason")] = reasons.get(r.get("reason"), 0) + 1
            print(f"[A {_ts()}] block k<{next_k}: +{n_ok} keepers ({keepers}/{target_keepers}) "
                  f"in {time.time()-t0:.1f}s; fails={reasons}", flush=True)
            if n_err:
                tb = next(r.get("traceback", "") for r in rows if r["status"] == "error")
                print(f"[A] {n_err} worker exceptions in this block; first traceback:\n{tb}", flush=True)
                if n_err > ERROR_ABORT_FRACTION * len(rows):
                    raise RuntimeError("too many worker exceptions in Phase A; see ledger")
    return keepers


def _episode_lengths() -> dict:
    """{local_ep: n_frames} from the saved traces."""
    lengths = {}
    for p in sorted(TRACES.glob("episode_*.npz")) if TRACES.exists() else []:
        ep = int(p.stem.split("_")[1]) - ep_offset()
        with np.load(p) as tr:
            lengths[ep] = int(tr["qpos"].shape[0])
    return lengths


def write_lengths(require_complete: bool = True) -> dict:
    lengths = _episode_lengths()
    if require_complete:
        assert sorted(lengths) == list(range(C.EPS_PER_TASK)), \
            f"{TASK.name}: {len(lengths)} traces, expected {C.EPS_PER_TASK}"
    p = RUN_ROOT / "lengths.json"
    p.write_text(json.dumps({"task": TASK.name, "task_index": TASK.task_index,
                             "lengths": {str(k): v for k, v in sorted(lengths.items())},
                             "total_frames": int(sum(lengths.values()))}, indent=0) + "\n")
    print(f"[lengths] {TASK.name}: {len(lengths)} episodes, {sum(lengths.values())} frames -> {p}", flush=True)
    return lengths


def frame_base(strict: bool) -> int:
    """Sum of frames of all dataset tasks with a smaller task_index (from their
    lengths.json).  strict: assert they exist and are complete."""
    base = 0
    for name in C.DATASET_TASKS:
        t = get_task(name)
        if t.task_index >= TASK.task_index:
            continue
        p = C.run_root(name) / "lengths.json"
        if not p.exists():
            msg = f"{p} missing (run `--task {name} lengths` first)"
            if strict:
                raise FileNotFoundError(msg)
            print(f"[B] WARNING: {msg}; using frame offset 0 (index is rewritten at finalize)", flush=True)
            continue
        d = json.loads(p.read_text())
        n = len(d["lengths"])
        if n != C.EPS_PER_TASK:
            msg = f"{p}: {n} episodes, expected {C.EPS_PER_TASK}"
            if strict:
                raise AssertionError(msg)
            print(f"[B] WARNING: {msg}", flush=True)
        base += int(d["total_frames"])
    return base


# ── Phase B ──────────────────────────────────────────────────────────────────
def phase_b(local_eps, demo_eps, strict_offsets: bool = True):
    lengths = _episode_lengths()
    base = frame_base(strict_offsets)
    starts, acc = {}, base
    for ep in sorted(lengths):
        starts[ep] = acc
        acc += lengths[ep]
    jobs = []
    DEMOS.mkdir(parents=True, exist_ok=True)
    for ep in local_eps:
        jobs.append({
            "ep_idx": to_global(ep),
            "trace_path": str(trace_path(ep)),
            "out_root": str(C.OUT_ROOT),
            "frame_start": starts[ep],
            "task_index": int(TASK.task_index),
            "task_string": TASK.task_string,
            "demo_path": demo_path(ep) if ep in demo_eps else None,
        })
    ctx = mp.get_context("spawn")
    report = []
    t0 = time.time()
    nw = min(C.PHASE_B_WORKERS, max(1, len(jobs)))
    print(f"[B {_ts()}] task={TASK.name} rendering {len(jobs)} episodes with {nw} EGL workers "
          f"(frame base {base}) -> {C.OUT_ROOT}", flush=True)
    with ctx.Pool(nw, initializer=RND._init_render_worker, initargs=(TASK.name, C.GPUS)) as pool:
        for res in pool.imap_unordered(RND.render_episode, jobs, chunksize=1):
            report.append(res)
            if len(report) % 50 == 0:
                print(f"[B {_ts()}] {len(report)}/{len(jobs)} rendered ({time.time()-t0:.0f}s)", flush=True)
    report.sort(key=lambda r: r["ep_idx"])
    rp = RUN_ROOT / "render_report.jsonl"
    with open(rp, "a") as f:
        for r in report:
            f.write(json.dumps(r) + "\n")
    bad = [r for r in report if not (r["seg_ok"] and r["depth_roundtrip_ok"] and r["rgb_frames_ok"])]
    print(f"[B {_ts()}] done {len(report)} eps in {time.time()-t0:.0f}s; bad: "
          f"{[r['ep_idx'] for r in bad]}", flush=True)
    return bad


def _regenerate_episodes(local_eps):
    """Replace the traces of the given local episode indices with fresh keepers,
    continuing the deterministic attempt stream (ordered blocks on a pool)."""
    entries = _read_ledger()
    next_k = max((e["k"] for e in entries), default=-1) + 1
    todo = list(local_eps)
    nw = min(C.PHASE_A_WORKERS, max(2, 4 * len(todo)))
    ctx = mp.get_context("spawn")
    with ctx.Pool(nw, initializer=SIM._init_worker, initargs=(TASK.name,)) as pool:
        while todo:
            ks = list(range(next_k, next_k + nw))
            results = pool.map(SIM.run_attempt_k, ks, chunksize=1)
            rows = []
            for out in results:
                row = _row(out)
                if out["status"] == "ok" and todo:
                    ep = todo.pop(0)
                    row["episode_index"] = ep
                    row["episode_global"] = to_global(ep)
                    row["replacement"] = True
                    _save_trace(ep, out)
                    print(f"[A {_ts()}] replaced local episode {ep} (global {to_global(ep)}) "
                          f"with attempt k={out['k']}", flush=True)
                elif out["status"] == "ok":
                    row["status"] = "surplus"
                rows.append(row)
            _append_ledger(rows)
            next_k += nw


def phase_b_checked(local_eps, demo_eps, max_rounds: int = 5, strict_offsets: bool = True):
    eps = list(local_eps)
    for _ in range(max_rounds):
        bad = phase_b(eps, demo_eps, strict_offsets)
        if not bad:
            return
        bad_eps = [r["ep_idx"] - ep_offset() for r in bad]
        _regenerate_episodes(bad_eps)
        eps = bad_eps
    raise RuntimeError(f"episodes still failing render checks after {max_rounds} rounds: {bad_eps}")


# ── Gates ────────────────────────────────────────────────────────────────────
def _g1_job(path):
    from . import verify as V
    return str(path), V.replay_gate(path)


def run_gates(n_eps: int, g1_sample: int = 50):
    from . import verify as V
    rng = np.random.default_rng(0)
    g1_eps = sorted(set(range(min(20, n_eps))) |
                    set(rng.choice(n_eps, size=min(g1_sample, n_eps), replace=False).tolist()))
    paths = [trace_path(ep) for ep in g1_eps]
    nw = min(C.PHASE_A_WORKERS, len(paths))
    ctx = mp.get_context("spawn")
    g1 = {}
    t0 = time.time()
    with ctx.Pool(nw, initializer=SIM._init_worker, initargs=(TASK.name,)) as pool:
        for p, res in pool.imap_unordered(_g1_job, paths, chunksize=1):
            ep = int(Path(p).stem.split("_")[1]) - ep_offset()
            g1[ep] = res
            print(f"[G1] ep {ep}: {res}", flush=True)
    print(f"[G1] {len(g1)} episodes in {time.time()-t0:.0f}s", flush=True)
    g2 = {}
    for ep in range(n_eps):
        g2[ep] = V.integration_gate(trace_path(ep))
    g2_bad = [ep for ep, r in g2.items() if not r["ok"]]
    summary = {
        "task": TASK.name,
        "g1_ok": all(r["ok"] for r in g1.values()),
        "g1_max_dev": max(r["max_qpos_dev"] for r in g1.values()),
        "g1_max_flexvert_dev": max((r.get("max_flexvert_dev", 0.0) for r in g1.values()), default=0.0),
        "g1_eps_checked": len(g1),
        "g2_ok": not g2_bad,
        "g2_bad_eps": g2_bad,
        "g2_pos_mean_mm_overall": float(np.mean([r["pos_mean_mm"] for r in g2.values()])),
        "g2_pos_max_mm_overall": float(np.max([r["pos_max_mm"] for r in g2.values()])),
        "g2_rot_max_deg_overall": float(np.max([r["rot_max_deg"] for r in g2.values()])),
    }
    (RUN_ROOT / "gates.json").write_text(json.dumps(
        {"summary": summary, "g1": {str(k): v for k, v in sorted(g1.items())},
         "g2": {str(k): v for k, v in g2.items()}}, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return summary


# ── Finalize / audit ─────────────────────────────────────────────────────────
def do_finalize_all(out_root: Path = None):
    """Finalize the dataset at OUT_ROOT from all sidecars (all tasks)."""
    from . import lerobot_writer as W
    from . import scene as S
    out_root = Path(out_root or C.OUT_ROOT)
    eps = W.read_sidecars(out_root)
    assert eps, f"no sidecars under {out_root}"
    tasks = sorted({(int(e.get("task_index", 0)), str(e["tasks"][0])) for e in eps})
    names = [t for t in C.DATASET_TASKS if get_task(t).task_index in {ti for ti, _ in tasks}]
    if TASK is not None and TASK.name not in names and TASK.task_index in {ti for ti, _ in tasks}:
        names = [TASK.name]   # blocks regression dataset
    conv = None
    per_task = {}
    for name in names:
        t = get_task(name)
        model = S.load_model(t)
        info = S.analyze(model, t)
        d = S.state_convention_dict(info, t)
        if conv is None:
            conv = {k: v for k, v in d.items() if k not in ("task", "task_index", "task_string", "scene_hash", "meta")}
        per_task[name] = {k: d[k] for k in ("task_index", "task_string", "scene_hash", "meta")}
    assert conv is not None
    conv["tasks"] = per_task
    conv["generator"] = {"package": "twingen", "base_seed": C.BASE_SEED, "eps_per_task": C.EPS_PER_TASK}
    res = W.finalize(out_root, tasks, conv)
    print(json.dumps({k: v for k, v in res.items() if k != "missing"}, indent=2), flush=True)
    if res["missing"]:
        print(json.dumps({"missing_head": res["missing"][:20], "n_missing": len(res["missing"])}, indent=2))
    assert not res["missing"], "missing files at finalize"
    return res


def do_audit(out_root: Path = None, workers: int = 32):
    script = Path(__file__).resolve().parent.parent / "scripts" / "audit_dataset.py"
    cmd = [sys.executable, str(script), "--root", str(out_root or C.OUT_ROOT), "--workers", str(workers),
           "--runs-root", str(C.RUNS_ROOT)]
    if RUN_ROOT is not None:
        cmd += ["--report", str(RUN_ROOT.parent / f"audit_{Path(out_root or C.OUT_ROOT).name}.json")]
    print("[audit]", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


# ── CLI ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["preview", "full", "phase_b", "gates", "lengths", "finalize_all", "audit"])
    ap.add_argument("--task", default=None, help="registered task plugin: socket, cups, blocks, socket_a, ...")
    ap.add_argument("--target", type=int, default=None, help="keepers for this task (default EPS_PER_TASK)")
    ap.add_argument("--from-ep", type=int, default=0, help="phase_b: first local episode")
    ap.add_argument("--to-ep", type=int, default=None, help="phase_b: last local episode (inclusive)")
    ap.add_argument("--preview-n", type=int, default=20)
    ap.add_argument("--allow-missing-offsets", action="store_true",
                    help="phase_b/full: do not require lower tasks' lengths.json (index is rewritten at finalize)")
    ap.add_argument("--out-root", default=None)
    args = ap.parse_args()
    if args.cmd not in ("finalize_all", "audit") and args.task is None:
        ap.error("--task is required")
    if args.task:
        set_task(args.task)
    if args.out_root:
        C.OUT_ROOT = Path(args.out_root)
    target = args.target or C.EPS_PER_TASK
    n_prev = min(args.preview_n, target)

    if args.cmd == "preview":
        phase_a(n_prev)
        phase_b_checked(range(n_prev), demo_eps=set(range(n_prev)), strict_offsets=False)
        run_gates(n_prev)
    elif args.cmd == "full":
        phase_a(target)
        write_lengths(require_complete=(target == C.EPS_PER_TASK))
        demo_eps = set(range(20)) | set(range(20, target, 20))
        todo = _unrendered(range(target))   # resumable: preview episodes / crashes are skipped or redone
        print(f"[B] {len(todo)} of {target} episodes still to render", flush=True)
        if todo:
            phase_b_checked(todo, demo_eps=demo_eps, strict_offsets=not args.allow_missing_offsets)
        write_lengths(require_complete=(target == C.EPS_PER_TASK))
        run_gates(target)
    elif args.cmd == "phase_b":
        to_ep = args.to_ep if args.to_ep is not None else target - 1
        demo_eps = set(range(20)) | set(range(20, target, 20))
        phase_b_checked(range(args.from_ep, to_ep + 1), demo_eps=demo_eps,
                        strict_offsets=not args.allow_missing_offsets)
        write_lengths(require_complete=False)
    elif args.cmd == "gates":
        run_gates(target)
    elif args.cmd == "lengths":
        write_lengths(require_complete=(target == C.EPS_PER_TASK))
    elif args.cmd == "finalize_all":
        do_finalize_all()
    elif args.cmd == "audit":
        sys.exit(do_audit())


if __name__ == "__main__":
    main()
