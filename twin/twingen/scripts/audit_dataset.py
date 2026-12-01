#!/usr/bin/env python3
"""Audit a LeRobot v2.1 dataset written by twingen (PLAN "Dataset assembly and validation").

Per episode (nice-19 worker processes): PyAV frame counts of both mp4 and both
mkv == parquet rows == episodes.jsonl length == trace length (if the trace is
found under --runs-root); depth mm round-trip bit-exact on 3 frames against a
re-render? No -- Phase B already did that against the in-memory frames; here we
decode 3 frames and check dtype/shape/range plus that two decodes agree
bit-exactly (deterministic FFV1); `task_index` constant per file and equal to
episode // chunks_size (== chunk); identical parquet schema across files.
Globally: `index` contiguous 0..total_frames-1 in episode order, episodes.jsonl /
episodes_stats.jsonl complete and ordered, info.json totals consistent,
tasks.jsonl indices contiguous and matching the task_index column.

Exit code 0 = all checks pass; 1 = failures (listed), 2 = usage error.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path


def _nice():
    try:
        os.nice(19)
    except OSError:
        pass


def count_frames(path):
    import av
    n = 0
    with av.open(str(path)) as c:
        for _ in c.decode(video=0):
            n += 1
    return n


def decode_depth_frames(path, idx):
    """Decode the whole stream once, return {i: frame} for the wanted indices."""
    import av
    want = set(idx)
    out = {}
    with av.open(str(path)) as c:
        for i, fr in enumerate(c.decode(video=0)):
            if i in want:
                out[i] = fr.to_ndarray(format="gray16le")
    return out


def audit_episode(job):
    import numpy as np
    import pyarrow.parquet as pq
    root = Path(job["root"])
    ep = job["ep"]
    chunk = ep // job["chunks_size"]
    errs = []
    pp = root / "data" / f"chunk-{chunk:03d}" / f"episode_{ep:06d}.parquet"
    res = {"ep": ep, "chunk": chunk}
    try:
        table = pq.read_table(pp)
    except Exception as e:
        return {"ep": ep, "errors": [f"parquet unreadable: {e}"]}
    n = table.num_rows
    res["rows"] = n
    res["schema"] = str(table.schema)
    cols = table.column_names
    ti = table.column("task_index").to_numpy()
    if len(set(ti.tolist())) != 1:
        errs.append("task_index not constant")
    else:
        res["task_index"] = int(ti[0])
        if int(ti[0]) != chunk:
            errs.append(f"task_index {int(ti[0])} != chunk {chunk}")
    ei = table.column("episode_index").to_numpy()
    if not np.all(ei == ep):
        errs.append("episode_index column mismatch")
    fi = table.column("frame_index").to_numpy()
    if not np.array_equal(fi, np.arange(n)):
        errs.append("frame_index not 0..n-1")
    idx = table.column("index").to_numpy()
    res["index_first"], res["index_last"] = int(idx[0]), int(idx[-1])
    if not np.array_equal(idx, idx[0] + np.arange(n)):
        errs.append("index not contiguous within the file")
    ts = table.column("timestamp").to_numpy()
    if not np.allclose(ts, np.arange(n) / job["fps"], atol=1e-5):
        errs.append("timestamp != frame/fps")
    st = np.stack(table.column("observation.state").to_pylist())
    ac = np.stack(table.column("action").to_pylist())
    if st.shape != (n, 8) or ac.shape != (n, 7):
        errs.append(f"state/action shapes {st.shape} {ac.shape}")
    if not (np.all(np.isfinite(st)) and np.all(np.isfinite(ac))):
        errs.append("non-finite state/action")
    if np.any(np.abs(ac[:, :6]) > 1.0 + 1e-6) or np.any(ac[:, 6] < -1e-6) or np.any(ac[:, 6] > 1 + 1e-6):
        errs.append("action out of range")
    if job["expected_len"] is not None and job["expected_len"] != n:
        errs.append(f"episodes.jsonl length {job['expected_len']} != rows {n}")
    if job["trace_len"] is not None and job["trace_len"] != n:
        errs.append(f"trace length {job['trace_len']} != rows {n}")

    vdir = root / "videos" / f"chunk-{chunk:03d}"
    for key in ("cam_high", "cam_left_wrist"):
        p_rgb = vdir / f"observation.images.{key}" / f"episode_{ep:06d}.mp4"
        p_dep = vdir / f"observation.depth_ffv1.{key}" / f"episode_{ep:06d}.mkv"
        for p in (p_rgb, p_dep):
            if not p.exists():
                errs.append(f"missing {p.name}")
                continue
            try:
                c = count_frames(p)
            except Exception as e:
                errs.append(f"{p.name}: decode error {e}")
                continue
            if c != n:
                errs.append(f"{p.name}: {c} frames != {n} rows")
        if p_dep.exists():
            try:
                want = sorted({0, n // 2, n - 1})
                a = decode_depth_frames(p_dep, want)
                b = decode_depth_frames(p_dep, want)
                for i in want:
                    fa = a.get(i)
                    if fa is None:
                        errs.append(f"{p_dep.name}: frame {i} missing")
                        continue
                    if fa.dtype != np.uint16 or fa.shape != (job["size"], job["size"]):
                        errs.append(f"{p_dep.name}: depth dtype/shape {fa.dtype} {fa.shape}")
                    if not np.array_equal(fa, b[i]):
                        errs.append(f"{p_dep.name}: depth decode not deterministic at frame {i}")
                    if fa.max() == 0:
                        errs.append(f"{p_dep.name}: all-zero depth at frame {i}")
            except Exception as e:
                errs.append(f"{p_dep.name}: depth round-trip error {e}")
    res["errors"] = errs
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--runs-root", default="data/twin/runs",
                    help="where runs/<task>/traces live (trace length check; optional)")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()
    _nice()
    root = Path(args.root)
    meta = root / "meta"
    if not (meta / "info.json").exists():
        print("no meta/info.json", file=sys.stderr)
        sys.exit(2)
    info = json.loads((meta / "info.json").read_text())
    chunks_size = int(info["chunks_size"])
    fps = int(info["fps"])
    size = int(info["features"]["observation.images.cam_high"]["shape"][0])
    eps = [json.loads(l) for l in open(meta / "episodes.jsonl")]
    stats = [json.loads(l) for l in open(meta / "episodes_stats.jsonl")]
    tasks = [json.loads(l) for l in open(meta / "tasks.jsonl")]
    failures = []
    N = len(eps)
    if [e["episode_index"] for e in eps] != list(range(N)):
        failures.append("episodes.jsonl not 0..N-1 in order")
    if [s["episode_index"] for s in stats] != list(range(N)):
        failures.append("episodes_stats.jsonl not 0..N-1 in order")
    if [t["task_index"] for t in tasks] != list(range(len(tasks))):
        failures.append("tasks.jsonl indices not contiguous")
    task_str = {t["task_index"]: t["task"] for t in tasks}
    total_frames = sum(e["length"] for e in eps)
    for k, v in (("total_episodes", N), ("total_frames", total_frames), ("total_tasks", len(tasks)),
                 ("total_videos", 2 * N), ("total_chunks", math.ceil(N / chunks_size))):
        if info.get(k) != v:
            failures.append(f"info.json {k}={info.get(k)} != {v}")
    if info.get("splits", {}).get("train") != f"0:{N}":
        failures.append(f"info.json splits {info.get('splits')}")
    for e in eps:
        want = task_str.get(e["episode_index"] // chunks_size)
        if e["tasks"] != [want]:
            failures.append(f"episode {e['episode_index']} tasks {e['tasks']} != [{want}]")
            break
    for cam in ("cam_high", "cam_left_wrist"):
        intr = json.loads((meta / "camera_intrinsics.json").read_text())
        for k in ("fx", "fy", "cx", "cy", "width", "height"):
            if k not in intr.get(cam, {}):
                failures.append(f"camera_intrinsics {cam} missing {k}")

    # trace lengths (optional): traces live in runs/<task><chunks_size>_v4/traces/episode_<global>.npz;
    # the blocks regression run (runs/blocks_regression) reuses global ids 0.. and is excluded.
    trace_len = {}
    runs_root = Path(args.runs_root)
    conv_tasks = []
    if (meta / "state_convention.json").exists():
        conv_tasks = list(json.loads((meta / "state_convention.json").read_text()).get("tasks", {}).keys())
    trace_dirs = [runs_root / f"{name}{chunks_size}_v4" for name in conv_tasks]
    if not trace_dirs:
        trace_dirs = [d for d in runs_root.glob("*") if d.is_dir() and not d.name.startswith("blocks")]
    if runs_root.exists():
        import numpy as np
        for p in (q for d in trace_dirs for q in d.glob("traces/episode_*.npz")):
            ep = int(p.stem.split("_")[1])
            if ep < N and ep not in trace_len:
                try:
                    with np.load(p) as z:
                        trace_len[ep] = int(z["qpos"].shape[0])
                except Exception:
                    pass

    jobs = [{"root": str(root), "ep": e["episode_index"], "chunks_size": chunks_size, "fps": fps,
             "size": size, "expected_len": e["length"], "trace_len": trace_len.get(e["episode_index"])}
            for e in eps]
    t0 = time.time()
    results = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(args.workers, max(1, len(jobs))), initializer=_nice) as pool:
        for r in pool.imap_unordered(audit_episode, jobs, chunksize=4):
            results.append(r)
            if len(results) % 200 == 0:
                print(f"[audit] {len(results)}/{len(jobs)} ({time.time()-t0:.0f}s)", flush=True)
    results.sort(key=lambda r: r["ep"])
    # global index continuity and schema identity
    schemas = {r.get("schema") for r in results if "schema" in r}
    if len(schemas) != 1:
        failures.append(f"{len(schemas)} distinct parquet schemas")
    start = 0
    for r in results:
        if "rows" not in r:
            continue
        if r["index_first"] != start:
            failures.append(f"episode {r['ep']}: index starts at {r['index_first']}, expected {start}")
        start += r["rows"]
    if start != total_frames:
        failures.append(f"sum rows {start} != total_frames {total_frames}")
    per_ep_errors = {r["ep"]: r["errors"] for r in results if r.get("errors")}
    n_bad = len(per_ep_errors)
    summary = {
        "root": str(root), "episodes": N, "total_frames": total_frames, "tasks": tasks,
        "chunks_size": chunks_size, "episodes_with_errors": n_bad,
        "global_failures": failures, "trace_lengths_checked": sum(1 for j in jobs if j["trace_len"] is not None),
        "seconds": round(time.time() - t0, 1),
        "ok": not failures and n_bad == 0,
    }
    print(json.dumps(summary, indent=2), flush=True)
    for ep, errs in list(per_ep_errors.items())[:30]:
        print(f"  episode {ep}: {errs}")
    if args.report:
        Path(args.report).write_text(json.dumps({"summary": summary, "episode_errors": per_ep_errors}, indent=2) + "\n")
    sys.exit(0 if summary["ok"] else 1)


if __name__ == "__main__":
    main()
