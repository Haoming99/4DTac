"""LeRobot v2.1 writer: per-episode parquet + stats sidecar, then finalize meta
(multi-task: task_index column, tasks.jsonl with one line per task, index
column rewritten from the final cumulative lengths)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import constants as C


def _stats(arr: np.ndarray) -> dict:
    return {
        "min": arr.min(axis=0).tolist(),
        "max": arr.max(axis=0).tolist(),
        "mean": arr.mean(axis=0).tolist(),
        "std": arr.std(axis=0).tolist(),
        "count": [int(arr.shape[0])],
    }


def parquet_path(out_root: Path, ep: int) -> Path:
    return Path(out_root) / "data" / f"chunk-{C.chunk_of(ep):03d}" / f"episode_{ep:06d}.parquet"


def sidecar_path(out_root: Path, ep: int) -> Path:
    return Path(out_root) / "meta" / "episodes_sidecar" / f"episode_{ep:06d}.stats.json"


def video_paths(out_root: Path, ep: int) -> list:
    vdir = Path(out_root) / "videos" / f"chunk-{C.chunk_of(ep):03d}"
    out = []
    for key in ("cam_high", "cam_left_wrist"):
        out.append(vdir / f"observation.images.{key}" / f"episode_{ep:06d}.mp4")
        out.append(vdir / f"observation.depth_ffv1.{key}" / f"episode_{ep:06d}.mkv")
    return out


def _table(state, action, ep, frame_start, task_index):
    n = state.shape[0]
    ts = (np.arange(n) / C.FPS).astype(np.float32)
    f32list = pa.list_(pa.float32())
    return pa.table({
        "observation.state": pa.array([row for row in state], type=f32list),
        "action": pa.array([row for row in action], type=f32list),
        "timestamp": pa.array(ts, type=pa.float32()),
        "frame_index": pa.array(np.arange(n, dtype=np.int64)),
        "episode_index": pa.array(np.full(n, ep, dtype=np.int64)),
        "index": pa.array(frame_start + np.arange(n, dtype=np.int64)),
        "task_index": pa.array(np.full(n, int(task_index), dtype=np.int64)),
    })


def write_episode_tables(out_root: Path, ep: int, trace, frame_start: int,
                         task_index: int, task_string: str) -> None:
    """Parquet for global episode `ep` + its stats sidecar (written last: the
    sidecar is the episode's atomic completion marker)."""
    out_root = Path(out_root)
    n = trace["qpos"].shape[0]
    state = np.asarray(trace["state"], dtype=np.float32)
    action = np.asarray(trace["action"], dtype=np.float32)
    assert state.shape == (n, 8) and action.shape == (n, 7)
    table = _table(state, action, int(ep), int(frame_start), int(task_index))
    pp = parquet_path(out_root, ep)
    pp.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, pp)

    sidecar = {
        "episode_index": int(ep),
        "length": int(n),
        "tasks": [str(task_string)],
        "task_index": int(task_index),
        "task": str(task_string),
        "stats": {"observation.state": _stats(state), "action": _stats(action)},
    }
    sp = sidecar_path(out_root, ep)
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(sidecar) + "\n")


def _video_feature(key: str) -> dict:
    return {
        "dtype": "video",
        "shape": [C.OUT_SIZE, C.OUT_SIZE, 3],
        "names": ["height", "width", "channel"],
        "info": {
            "video.fps": C.FPS, "video.height": C.OUT_SIZE, "video.width": C.OUT_SIZE,
            "video.codec": "h264", "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False, "video.channels": 3, "has_audio": False,
        },
    }


def _depth_feature() -> dict:
    return {
        "dtype": "depth_video",
        "shape": [C.OUT_SIZE, C.OUT_SIZE, 1],
        "names": ["height", "width", "depth"],
        "info": {
            "video.fps": C.FPS, "video.height": C.OUT_SIZE, "video.width": C.OUT_SIZE,
            "video.codec": "ffv1", "video.pix_fmt": "gray16le",
            "video.is_depth_map": True, "video.channels": 1, "has_audio": False,
            "depth_ext": ".mkv",
        },
        "depth_format": "gray16le_mm",
    }


def _scalar(dtype: str) -> dict:
    return {"dtype": dtype, "shape": [1], "names": None}


def features() -> dict:
    return {
        "observation.images.cam_high": _video_feature("cam_high"),
        "observation.images.cam_left_wrist": _video_feature("cam_left_wrist"),
        "observation.state": {"dtype": "float32", "shape": [8], "names": {
            "motors": ["x", "y", "z", "rx", "ry", "rz", "finger_l", "finger_r"]}},
        "action": {"dtype": "float32", "shape": [7], "names": {
            "motors": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]}},
        "timestamp": _scalar("float32"),
        "frame_index": _scalar("int64"),
        "episode_index": _scalar("int64"),
        "index": _scalar("int64"),
        "task_index": _scalar("int64"),
        "observation.depth_ffv1.cam_high": _depth_feature(),
        "observation.depth_ffv1.cam_left_wrist": _depth_feature(),
    }


def camera_intrinsics() -> dict:
    intr = {}
    for cam, key in ((C.CAM_FIXED, "cam_high"), (C.CAM_WRIST, "cam_left_wrist")):
        intr[key] = {"fx": C.out_fx(cam), "fy": C.out_fy(cam),
                     "cx": C.OUT_SIZE / 2, "cy": C.OUT_SIZE / 2,
                     "width": C.OUT_SIZE, "height": C.OUT_SIZE}
    return intr


def read_sidecars(out_root: Path) -> list:
    sdir = Path(out_root) / "meta" / "episodes_sidecar"
    return [json.loads(p.read_text()) for p in sorted(sdir.glob("episode_*.stats.json"))]


def rewrite_index_columns(out_root: Path, eps: list) -> int:
    """Rewrite the `index` column of every parquet from the final cumulative
    lengths (replacement rounds leave stale values).  Returns #files rewritten."""
    out_root = Path(out_root)
    start = 0
    rewritten = 0
    for e in eps:
        ep, n = int(e["episode_index"]), int(e["length"])
        pp = parquet_path(out_root, ep)
        table = pq.read_table(pp)
        assert table.num_rows == n, f"{pp}: {table.num_rows} rows != sidecar length {n}"
        want = start + np.arange(n, dtype=np.int64)
        have = table.column("index").to_numpy()
        if not np.array_equal(have, want):
            i = table.schema.get_field_index("index")
            table = table.set_column(i, "index", pa.array(want))
            pq.write_table(table, pp)
            rewritten += 1
        start += n
    return rewritten


def finalize(out_root: Path, tasks: list, state_convention: dict) -> dict:
    """tasks: list of (task_index, task_string).  Writes tasks.jsonl,
    episodes.jsonl, episodes_stats.jsonl, info.json, camera_intrinsics.json,
    state_convention.json; rewrites `index`; checks completeness."""
    out_root = Path(out_root)
    eps = read_sidecars(out_root)
    assert eps, "no sidecars"
    assert [e["episode_index"] for e in eps] == list(range(len(eps))), "episode gap"
    total_frames = sum(int(e["length"]) for e in eps)
    tasks = sorted({(int(ti), str(ts)) for ti, ts in tasks})
    assert [ti for ti, _ in tasks] == list(range(len(tasks))), "task_index gap"
    task_str = dict(tasks)
    for e in eps:
        ti = int(e.get("task_index", 0))
        assert ti in task_str, f"episode {e['episode_index']} has unknown task_index {ti}"
        assert e["tasks"] == [task_str[ti]], f"episode {e['episode_index']} task string mismatch"
        want_ti = e["episode_index"] // C.EPS_PER_TASK
        assert ti == want_ti, f"episode {e['episode_index']}: task_index {ti} != {want_ti}"

    meta = out_root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    with open(meta / "tasks.jsonl", "w") as f:
        for ti, ts in tasks:
            f.write(json.dumps({"task_index": ti, "task": ts}) + "\n")
    with open(meta / "episodes.jsonl", "w") as f:
        for e in eps:
            f.write(json.dumps({"episode_index": e["episode_index"],
                                "tasks": e["tasks"], "length": e["length"]}) + "\n")
    with open(meta / "episodes_stats.jsonl", "w") as f:
        for e in eps:
            f.write(json.dumps({"episode_index": e["episode_index"],
                                "stats": e["stats"]}) + "\n")
    (meta / "camera_intrinsics.json").write_text(json.dumps(camera_intrinsics(), indent=2) + "\n")

    n = len(eps)
    info = {
        "codebase_version": "v2.1",
        "robot_type": "ur5_robotiq_2f85_twin_v4",
        "total_episodes": n,
        "total_frames": total_frames,
        "total_tasks": len(tasks),
        "total_videos": 2 * n,
        "total_chunks": int(math.ceil(n / C.CHUNKS_SIZE)),
        "chunks_size": int(C.CHUNKS_SIZE),
        "fps": C.FPS,
        "splits": {"train": f"0:{n}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features(),
    }
    (meta / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    (meta / "state_convention.json").write_text(json.dumps(state_convention, indent=2) + "\n")

    rewritten = rewrite_index_columns(out_root, eps)

    # completeness check: every declared file exists
    missing = []
    for e in eps:
        ep = e["episode_index"]
        for p in video_paths(out_root, ep) + [parquet_path(out_root, ep)]:
            if not p.exists():
                missing.append(str(p))
    return {"episodes": n, "frames": total_frames, "tasks": tasks,
            "index_rewritten": rewritten, "missing": missing}
