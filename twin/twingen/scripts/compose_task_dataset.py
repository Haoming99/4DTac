#!/usr/bin/env python3
"""Append a standalone single-task twingen dataset to a combined one as the next task, without touching the combined one.
The forward counterpart of make_standalone_half.py (SocketCupsBlocks2500_D = SocketCups2000_D + Blocks500_D as task 2).

  compose_task_dataset.py manifest --root <dir> [--root <dir> ...] [--stat-only <dir> ...] --out <manifest.json>
      sha256 of every regular file under each --root (symlinks are recorded, not followed); --stat-only roots record
      (size, mtime_ns, inode) instead of hashing (large stage-0 trees).
  compose_task_dataset.py verify --manifest <manifest.json>
      re-checks a manifest (exit 1 on any difference).
  compose_task_dataset.py compose --base <combined> --add <standalone> --add-task <twingen task> --out <new>
      * base episodes 0..B-1: parquet, the 4 video features and the sidecar are HARD LINKS (os.link only, no copy fallback;
        inode equality asserted), never opened for writing; their `index` columns are checked (read-only) to be final;
      * added episodes 0..N-1 -> off+i with off = (#base tasks)*EPS_PER_TASK: parquet rewritten fresh (episode_index,
        task_index, and `index` continuing after the base's frames), sidecar rewritten, videos hard-linked under the new names;
      * meta written fresh by lerobot_writer.finalize with the base state convention + the added task's entry
        (shared fields asserted equal); finalize must rewrite no parquet; the first B lines of episodes.jsonl /
        episodes_stats.jsonl, camera_intrinsics.json and the base tasks must equal the base's.
  compose_task_dataset.py compose-depth --base-moge <combined_moge3> --add-moge <standalone_moge3> --off <off> --out-moge <new_moge3>
      hard links of the MoGe-3 depth files (base as is, added renamed +off) into <new_moge3>/videos/chunk-*/observation.depth_ffv1.*
  compose_task_dataset.py compose-tactile --base-tac <tactile_d> --add-stage0 <dir> --add-mogetac <dir> --add-scale <json>
      --add-task <task> --off <off> --out-tac <tactile_d1>
      stage0/{gel_pose,wrist_cam_pose,pseudo_tactile_gt} and moge_tac/: hard links (base as is, added renamed +off);
      moge_scale.json = base scales + the added task's.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from twingen import constants as C                      # noqa: E402
from twingen import lerobot_writer as W                 # noqa: E402

FEATS = ("observation.images.cam_high", "observation.images.cam_left_wrist",
         "observation.depth_ffv1.cam_high", "observation.depth_ffv1.cam_left_wrist")
SHARED = ("note", "enabled", "p_off", "R_fix", "pinch_pos_capture", "pinch_R_capture", "action")


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return str(p), h.hexdigest()


def _walk(root):
    for dp, dns, fns in os.walk(root, followlinks=False):
        for n in fns:
            yield Path(dp) / n
        for n in dns:
            if (Path(dp) / n).is_symlink():
                yield Path(dp) / n


def cmd_manifest(a):
    man = {"hash": {}, "stat": {}, "links": {}}
    files = []
    for r in a.root:
        for p in _walk(r):
            if p.is_symlink():
                man["links"][str(p)] = os.readlink(p)
            elif p.is_file():
                files.append(p)
    with ProcessPoolExecutor(a.workers) as ex:
        for k, v in ex.map(_sha, files, chunksize=16):
            man["hash"][k] = v
    for r in a.stat_only or []:
        for p in _walk(r):
            if p.is_symlink():
                man["links"][str(p)] = os.readlink(p)
            elif p.is_file():
                s = p.stat()
                man["stat"][str(p)] = [s.st_size, s.st_mtime_ns, s.st_ino]
    json.dump(man, open(a.out, "w"))
    print(f"manifest: {len(man['hash'])} hashed, {len(man['stat'])} stat-only, {len(man['links'])} symlinks -> {a.out}")


def cmd_verify(a):
    man = json.load(open(a.manifest))
    bad = []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, v in ex.map(_sha, list(man["hash"]), chunksize=16):
            if man["hash"][k] != v:
                bad.append(("hash", k))
    for k, v in man["stat"].items():
        s = Path(k).stat()
        if [s.st_size, s.st_mtime_ns, s.st_ino] != v:
            bad.append(("stat", k))
    for k, v in man["links"].items():
        if not Path(k).is_symlink() or os.readlink(k) != v:
            bad.append(("link", k))
    roots = {str(Path(k).parents[0]) for k in man["hash"]}
    print(f"verify: {len(man['hash'])} hashes, {len(man['stat'])} stats, {len(man['links'])} links; differences: {len(bad)}")
    for b in bad[:10]:
        print("  DIFF", b)
    sys.exit(1 if bad else 0)


def hard_link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        assert os.path.samefile(src, dst), f"{dst} exists and is not a link of {src}"
        return
    os.link(src, dst)
    assert os.path.samefile(src, dst)


def vpath(root, ep, feat):
    ext = "mp4" if "images" in feat else "mkv"
    return Path(root) / f"videos/chunk-{ep // C.CHUNKS_SIZE:03d}/{feat}/episode_{ep:06d}.{ext}"


def cmd_compose(a):
    base, add, out = Path(a.base), Path(a.add), Path(a.out)
    bconv = json.loads((base / "meta/state_convention.json").read_text())
    aconv = json.loads((add / "meta/state_convention.json").read_text())
    for k in SHARED:
        assert bconv.get(k) == aconv.get(k), f"state convention field {k} differs between base and added set"
    btasks = [json.loads(l) for l in open(base / "meta/tasks.jsonl")]
    nb_tasks = len(btasks)
    assert [t["task_index"] for t in btasks] == list(range(nb_tasks))
    atask = aconv["tasks"][a.add_task]
    assert int(atask["task_index"]) == 0 and len(aconv["tasks"]) == 1
    new_ti = nb_tasks
    off = new_ti * C.EPS_PER_TASK
    beps = [json.loads(l) for l in open(base / "meta/episodes.jsonl")]
    aeps = [json.loads(l) for l in open(add / "meta/episodes.jsonl")]
    assert [e["episode_index"] for e in beps] == list(range(len(beps))) and len(beps) == off, (len(beps), off)
    assert [e["episode_index"] for e in aeps] == list(range(len(aeps))) and len(aeps) <= C.EPS_PER_TASK
    b_frames = sum(int(e["length"]) for e in beps)
    # 1. base episodes: hard links; their `index` must already be final (read-only check)
    start = 0
    for e in beps:
        ep, n = int(e["episode_index"]), int(e["length"])
        src = W.parquet_path(base, ep)
        have = pq.read_table(src, columns=["index"]).column("index").to_numpy()
        assert np.array_equal(have, start + np.arange(n)), f"base parquet {src} has a non-final index column"
        start += n
        hard_link(src, W.parquet_path(out, ep))
        hard_link(base / f"meta/episodes_sidecar/episode_{ep:06d}.stats.json", out / f"meta/episodes_sidecar/episode_{ep:06d}.stats.json")
        for f in FEATS:
            hard_link(vpath(base, ep, f), vpath(out, ep, f))
    print(f"base: {len(beps)} episodes hard-linked ({b_frames} frames)", flush=True)
    # 2. added episodes: fresh parquet / sidecar, renamed video links
    start = b_frames
    for e in aeps:
        ep, n = int(e["episode_index"]), int(e["length"])
        new = off + ep
        t = pq.read_table(W.parquet_path(add, ep))
        assert t.num_rows == n
        t = t.set_column(t.schema.get_field_index("episode_index"), "episode_index", pa.array(np.full(n, new, dtype=np.int64)))
        t = t.set_column(t.schema.get_field_index("task_index"), "task_index", pa.array(np.full(n, new_ti, dtype=np.int64)))
        t = t.set_column(t.schema.get_field_index("index"), "index", pa.array(start + np.arange(n, dtype=np.int64)))
        start += n
        pp = W.parquet_path(out, new)
        pp.parent.mkdir(parents=True, exist_ok=True)
        assert not pp.exists() or pp.stat().st_nlink == 1
        pq.write_table(t, pp)
        sc = json.loads((add / f"meta/episodes_sidecar/episode_{ep:06d}.stats.json").read_text())
        assert sc["tasks"] == [atask["task_string"]] and int(sc["task_index"]) == 0
        sc["episode_index"] = new; sc["task_index"] = new_ti
        (out / f"meta/episodes_sidecar/episode_{new:06d}.stats.json").write_text(json.dumps(sc))
        for f in FEATS:
            hard_link(vpath(add, ep, f), vpath(out, new, f))
    print(f"added: {len(aeps)} episodes as {off}-{off + len(aeps) - 1}, task_index {new_ti}", flush=True)
    # 3. meta
    conv = {k: v for k, v in bconv.items()}
    conv["tasks"] = dict(bconv["tasks"])
    ti = dict(atask); ti["task_index"] = new_ti
    conv["tasks"][a.add_task] = ti
    conv["composed_of"] = {"base": str(base), "base_episodes": [0, len(beps) - 1],
                           "added": str(add), "added_task": a.add_task, "added_episodes": [off, off + len(aeps) - 1],
                           "note": "base episodes are hard links of the base dataset (byte-identical); the added task's parquets and "
                                   "sidecars are renumbered copies, its videos hard links"}
    tasks = [(int(t["task_index"]), t["task"]) for t in btasks] + [(new_ti, atask["task_string"])]
    for meta_f in ("tasks.jsonl", "episodes.jsonl", "episodes_stats.jsonl", "info.json", "camera_intrinsics.json", "state_convention.json"):
        p = out / "meta" / meta_f
        assert not p.exists() or p.stat().st_nlink == 1, f"{p} is a hard link; refusing to overwrite"
    res = W.finalize(out, tasks, conv)
    assert res["index_rewritten"] == 0, res
    assert not res["missing"], res["missing"][:5]
    # 4. identity of the base part of the meta
    for f in ("episodes.jsonl", "episodes_stats.jsonl"):
        bl = (base / "meta" / f).read_text().splitlines(); ol = (out / "meta" / f).read_text().splitlines()
        assert ol[:len(bl)] == bl, f"{f}: base lines differ"
    assert (out / "meta/camera_intrinsics.json").read_bytes() == (base / "meta/camera_intrinsics.json").read_bytes()
    assert (out / "meta/tasks.jsonl").read_text().splitlines()[:nb_tasks] == (base / "meta/tasks.jsonl").read_text().splitlines()
    bi, oi = json.loads((base / "meta/info.json").read_text()), json.loads((out / "meta/info.json").read_text())
    assert bi["features"] == oi["features"] and bi["chunks_size"] == oi["chunks_size"] and bi["fps"] == oi["fps"]
    rep = {"out": str(out), "episodes": res["episodes"], "frames": res["frames"], "tasks": res["tasks"],
           "base_episodes": len(beps), "base_frames": b_frames, "added_episodes": len(aeps), "added_frames": res["frames"] - b_frames,
           "base_files_hard_linked": len(beps) * (2 + len(FEATS)), "index_rewritten": res["index_rewritten"]}
    json.dump(rep, open(a.report, "w"), indent=1) if a.report else None
    print(json.dumps(rep))


def cmd_compose_depth(a):
    bm, am, om = Path(a.base_moge), Path(a.add_moge), Path(a.out_moge)
    n = 0
    for cam in ("cam_high", "cam_left_wrist"):
        f = f"observation.depth_ffv1.{cam}"
        for p in sorted(bm.glob(f"videos/chunk-*/{f}/episode_*.mkv")):
            ep = int(p.stem.split("_")[1]); assert ep < a.off
            hard_link(p, vpath(om, ep, f)); n += 1
        for p in sorted(am.glob(f"videos/chunk-*/{f}/episode_*.mkv")):
            ep = int(p.stem.split("_")[1])
            hard_link(p, vpath(om, a.off + ep, f)); n += 1
    print(f"depth: {n} files hard-linked into {om}")


def cmd_compose_tactile(a):
    bt, ot = Path(a.base_tac), Path(a.out_tac)
    counts = {}
    for sub, add_dir in (("stage0/gel_pose", Path(a.add_stage0) / "gel_pose"), ("stage0/wrist_cam_pose", Path(a.add_stage0) / "wrist_cam_pose"),
                         ("stage0/pseudo_tactile_gt", Path(a.add_stage0) / "pseudo_tactile_gt"), ("moge_tac", Path(a.add_mogetac))):
        n = 0
        for p in sorted((bt / sub).glob("episode_*.npy")):
            ep = int(p.stem.split("_")[1]); assert ep < a.off
            hard_link(p, ot / sub / p.name); n += 1
        for p in sorted(add_dir.glob("episode_*.npy")):
            ep = int(p.stem.split("_")[1])
            hard_link(p, ot / sub / f"episode_{a.off + ep:06d}.npy"); n += 1
        counts[sub] = n
    for f in ("cams.json",):
        if (bt / "stage0" / f).exists() and not (ot / "stage0" / f).exists():
            (ot / "stage0" / f).write_bytes((bt / "stage0" / f).read_bytes())
    sc = json.loads((bt / "moge_scale.json").read_text())
    add_sc = json.loads(Path(a.add_scale).read_text())
    assert a.add_task in add_sc and a.add_task not in sc
    sc[a.add_task] = add_sc[a.add_task]
    if f"{a.add_task}_per_episode" in add_sc:
        sc[f"{a.add_task}_per_episode"] = add_sc[f"{a.add_task}_per_episode"]
    (ot / "moge_scale.json").write_text(json.dumps(sc, indent=1))
    print("tactile:", counts, "scales:", {k: v for k, v in sc.items() if not k.endswith("_per_episode")})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest"); m.add_argument("--root", action="append", default=[]); m.add_argument("--stat-only", action="append", default=[])
    m.add_argument("--out", required=True); m.add_argument("--workers", type=int, default=32)
    v = sub.add_parser("verify"); v.add_argument("--manifest", required=True); v.add_argument("--workers", type=int, default=32)
    c = sub.add_parser("compose"); c.add_argument("--base", required=True); c.add_argument("--add", required=True)
    c.add_argument("--add-task", required=True); c.add_argument("--out", required=True); c.add_argument("--report", default="")
    d = sub.add_parser("compose-depth"); d.add_argument("--base-moge", required=True); d.add_argument("--add-moge", required=True)
    d.add_argument("--off", type=int, required=True); d.add_argument("--out-moge", required=True)
    t = sub.add_parser("compose-tactile"); t.add_argument("--base-tac", required=True); t.add_argument("--add-stage0", required=True)
    t.add_argument("--add-mogetac", required=True); t.add_argument("--add-scale", required=True); t.add_argument("--add-task", required=True)
    t.add_argument("--off", type=int, required=True); t.add_argument("--out-tac", required=True)
    a = ap.parse_args()
    {"manifest": cmd_manifest, "verify": cmd_verify, "compose": cmd_compose, "compose-depth": cmd_compose_depth,
     "compose-tactile": cmd_compose_tactile}[a.cmd](a)


if __name__ == "__main__":
    main()
