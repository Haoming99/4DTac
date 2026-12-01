#!/usr/bin/env python
"""Per-task stage-1 roots for 4D-Tactile-WAM scripts/tactile/train_renderer_stage1_v2.py, which discovers
<data-root>/univtac_*_lerobot dirs holding gel_pose/, pseudo_tactile_gt/ and the vision cache (moge_tac/).
Symlinks only: univtac_<task i>_lerobot holds episodes 1000*i .. 1000*i + count_i - 1; --tasks default socket_c,cups_c,
--counts default 1000 per task (a 500-episode third task: --counts 1000,1000,500)."""
import argparse
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--stage0", required=True); ap.add_argument("--moge-tac", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--tasks", default="socket_c,cups_c")
ap.add_argument("--counts", default="", help="episodes per task, comma list (default 1000 each)")
a = ap.parse_args()
s0, mt, out = Path(a.stage0), Path(a.moge_tac), Path(a.out)
tasks = a.tasks.split(",")
counts = [int(c) for c in a.counts.split(",")] if a.counts else [1000] * len(tasks)
assert len(counts) == len(tasks), (tasks, counts)
for task, lo, cnt in ((t, 1000 * i, counts[i]) for i, t in enumerate(tasks)):
    root = out / f"univtac_{task}_lerobot"
    n = 0
    for sub in ("gel_pose", "pseudo_tactile_gt", "moge_tac"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    for ep in range(lo, lo + cnt):
        nm = f"episode_{ep:06d}.npy"
        srcs = {"gel_pose": s0 / "gel_pose" / nm, "pseudo_tactile_gt": s0 / "pseudo_tactile_gt" / nm, "moge_tac": mt / nm}
        if not all(p.exists() for p in srcs.values()):
            continue
        for sub, src in srcs.items():
            l = root / sub / nm
            if not l.exists():
                l.symlink_to(src)
        n += 1
    print(f"{root.name}: {n} episodes linked")
    assert n == cnt, (task, n, cnt)
