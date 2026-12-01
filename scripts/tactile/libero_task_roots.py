"""Per-task virtual dataset roots for train_renderer.py on LIBERO.

train_renderer.py expects one directory per task named univtac_<name>_lerobot holding gel_pose/,
pseudo_tactile_gt/ and <vis_dir>/. This script builds that layout for the 40 LIBERO tasks with
symlinks only: Stage-0 outputs (libero_stage0.py) are matched to LeRobot episodes through
align/taskNN.json, and the renderer inputs come from <vis_root>/<suite>_no_noops_lerobot/<vis_dir>
(moge_tac from libero_moge_cache.py for the released model). Episodes without an input file are skipped.

  python scripts/tactile/libero_task_roots.py --stage0 data/libero_stage0 \
      --vis-root flexpi/data/libero_mujoco3.3.2_depth --vis-dir moge_tac --out data/libero_stage1/task_roots
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--stage0", default="data/libero_stage0")
ap.add_argument("--vis-root", default="flexpi/data/libero_mujoco3.3.2_depth")
ap.add_argument("--vis-dir", default="moge_tac")
ap.add_argument("--out", default="data/libero_stage1/task_roots")
a = ap.parse_args()

S0, R, n_ep = Path(a.stage0), Path(a.out), 0
for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
    s0 = S0 / f"{suite}_no_noops_lerobot"
    dt = Path(a.vis_root) / f"{suite}_no_noops_lerobot" / a.vis_dir
    for ti in range(10):
        al = json.load(open(s0 / f"align/task{ti:02d}.json"))
        root = R / f"univtac_{suite.replace('libero_', 'L')}t{ti:02d}_lerobot"
        for sub in ("gel_pose", "pseudo_tactile_gt", "gel_geom_gt", a.vis_dir):
            (root / sub).mkdir(parents=True, exist_ok=True)
        for r in al["mapping"]:
            if not r.get("matched"):
                continue
            n = f"episode_{r['lerobot_ep']:06d}.npy"
            if not (dt / n).exists():
                continue
            for sub, src in (("gel_pose", s0 / "gel_pose"), ("pseudo_tactile_gt", s0 / "pseudo_tactile_gt"),
                             ("gel_geom_gt", s0 / "gel_geom_gt"), (a.vis_dir, dt)):
                link = root / sub / n
                if not link.exists():
                    link.symlink_to((src / n).resolve())
            n_ep += 1
print("episodes linked", n_ep)
