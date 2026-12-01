# LIBERO and LIBERO-Plus

flex-π + 4DTac fine-tuned on the four LIBERO suites, evaluated on LIBERO
(40 tasks × 50 initial states) and zero-shot on LIBERO-Plus (10,030 perturbed
tasks × 1 trial). Paper: 99.1 % on LIBERO, 96.4 % on LIBERO-Plus.

LIBERO has no tactile sensors, so each Panda finger carries a virtual gel
mounted the way UniVTAC mounts its GelSight Minis; its pose follows from
forward kinematics.

All commands run from the repository root unless noted.

## 1. Data

```bash
# flex-π's LIBERO LeRobot dataset (RGB + depth, 4 suites)
huggingface-cli download flex-pi/libero_mujoco3.3.2_depth --repo-type dataset \
    --local-dir flexpi/data/libero_mujoco3.3.2_depth
# raw LIBERO demonstrations (HDF5, one directory per suite) for the Stage-0 replay
#   -> data/libero_raw/<suite>/*.hdf5   (see the LIBERO repository)
cd flexpi && bash scripts/run_precompute_text_embeds.sh libero_tactile && cd ..
```

Scene and camera geometry of every task is released in
`scripts/eval/libero/libero_geometry.json` (re-create it with
`scripts/tactile/libero_extract_geometry.py`, LIBERO env).

## 2. Gel poses and MoGe-3 geometry tokens

```bash
# FK gel poses for every LeRobot episode (flexpi env + LIBERO on PYTHONPATH)
python scripts/tactile/libero_gel_pose.py                   # -> <suite>/gel_pose/
# pad-frame MoGe-3 tokens (moge env; uses the released scripts/eval/libero/moge_scale.json,
# --calibrate re-measures it)
python scripts/tactile/libero_moge_cache.py --shard $i --num-shards 8 --device cuda:$i   # -> <suite>/moge_tac/
```

## 3. Stage 0 – pseudo-tactile targets

Each raw demonstration is replayed under mujoco 3.3.2, matched frame by frame
to its LeRobot episode, and the two virtual gel cameras are rendered on the
matched states (one job per task, 40 jobs):

```bash
for suite in libero_spatial libero_object libero_goal libero_10; do for t in $(seq 0 9); do
  python scripts/tactile/libero_stage0.py --suite $suite --task-idx $t \
      --raw-root data/libero_raw --out-root data/libero_stage0
done; done
```

## 4. Stage 1 – renderer

Build per-task roots (symlinks only), then train with the same script as on
UniVTAC. The last 10 demonstrations of every task are held out (1,296 train /
400 held out).

```bash
python scripts/tactile/libero_task_roots.py --stage0 data/libero_stage0 \
    --vis-root flexpi/data/libero_mujoco3.3.2_depth --vis-dir moge_tac \
    --out data/libero_stage1/task_roots
python scripts/tactile/train_renderer.py --data-root data/libero_stage1/task_roots \
    --vis-dir moge_tac --cond-keep geom --out flexpi/checkpoints/4dtac/libero_renderer
```

## 5. Stage 2 – policy

Warm start from flex-π's released LIBERO checkpoint (step 10860), 5,000 steps,
cosine schedule with two learning-rate groups (2e-5 for the pretrained
backbone, 1e-4 for the new tactile modules), normalisation statistics pinned to
the released checkpoint's `dataset_stats.json`:

```bash
cd flexpi
TASK_CONFIG=libero_4dtac OUTPUT_DIR=runs/libero_4dtac bash scripts/train.sh
```

## 6. Evaluation

The pseudo-tactile canvas is built **online**: at every policy step MoGe-3
runs on the live simulator views (in a worker process using the `moge` env),
pad-frame tokens are rebuilt with the training-cache code, and the frozen
renderer inside the checkpoint draws the canvas. Protocol: re-plan every 10
actions, all streams present and jointly predicted, 4 flow-matching steps.

```bash
export CKPT=flexpi/checkpoints/4dtac/libero_4dtac/checkpoints/weights/step_005000.pt
export EVAL_VENV=/path/to/flexpi-env LIBERO_ROOT=/path/to/LIBERO LIBERO_PLUS_ROOT=/path/to/LIBERO-plus
export CAM_INTRINSICS=flexpi/data/libero_mujoco3.3.2_depth/libero_object_no_noops_lerobot/meta/camera_intrinsics.json
export MOGE_TAC_PY=envs/moge/bin/python MOGE_TAC_CKPT=flexpi/checkpoints/moge-3-vitl/model.pt

BENCH=smoke bash scripts/eval/libero/eval_libero.sh 0 1 1   # 2 tasks x 2 trials
BENCH=std   bash scripts/eval/libero/eval_libero.sh 0 1 1   # LIBERO, 2,000 episodes
BENCH=plus  bash scripts/eval/libero/eval_libero.sh 0 1 3   # LIBERO-Plus, 10,030 tasks
```

Arguments are `<host index> <number of hosts> <workers per GPU>`; several
hosts sharing `OUT` split the task list, and finished tasks are skipped on
restart. Summarise LIBERO with
`python flexpi/experiments/libero/summarize_results_4suite.py --output_dir <OUT>`.

### LIBERO-Plus

LIBERO-Plus is evaluated zero-shot with the LIBERO checkpoint. LIBERO-Plus
Total is the task-count-weighted mean over its seven perturbation categories.
