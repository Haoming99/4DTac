#!/usr/bin/env bash
# LIBERO / LIBERO-Plus evaluation of a flex-pi + 4DTac checkpoint with ONLINE pseudo-tactile:
# at every policy step MoGe-3 runs on the live simulator views, pad-frame geometry tokens are rebuilt
# with the training-cache code (flexpi/experiments/libero/tactile_online_moge.py), and the frozen
# renderer inside the checkpoint draws the canvas. Protocol = flex-pi's default LIBERO eval:
# re-plan every 10 actions, every stream present and jointly predicted, 4 flow-matching steps,
# binarize_gripper + num_steps_wait 30 (configs/sim_libero.yaml), step budget 400 (700 for libero_10).
#
# Usage (host <idx> of <n_hosts>, <workers> per GPU; all hosts must share OUT):
#   BENCH=smoke bash scripts/eval/libero/eval_libero.sh 0 1 1     # 2 tasks x 2 trials
#   BENCH=std   bash scripts/eval/libero/eval_libero.sh 0 1 1     # LIBERO: 4 suites x 10 tasks x 50 trials
#   BENCH=plus  bash scripts/eval/libero/eval_libero.sh 0 1 3     # LIBERO-Plus: all 10,030 tasks x 1 trial
# Resumable: tasks that already have a result json are skipped.
#
# Required env:
#   CKPT             <run>/checkpoints/weights/step_005000.pt (config.yaml + dataset_stats.json two levels up)
#   EVAL_VENV        venv with flexpi + LIBERO deps (scripts/eval/libero/envs/flexpi_libero_env.txt)
#   LIBERO_ROOT      Lifelong-Robot-Learning/LIBERO @ 8f1084e
#   LIBERO_PLUS_ROOT sylvestf/LIBERO-plus @ 4976dc3, with libero/libero/assets/new_objects
#   CAM_INTRINSICS   <libero_object_no_noops_lerobot>/meta/camera_intrinsics.json
#   MOGE_TAC_PY      python of the MoGe env (numpy>=2; scripts/eval/libero/envs/moge_env.txt)
#   MOGE_TAC_CKPT    MoGe-3 ViT-L weights (model.pt)
# Optional env:
#   GPUS (default 0), OUT, MOGE_INPUT_CODEC (h264), MOGE_GEOMETRY_SOURCE (live).
set -u
IDX=${1:-0}; NH=${2:-1}; NW=${3:-1}
: "${BENCH:?BENCH=smoke|std|plus}"
M=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)           # <repo>/scripts/eval/libero
R=$(cd "$M/../../.." && pwd)                               # <repo>
X=$R/flexpi
: "${CKPT:?CKPT=<run>/checkpoints/weights/step_XXXXXX.pt (config.yaml + dataset_stats.json two levels up)}"
: "${EVAL_VENV:?}" "${LIBERO_ROOT:?}" "${LIBERO_PLUS_ROOT:?}" "${CAM_INTRINSICS:?}" "${MOGE_TAC_PY:?}" "${MOGE_TAC_CKPT:?}"
export MOGE_TAC_DIR=${MOGE_TAC_DIR:-$M} MOGE_TAC_SCRIPTS_DIR=${MOGE_TAC_SCRIPTS_DIR:-$R/scripts/tactile} MOGE_TAC_PY MOGE_TAC_CKPT
RUN=$(cd "$(dirname "$CKPT")/../.." && pwd); STATS=$RUN/dataset_stats.json
CODEC=${MOGE_INPUT_CODEC:-h264}; GEO=${MOGE_GEOMETRY_SOURCE:-live}
REPLAN=10; JOINT=true
TAG=$(basename "$RUN")_$(basename "$CKPT" .pt)
OUT=${OUT:-$R/results/libero/${TAG}_${BENCH}}; mkdir -p "$OUT/pools"
[ -f "$CKPT" ] && [ -f "$STATS" ] && [ -f "$RUN/config.yaml" ] || { echo "missing ckpt/config/stats under $RUN" >&2; exit 1; }
COMMON=(task=libero_unified_flex_2cam224_32d_rotvec_1e-4 ckpt=$CKPT gpu_id=0 EVALUATION.dataset_stats_path=$STATS
  "+EVALUATION.camera_intrinsics_path=$CAM_INTRINSICS"
  EVALUATION.output_dir=$OUT
  "+EVALUATION.infer_present_video=true" "+EVALUATION.infer_present_dino=true" "+EVALUATION.infer_present_pointmap=true"
  "+EVALUATION.infer_joint_video=$JOINT" "+EVALUATION.infer_joint_dino=$JOINT" "+EVALUATION.infer_joint_pointmap=$JOINT"
  EVALUATION.replan_steps=$REPLAN EVALUATION.num_inference_steps=4
  "+EVALUATION.online_tactile=true" "+EVALUATION.online_tactile_source=moge"
  "+EVALUATION.moge_input_codec=$CODEC" "+EVALUATION.moge_geometry_source=$GEO"
  "+EVALUATION.infer_present_tactile=true" "+EVALUATION.infer_joint_tactile=$JOINT")
source $EVAL_VENV/bin/activate
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}; GPUS=${GPUS:-0}; unset LIBERO_CONFIG_PATH
{ echo "bench=$BENCH host=$IDX/$NH workers=$NW $(date -u +%FT%TZ)"; echo "ckpt=$CKPT"
  echo "code=$(git -C $R rev-parse --short HEAD 2>/dev/null) (+dirty: $(git -C $R status --short 2>/dev/null | wc -l) paths)"
  printf '%s\n' "${COMMON[@]}"; } > "$OUT/eval_meta_host$IDX.txt"
cd "$X"
if [ "$BENCH" = smoke ] || [ "$BENCH" = std ]; then
  export PYTHONPATH="$LIBERO_ROOT:$X/src"
  SH=$OUT/pools/host$IDX.txt; : > "$SH"
  if [ "$BENCH" = smoke ]; then
    printf '%s\n' ${SMOKE_TASKS:-libero_spatial,0 libero_goal,0} > "$SH"; TRIALS=${SMOKE_TRIALS:-2}
  else
    k=0; TRIALS=50
    for suite in libero_spatial libero_object libero_goal libero_10; do for t in $(seq 0 9); do
      if [ $((k % NH)) = "$IDX" ] && ! ls $OUT/$suite/gpu*_task${t}_results.json >/dev/null 2>&1; then echo "$suite,$t" >> "$SH"; fi; k=$((k+1)); done; done
  fi
  [ -s "$SH" ] || { echo "nothing left"; exit 0; }
  CUDA_VISIBLE_DEVICES=${GPUS%%,*} MUJOCO_EGL_DEVICE_ID=${GPUS%%,*} python experiments/libero/eval_libero_batch.py "${COMMON[@]}" "+EVALUATION.tasks_file=$SH" EVALUATION.num_trials=$TRIALS \
    > "$OUT/host${IDX}.log" 2>&1
else
  LP=$LIBERO_PLUS_ROOT
  [ -d "$LP/libero/libero/assets/new_objects" ] || { echo "LIBERO-plus assets missing under $LP" >&2; exit 1; }
  export PYTHONPATH="$LP:$X/src"
  POOL=$OUT/pools/host$IDX.jsonl; rm -f "$POOL.lock"
  python3 -I - "$LP/libero/libero/benchmark/task_classification.json" "$OUT" "$POOL" "$IDX" "$NH" <<'PY'
import json, os, sys
cls, out, pool, idx, nh = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
d = json.load(open(cls))
# benchmark index i <-> task_classification id i+1; libero_10 first
items = [(s, it["id"] - 1, it["name"]) for s in ["libero_10", "libero_spatial", "libero_object", "libero_goal"] for it in d[s]]
n = 0
with open(pool, "w") as f:
    for k, (s, t, name) in enumerate(items):
        if k % nh != idx or os.path.exists(f"{out}/{s}/gpu0_task{t}_results.json"):
            continue
        f.write(json.dumps({"bddl_file": name, "tasks": [[s, t]]}) + "\n"); n += 1
print(f"[libero-plus] host {idx}/{nh}: {n} tasks queued -> {pool}")
PY
  pids=()
  IFS=, read -r -a GL <<< "$GPUS"
  for w in $(seq 0 $((NW-1))); do for g in "${GL[@]}"; do
    WORKER_ID=gpu${g}_w$w CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g python experiments/libero/eval_libero_batch.py "${COMMON[@]}" "+EVALUATION.pool_file=$POOL" \
      EVALUATION.num_trials=1 "+EVALUATION.prompt_source=bddl_language" > "$OUT/gpu${g}_w$w.log" 2>&1 &
    pids+=($!); echo "${pids[@]}" > "$OUT/host$IDX.pids"; sleep 30
  done; done
  echo "${pids[@]}" > "$OUT/host$IDX.pids"
  for p in "${pids[@]}"; do wait "$p"; done
fi
echo "$(date -u +%FT%TZ) host$IDX done ($BENCH)"
