#!/usr/bin/env bash
# Stage-2 training launcher for 4DTac (and its flex-pi baselines).
#
#   TASK_CONFIG=univtac_4dtac  bash scripts/train.sh     # flex-pi + 4DTac on UniVTAC
#   TASK_CONFIG=univtac_flexpi bash scripts/train.sh     # flex-pi baseline on UniVTAC
#   TASK_CONFIG=libero_4dtac   bash scripts/train.sh     # flex-pi + 4DTac on LIBERO
#   TASK_CONFIG=twin_4dtac     bash scripts/train.sh     # flex-pi + 4DTac on the UR5 digital twin
#   TASK_CONFIG=twin_flexpi    bash scripts/train.sh     # flex-pi baseline on the UR5 digital twin
#
# Run from flexpi/. Every run warm-starts from the released flex-pi LIBERO checkpoint
# (PRETRAINED_CKPT). Extra Hydra overrides can be appended, e.g. `wandb.enabled=true`.
# The paper used 1 node x 8 H200 GPUs (micro-batch x accumulation x 8 = 384).
set -euo pipefail
cd "$(dirname "$0")/.."

TASK_CONFIG="${TASK_CONFIG:?set TASK_CONFIG to univtac_4dtac | univtac_flexpi | libero_4dtac | twin_4dtac | twin_flexpi}"
PRETRAINED_CKPT="${PRETRAINED_CKPT:-./checkpoints/flexpi-libero/checkpoints/weights/step_010860.pt}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
NUM_MACHINES="${NNODES:-1}"
MACHINE_RANK="${NODE_RANK:-0}"
MAIN_PROCESS_IP="${MASTER_ADDR:-127.0.0.1}"
MAIN_PROCESS_PORT="${MASTER_PORT:-29501}"
RUN_ID="${RUN_ID:-$(date +%Y-%m-%d_%H-%M-%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-./runs/${TASK_CONFIG}/${RUN_ID}}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

ARGS=("task=${TASK_CONFIG}" "output_dir=${OUTPUT_DIR}" "seed=${SEED:-42}")
if [[ -n "${RESUME:-}" ]]; then
  ARGS+=("resume=${RESUME}")
else
  [[ -e "${PRETRAINED_CKPT}" ]] || { echo "PRETRAINED_CKPT not found: ${PRETRAINED_CKPT}" >&2; exit 1; }
  ARGS+=("pretrained_ckpt=${PRETRAINED_CKPT}" "pretrained_ckpt_strict_shape=false")
fi

echo "[train] task=${TASK_CONFIG} output=${OUTPUT_DIR} gpus=$((NPROC_PER_NODE * NUM_MACHINES))"
accelerate launch \
  --config_file "${ACCELERATE_CONFIG:-scripts/accelerate_configs/accelerate_zero1_ds.yaml}" \
  --num_machines "${NUM_MACHINES}" --machine_rank "${MACHINE_RANK}" \
  --main_process_ip "${MAIN_PROCESS_IP}" --main_process_port "${MAIN_PROCESS_PORT}" \
  --num_processes "$((NPROC_PER_NODE * NUM_MACHINES))" \
  --rdzv_backend static --deepspeed_multinode_launcher standard \
  scripts/train.py "${ARGS[@]}" "$@"
