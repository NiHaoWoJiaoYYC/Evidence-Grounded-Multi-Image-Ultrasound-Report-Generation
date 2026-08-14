#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

MODEL="$(resolve_model_ref "${BASE_MODEL:-chaoyinshe/llava-med-v1.5-mistral-7b-hf}")"
DATA_CONFIG="$(resolve_path "${STAGE1_DATA_CONFIG:-configs/data/stage1_sources.json}")"
OUT_DIR="$(resolve_path "${STAGE1_OUT_DIR:-checkpoints/stage1_align_ultrasound}")"

require_file "${DATA_CONFIG}" "Copy configs/data/stage1_sources.example.json and edit its paths."
mkdir -p "${OUT_DIR}"
cd "${CAMEO_ROOT}"

torchrun --nproc_per_node="${NPROC_PER_NODE}" --master_port="${MASTER_PORT}" \
  llava/train/train_stage1_align.py \
  --model_name_or_path "${MODEL}" \
  --data_config "${DATA_CONFIG}" \
  --output_dir "${OUT_DIR}" \
  --bf16 1 \
  --tf32 1 \
  --gradient_checkpointing 1 \
  --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE:-1}" \
  --gradient_accumulation_steps "${GRAD_ACCUM:-16}" \
  --learning_rate "${LEARNING_RATE:-1e-3}" \
  --weight_decay "${WEIGHT_DECAY:-0.0}" \
  --num_train_epochs "${NUM_EPOCHS:-1}" \
  --warmup_ratio "${WARMUP_RATIO:-0.03}" \
  --max_length "${MAX_LENGTH:-2048}" \
  --single_image_strategy stitch \
  --stitch_mode horizontal \
  --pad 8 \
  --logging_steps "${LOGGING_STEPS:-10}" \
  --save_steps "${SAVE_STEPS:-500}" \
  --save_total_limit "${SAVE_TOTAL_LIMIT:-2}" \
  --dataloader_num_workers "${DATALOADER_WORKERS:-4}" \
  --ddp_find_unused_parameters 0

