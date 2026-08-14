#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

MODEL="$(resolve_model_ref "${STAGE1_MODEL:-checkpoints/stage1_align_ultrasound}")"
DATA_CONFIG="$(resolve_path "${STAGE2_DATA_CONFIG:-configs/data/stage2_sources.json}")"
OUT_DIR="$(resolve_path "${STAGE2_SFT_OUT_DIR:-checkpoints/stage2_sft_ultrasound_lora}")"

require_file "${DATA_CONFIG}" "Copy configs/data/stage2_sources.example.json and edit its paths."
mkdir -p "${OUT_DIR}"
cd "${CAMEO_ROOT}"

torchrun --nproc_per_node="${NPROC_PER_NODE}" --master_port="${MASTER_PORT}" \
  llava/train/train_stage2_sft.py \
  --model_name_or_path "${MODEL}" \
  --data_config "${DATA_CONFIG}" \
  --output_dir "${OUT_DIR}" \
  --train_mode lora \
  --lora_r "${LORA_R:-16}" \
  --lora_alpha "${LORA_ALPHA:-32}" \
  --lora_dropout "${LORA_DROPOUT:-0.05}" \
  --single_image_strategy stitch \
  --stitch_mode horizontal \
  --pad 8 \
  --max_length "${MAX_LENGTH:-2048}" \
  --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE:-1}" \
  --gradient_accumulation_steps "${GRAD_ACCUM:-8}" \
  --learning_rate "${LEARNING_RATE:-2e-4}" \
  --num_train_epochs "${NUM_EPOCHS:-1}" \
  --warmup_ratio "${WARMUP_RATIO:-0.03}" \
  --logging_steps "${LOGGING_STEPS:-10}" \
  --save_steps "${SAVE_STEPS:-500}" \
  --dataloader_num_workers "${DATALOADER_WORKERS:-4}" \
  --bf16 1 \
  --fp16 0 \
  --gradient_checkpointing 1 \
  --ddp_find_unused_parameters 1

