#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

MODEL="$(resolve_model_ref "${STAGE2_SFT_MODEL:-checkpoints/stage2_sft_merged}")"
DATA_CONFIG="$(resolve_path "${STAGE2_WARMUP_DATA_CONFIG:-configs/data/stage2_multi_warmup_sources.json}")"
OUT_DIR="$(resolve_path "${STAGE2_WARMUP_OUT_DIR:-checkpoints/stage2_multi_warmup_lora}")"

require_file "${DATA_CONFIG}" "Copy the stage2_multi_warmup_sources example and edit its paths."
mkdir -p "${OUT_DIR}"
cd "${CAMEO_ROOT}"

torchrun --nproc_per_node="${NPROC_PER_NODE}" --master_port="${MASTER_PORT}" \
  llava/train/train_stage2_multi_sft.py \
  --model_name_or_path "${MODEL}" \
  --data_config "${DATA_CONFIG}" \
  --output_dir "${OUT_DIR}" \
  --train_mode lora \
  --lora_r "${LORA_R:-16}" \
  --lora_alpha "${LORA_ALPHA:-32}" \
  --lora_dropout "${LORA_DROPOUT:-0.05}" \
  --image_handling native \
  --expected_num_images 2 \
  --strict_image_count 0 \
  --max_per_study "${MAX_PER_STUDY:-3}" \
  --qa_type_priority aggregated_vqa \
  --aggregated_vqa_max_samples "${AGGREGATED_VQA_MAX_SAMPLES:-3000}" \
  --stitch_mode horizontal \
  --pad 8 \
  --max_length "${MAX_LENGTH:-4096}" \
  --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE:-1}" \
  --gradient_accumulation_steps "${GRAD_ACCUM:-8}" \
  --learning_rate "${LEARNING_RATE:-2e-4}" \
  --num_train_epochs "${NUM_EPOCHS:-1}" \
  --warmup_ratio "${WARMUP_RATIO:-0.03}" \
  --logging_steps "${LOGGING_STEPS:-10}" \
  --save_steps "${SAVE_STEPS:-10000}" \
  --dataloader_num_workers "${DATALOADER_WORKERS:-4}" \
  --bf16 1 \
  --fp16 0 \
  --gradient_checkpointing 1 \
  --ddp_find_unused_parameters 1 \
  --debug_first_batch "${DEBUG_FIRST_BATCH:-1}"

