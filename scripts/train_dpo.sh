#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

MODEL="$(resolve_model_ref "${STAGE2_MULTI_MODEL:-checkpoints/stage2_multi_sft_merged}")"
OUT_DIR="$(resolve_path "${STAGE3_OUT_DIR:-checkpoints/stage3_multi_dpo}")"
PREF_JSON_PATH="$(resolve_path "${PREF_JSON:-data2/US_json3/us_full_pref.json}")"
IMAGE_ROOT_PATH="$(resolve_path "${IMAGE_ROOT:-data2}")"

require_file "${PREF_JSON_PATH}" "Run evidence distillation or update PREF_JSON in .env."
mkdir -p "${OUT_DIR}"
cd "${CAMEO_ROOT}"

WANDB_ARGS=()
if [[ "${USE_WANDB:-0}" == "1" ]]; then
  WANDB_ARGS+=(
    --use_wandb
    --wandb_project "${WANDB_PROJECT:-cameo-bmvc2026}"
    --wandb_name "${WANDB_NAME:-stage3_multi_dpo}"
    --wandb_tags dpo,ultrasound,multi-image
    --wandb_mode "${WANDB_MODE:-offline}"
  )
fi

accelerate launch \
  --num_processes "${NPROC_PER_NODE}" \
  --main_process_port "${MASTER_PORT}" \
  --mixed_precision "${MIXED_PRECISION}" \
  llava/train/llava_med_dpo_train.py \
  --pref_json "${PREF_JSON_PATH}" \
  --image_root "${IMAGE_ROOT_PATH}" \
  --model_name_or_path "${MODEL}" \
  --processor_name_or_path "${MODEL}" \
  --output_dir "${OUT_DIR}" \
  --image_handling native \
  --expected_num_images 2 \
  --strict_image_count \
  --max_length "${MAX_LENGTH:-2048}" \
  --train_batch_size "${PER_DEVICE_BATCH_SIZE:-1}" \
  --eval_batch_size "${EVAL_BATCH_SIZE:-1}" \
  --grad_accum "${GRAD_ACCUM:-4}" \
  --lr "${LEARNING_RATE:-3e-7}" \
  --weight_decay "${WEIGHT_DECAY:-0.0}" \
  --epochs "${NUM_EPOCHS:-1}" \
  --warmup_ratio "${WARMUP_RATIO:-0.03}" \
  --beta "${DPO_BETA:-0.1}" \
  --val_ratio "${VAL_RATIO:-0.05}" \
  --split_unit study \
  --seed "${SEED:-42}" \
  --bf16 \
  --train_mode lora \
  --freeze_projector false \
  --lora_r "${LORA_R:-16}" \
  --lora_alpha "${LORA_ALPHA:-32}" \
  --lora_dropout "${LORA_DROPOUT:-0.05}" \
  --use_pair_weights \
  --pair_filter_mode recommended \
  --max_pairs_per_study "${MAX_PAIRS_PER_STUDY:-4}" \
  --study_sampling_strategy topk \
  --neg_type_priority diagnostic_overreach,polarity_flip,unsupported_visibility,template_overcompletion,image_condition_mismatch,omission \
  --save_every_steps "${SAVE_STEPS:-3000}" \
  --logging_steps "${LOGGING_STEPS:-10}" \
  "${WANDB_ARGS[@]}"

