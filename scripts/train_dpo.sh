#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0,1
export TOKENIZERS_PARALLELISM=false

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_DIR="${ROOT_DIR}"

MODEL="/root/autodl-tmp/LLaVA-Med2/checkpoints/stage2_multi_sft_warmup_3"
OUT_DIR="${PROJECT_DIR}/checkpoints/stage3_multi_dpo2_unfrozen"
mkdir -p "${OUT_DIR}"

PREF_JSON="${PROJECT_DIR}/data2/US_json3/us_full_pref.json"
IMAGE_ROOT="${PROJECT_DIR}/data2"
PROCESSOR_PATH="${MODEL}"

accelerate launch \
  --num_processes 2 \
  --gpu_ids 0,1 \
  --main_process_port 29611 \
  --mixed_precision bf16 \
  "${PROJECT_DIR}/llava/train/llava_med_dpo_train.py" \
  --pref_json "${PREF_JSON}" \
  --image_root "${IMAGE_ROOT}" \
  --model_name_or_path "${MODEL}" \
  --processor_name_or_path "${PROCESSOR_PATH}" \
  --output_dir "${OUT_DIR}" \
  --image_handling native \
  --expected_num_images 2 \
  --strict_image_count \
  --max_length 2048 \
  --train_batch_size 1 \
  --eval_batch_size 1 \
  --grad_accum 4 \
  --lr 3e-7 \
  --weight_decay 0.0 \
  --epochs 1 \
  --warmup_ratio 0.03 \
  --beta 0.1 \
  --val_ratio 0.05 \
  --split_unit study \
  --seed 42 \
  --bf16 \
  --train_mode lora \
  --freeze_projector false \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --use_pair_weights \
  --pair_filter_mode recommended \
  --max_pairs_per_study 4 \
  --study_sampling_strategy topk \
  --neg_type_priority diagnostic_overreach,polarity_flip,unsupported_visibility,template_overcompletion,image_condition_mismatch,omission \
  --save_every_steps 3000 
  --logging_steps 10 \
  --use_wandb \
  --wandb_project llava-med-dpo \
  --wandb_name stage3_multi_dpo2 \
  --wandb_tags dpo,ultrasound,multi-image \
  --wandb_mode online