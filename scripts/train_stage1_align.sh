#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0,1
export TOKENIZERS_PARALLELISM=false

PROJECT_DIR="/root/autodl-tmp/LLaVA-Med2"
MODEL="chaoyinshe/llava-med-v1.5-mistral-7b-hf"
DATA_CONFIG="${PROJECT_DIR}/data2/train/stage1_sources.json"
OUT_DIR="${PROJECT_DIR}/checkpoints/stage1_align_ultrasound"

mkdir -p "${OUT_DIR}"

cd "${PROJECT_DIR}"

torchrun --nproc_per_node=2 llava/train/train_stage1_align.py \
  --model_name_or_path "${MODEL}" \
  --data_config "${DATA_CONFIG}" \
  --output_dir "${OUT_DIR}" \
  --bf16 1 \
  --tf32 1 \
  --gradient_checkpointing 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 1e-3 \
  --weight_decay 0.0 \
  --num_train_epochs 1 \
  --warmup_ratio 0.03 \
  --max_length 2048 \
  --single_image_strategy stitch \
  --stitch_mode horizontal \
  --pad 8 \
  --logging_steps 10 \
  --save_steps 500 \
  --save_total_limit 2 \
  --dataloader_num_workers 4 \
  --ddp_find_unused_parameters 0
