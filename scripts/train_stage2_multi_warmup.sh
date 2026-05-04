#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0,1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_DIR="${ROOT_DIR}"

MODEL="/root/autodl-tmp/LLaVA-Med2/checkpoints/Stage2-single-merged"
OUT_DIR="${PROJECT_DIR}/checkpoints/stage2_multi_sft_warmup_lora4"
mkdir -p "${OUT_DIR}"

DATA_CONFIG="${PROJECT_DIR}/data2/train/stage2_multi_sources_warmup.json"


torchrun --nproc_per_node=2 --master_port=29611 \
  "${PROJECT_DIR}/llava/train/train_stage2_multi_sft.py" \
  --model_name_or_path "${MODEL}" \
  --data_config "${DATA_CONFIG}" \
  --output_dir "${OUT_DIR}" \
  --train_mode lora \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --image_handling native \
  --expected_num_images 2 \
  --strict_image_count 0 \
  --max_per_study 3 \
  --qa_type_priority aggregated_vqa \
  --aggregated_vqa_max_samples 3000 \
  --stitch_mode horizontal \
  --pad 8 \
  --max_length 4096 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 2e-4 \
  --num_train_epochs 1 \
  --warmup_ratio 0.03 \
  --logging_steps 10 \
  --save_steps 10000 \
  --dataloader_num_workers 4 \
  --bf16 1 \
  --fp16 0 \
  --gradient_checkpointing 1 \
  --ddp_find_unused_parameters 1 \
  --debug_first_batch 1
