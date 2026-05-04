#!/usr/bin/env bash
set -euo pipefail

export HF_HOME=/root/autodl-tmp/LLaVA-Med/checkpoints
export HF_HUB_CACHE=$HF_HOME/hub
export TRANSFORMERS_CACHE=$HF_HOME/hub

python score_us_en.py \
  --test_jsonl /root/autodl-tmp/LLaVA-Med2/data2/US_test/us_test_vqa.json \
  --pred_files \
	/root/autodl-tmp/LLaVA-Med2/llava/eval2/preds_multi_merged3/preds_merged.jsonl \
  --names  stage2_multiwarm \
  --out_dir /root/autodl-tmp/LLaVA-Med2/llava/eval2/metrics_us_en \
  --device cuda \
  --sanity_k 3 \
  --hf_home /root/autodl-tmp/LLaVA-Med/checkpoints/hub \
  --bertscore_bs 64