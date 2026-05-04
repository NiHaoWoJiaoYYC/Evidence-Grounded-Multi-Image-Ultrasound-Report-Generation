#!/usr/bin/env bash
set -euo pipefail

export DASHSCOPE_API_KEY="sk-069c217b1a074265bce5059034edd856"

python ultrasound_distill_full.py \
  --in_json /root/autodl-tmp/LLaVA-Med2/data2/US_json3/US_train1.json \
  --image_root /root/autodl-tmp/LLaVA-Med2/data2 \
  --out_meta_jsonl /root/autodl-tmp/LLaVA-Med2/data2/US_json3/us_full_meta.jsonl \
  --out_agg_json /root/autodl-tmp/LLaVA-Med2/data2/US_json3/us_full_agg.json \
  --out_sft_json /root/autodl-tmp/LLaVA-Med2/data2/US_json3/us_full_sft.json \
  --out_pref_json /root/autodl-tmp/LLaVA-Med2/data2/US_json3/us_full_pref.json \
  --out_reward_json /root/autodl-tmp/LLaVA-Med2/data2/US_json3/us_full_reward.json \
  --base_url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --model qwen3.6-plus \
  --min_coverage 0 \
  --min_qa_conf 0 \
  --pref_prompt "Describe only the findings supported by the provided ultrasound images in concise ultrasound-report style." \
  --workers 32