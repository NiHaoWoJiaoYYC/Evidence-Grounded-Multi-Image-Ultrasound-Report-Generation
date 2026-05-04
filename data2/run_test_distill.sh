#!/usr/bin/env bash
set -euo pipefail

export DASHSCOPE_API_KEY="sk-069c217b1a074265bce5059034edd856"

python ultrasound_test_distill.py \
  --in_json /root/autodl-tmp/LLaVA-Med2/data2/US_json/US_test.json \
  --image_root /root/autodl-tmp/LLaVA-Med2/data2 \
  --out_meta_jsonl /root/autodl-tmp/LLaVA-Med2/data2/US_test/us_test_meta.jsonl \
  --out_test_vqa_json /root/autodl-tmp/LLaVA-Med2/data2/US_test/us_test_vqa.json \
  --out_grounded_report_json /root/autodl-tmp/LLaVA-Med2/data2/US_test/us_test_grounded_report.json \
  --base_url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --model qwen3.6-plus \
  --report_prompt "Please write a concise ultrasound findings statement using only the findings supported by the provided images." \
  --workers 36
