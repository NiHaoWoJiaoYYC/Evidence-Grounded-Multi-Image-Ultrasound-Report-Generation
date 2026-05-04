#!/usr/bin/env bash
set -euo pipefail

export DASHSCOPE_API_KEY="sk-069c217b1a074265bce5059034edd856"
if [[ -z "${DASHSCOPE_API_KEY}" ]]; then
  echo "ERROR: DASHSCOPE_API_KEY is not set." >&2
  exit 2
fi

PRED_JSON="/root/autodl-tmp/LLaVA-Med2/llava/eval2/baseline/preds_merged.jsonl"
TEMPLATE_JSON="/root/autodl-tmp/LLaVA-Med2/data2/US_test/us_test_meta.jsonl"
IMAGE_ROOT="/root/autodl-tmp/LLaVA-Med2/data2"
MODEL="qwen3.6-plus"
BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"

OUT_DIR="/root/autodl-tmp/LLaVA-Med2/llava/eval2/llm/baseline"
mkdir -p "${OUT_DIR}"

python clinical_eval_api.py \
  --pred_json "${PRED_JSON}" \
  --template_json "${TEMPLATE_JSON}" \
  --image_root "${IMAGE_ROOT}" \
  --out_eval_jsonl "${OUT_DIR}/eval_detail.jsonl" \
  --out_eval_json "${OUT_DIR}/eval_detail.json" \
  --out_summary_json "${OUT_DIR}/eval_summary.json" \
  --base_url "${BASE_URL}" \
  --model "${MODEL}" \
  --workers 24 \
  --limit 0 \
  --sleep 0.0

# If you want the judge to also see images, append: --send_images
