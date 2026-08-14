#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck disable=SC1091
source "${ROOT_DIR}/scripts/common.sh"

require_env DASHSCOPE_API_KEY

PRED_JSON_PATH="$(resolve_path "${PRED_JSON:-outputs/predictions.jsonl}")"
TEMPLATE_JSON_PATH="$(resolve_path "${TEMPLATE_JSON:-data2/US_test/us_test_meta.jsonl}")"
IMAGE_ROOT_PATH="$(resolve_path "${IMAGE_ROOT:-data2}")"
OUT_DIR_PATH="$(resolve_path "${OUT_DIR:-outputs/clinical_eval/cameo}")"

require_file "${PRED_JSON_PATH}" "Set PRED_JSON to the generated-report JSON/JSONL file."
require_file "${TEMPLATE_JSON_PATH}" "Set TEMPLATE_JSON to the trusted-evidence metadata file."
mkdir -p "${OUT_DIR_PATH}"

IMAGE_ARGS=()
if [[ "${SEND_IMAGES:-0}" == "1" ]]; then
  IMAGE_ARGS+=(--send_images)
fi

python "${SCRIPT_DIR}/clinical_eval_api.py" \
  --pred_json "${PRED_JSON_PATH}" \
  --template_json "${TEMPLATE_JSON_PATH}" \
  --image_root "${IMAGE_ROOT_PATH}" \
  --out_eval_jsonl "${OUT_DIR_PATH}/eval_detail.jsonl" \
  --out_eval_json "${OUT_DIR_PATH}/eval_detail.json" \
  --out_summary_json "${OUT_DIR_PATH}/eval_summary.json" \
  --base_url "${OPENAI_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}" \
  --model "${JUDGE_MODEL:-qwen3.6-plus}" \
  --workers "${JUDGE_WORKERS:-24}" \
  --limit "${EVAL_LIMIT:-0}" \
  --sleep "${API_SLEEP:-0.0}" \
  "${IMAGE_ARGS[@]}"

