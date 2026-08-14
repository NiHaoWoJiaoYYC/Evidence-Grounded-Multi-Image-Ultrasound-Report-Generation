#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck disable=SC1091
source "${ROOT_DIR}/scripts/common.sh"

TEST_JSONL_PATH="$(resolve_path "${TEST_JSONL:-data2/US_test/us_test_grounded_report.json}")"
PRED_FILE_PATH="$(resolve_path "${PRED_FILE:-outputs/predictions.jsonl}")"
OUT_DIR_PATH="$(resolve_path "${OUT_DIR:-outputs/metrics/report}")"
RUN_NAME="${RUN_NAME:-cameo}"

require_file "${TEST_JSONL_PATH}" "Set TEST_JSONL to the distilled grounded-report test file."
require_file "${PRED_FILE_PATH}" "Set PRED_FILE to a prediction JSONL file."

export HF_HOME="${HF_HOME:-${ROOT_DIR}/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/hub}"
mkdir -p "${OUT_DIR_PATH}" "${HF_HUB_CACHE}"

python "${SCRIPT_DIR}/score_us_en.py" \
  --test_jsonl "${TEST_JSONL_PATH}" \
  --pred_files "${PRED_FILE_PATH}" \
  --names "${RUN_NAME}" \
  --out_dir "${OUT_DIR_PATH}" \
  --device "${EVAL_DEVICE:-cuda}" \
  --sanity_k "${SANITY_K:-3}" \
  --hf_home "${HF_HUB_CACHE}" \
  --bertscore_bs "${BERTSCORE_BATCH_SIZE:-64}"

