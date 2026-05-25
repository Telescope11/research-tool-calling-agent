#!/usr/bin/env bash
set -euo pipefail
cd "${RESEARCH_AGENT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON:-python3}"
"${PYTHON_BIN}" -m training.train_dpo \
  --config "${1:-configs/qwen2_5_7b_dpo_lora.yaml}" \
  ${DPO_MODEL_NAME_OR_PATH:+--model-name-or-path "$DPO_MODEL_NAME_OR_PATH"} \
  ${DPO_TRAIN_LIMIT:+--train-limit "$DPO_TRAIN_LIMIT"} \
  ${DPO_VALID_LIMIT:+--valid-limit "$DPO_VALID_LIMIT"} \
  ${DPO_MAX_STEPS:+--max-steps "$DPO_MAX_STEPS"} \
  ${DPO_OUTPUT_DIR:+--output-dir "$DPO_OUTPUT_DIR"} \
  ${TRAIN_LOCAL_FILES_ONLY:+--local-files-only} \
  ${TRAIN_DRY_RUN:+--dry-run}
