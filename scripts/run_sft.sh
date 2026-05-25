#!/usr/bin/env bash
set -euo pipefail
cd "${RESEARCH_AGENT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON:-python3}"
"${PYTHON_BIN}" -m training.train_sft \
  --config "${1:-configs/qwen2_5_7b_sft_lora.yaml}" \
  ${SFT_TRAIN_LIMIT:+--train-limit "$SFT_TRAIN_LIMIT"} \
  ${SFT_VALID_LIMIT:+--valid-limit "$SFT_VALID_LIMIT"} \
  ${SFT_MAX_STEPS:+--max-steps "$SFT_MAX_STEPS"} \
  ${SFT_OUTPUT_DIR:+--output-dir "$SFT_OUTPUT_DIR"} \
  ${TRAIN_LOCAL_FILES_ONLY:+--local-files-only} \
  ${TRAIN_DRY_RUN:+--dry-run}
