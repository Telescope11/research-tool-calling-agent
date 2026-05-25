#!/usr/bin/env bash
set -euo pipefail
cd "${RESEARCH_AGENT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON:-python3}"
"${PYTHON_BIN}" -m scripts.run_base_inference \
  --eval "${1:-data/eval/eval.jsonl}" \
  --output "${2:-outputs/predictions/base_outputs.jsonl}" \
  --model "${BASE_MODEL:-Qwen/Qwen2.5-7B-Instruct}" \
  ${BASE_ADAPTER:+--adapter "$BASE_ADAPTER"} \
  ${BASE_LOCAL_FILES_ONLY:+--local-files-only} \
  ${BASE_LIMIT:+--limit "$BASE_LIMIT"}
