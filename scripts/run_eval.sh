#!/usr/bin/env bash
set -euo pipefail
cd "${RESEARCH_AGENT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON:-python3}"
"${PYTHON_BIN}" -m evaluation.report \
  --predictions "${1:-outputs/predictions/base_outputs.jsonl}" \
  --eval "${EVAL_FILE:-data/eval/eval.jsonl}" \
  --output-json "${2:-outputs/eval/report.json}" \
  --output-md "${3:-outputs/eval/summary.md}"
