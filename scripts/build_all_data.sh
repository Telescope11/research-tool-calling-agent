#!/usr/bin/env bash
set -euo pipefail
cd "${RESEARCH_AGENT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON:-python3}"
"${PYTHON_BIN}" -m scripts.bootstrap_from_paper_list --paper-list data/paper_list.csv --metadata-output data/paper_metadata.jsonl
"${PYTHON_BIN}" -m scripts.build_sft_data --metadata data/paper_metadata.jsonl --parsed-dir data/parsed_papers --output-dir data/sft
"${PYTHON_BIN}" -m scripts.validate_sft_data data/sft/train.jsonl
"${PYTHON_BIN}" -m scripts.validate_sft_data data/sft/valid.jsonl
"${PYTHON_BIN}" -m scripts.build_dpo_data --metadata data/paper_metadata.jsonl --parsed-dir data/parsed_papers --output-dir data/dpo
"${PYTHON_BIN}" -m scripts.build_eval_data --metadata data/paper_metadata.jsonl --parsed-dir data/parsed_papers --output data/eval/eval.jsonl
