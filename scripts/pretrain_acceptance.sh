#!/usr/bin/env bash
set -euo pipefail
cd "${RESEARCH_AGENT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON:-python3}"

"${PYTHON_BIN}" -m unittest discover -s tests
bash scripts/build_all_data.sh
"${PYTHON_BIN}" -m scripts.summarize_data --output outputs/data_summary.json
"${PYTHON_BIN}" -m scripts.audit_evidence --parsed-dir data/parsed_papers --output outputs/evidence/bad_evidence_report.jsonl
"${PYTHON_BIN}" -m scripts.make_oracle_predictions --eval data/eval/eval.jsonl --output outputs/predictions/oracle_outputs.jsonl
bash scripts/run_eval.sh outputs/predictions/oracle_outputs.jsonl outputs/eval/oracle_report.json outputs/eval/oracle_summary.md
"${PYTHON_BIN}" -m scripts.freeze_data_manifest --output outputs/data_manifest.json

set +e
"${PYTHON_BIN}" -m scripts.run_base_inference --check-only > outputs/base_dependency_check.json 2> outputs/base_dependency_check.err
BASE_CHECK=$?
set -e
if [ "${BASE_CHECK}" -eq 0 ]; then
  echo "Base inference dependencies are available."
else
  echo "Base inference dependencies are missing. See outputs/base_dependency_check.err"
fi

set +e
"${PYTHON_BIN}" -m scripts.pretrain_readiness \
  --summary-json outputs/data_summary.json \
  --bad-evidence-report outputs/evidence/bad_evidence_report.jsonl \
  --base-report outputs/eval/base_report.json \
  --output outputs/pretrain_readiness.json
READINESS=$?
set -e
exit "${READINESS}"
