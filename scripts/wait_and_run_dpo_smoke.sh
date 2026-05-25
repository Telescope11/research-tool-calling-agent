#!/usr/bin/env bash
set -euo pipefail

cd "${RESEARCH_AGENT_ROOT:-$(pwd)}"

MAX_ATTEMPTS="${MAX_ATTEMPTS:-30}"
SLEEP_SECONDS="${SLEEP_SECONDS:-120}"
MAX_USED_MB="${MAX_USED_MB:-1000}"
MAX_UTIL="${MAX_UTIL:-5}"
OUTPUT_DIR="${DPO_OUTPUT_DIR:-outputs/dpo-hardnegative-smoke-qwen2_5-7b-lora}"
CONFIG="${1:-configs/qwen2_5_7b_dpo_round2_lora.yaml}"

pick_free_gpu() {
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
    python3 -c 'import sys
for line in sys.stdin:
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 3:
        continue
    idx, used, util = int(parts[0]), int(parts[1]), int(parts[2])
    if used < int(sys.argv[1]) and util < int(sys.argv[2]):
        print(idx)
        break
' "$MAX_USED_MB" "$MAX_UTIL"
}

for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
  gpu="$(pick_free_gpu)"
  if [[ -n "$gpu" ]]; then
    echo "USING_GPU=$gpu"
    source scripts/env.sh
    CUDA_VISIBLE_DEVICES="$gpu" \
      TRAIN_LOCAL_FILES_ONLY=1 \
      DPO_MAX_STEPS="${DPO_MAX_STEPS:-10}" \
      DPO_OUTPUT_DIR="$OUTPUT_DIR" \
      bash scripts/run_dpo.sh "$CONFIG"
    exit 0
  fi
  echo "WAITING_FOR_FREE_GPU_ATTEMPT=$attempt"
  sleep "$SLEEP_SECONDS"
done

echo "NO_FREE_GPU"
exit 75
