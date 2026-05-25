# Baseline Environment

The server has 8 x NVIDIA A100 40GB GPUs, but the system Python currently does not provide `torch`, `transformers`, `accelerate`, `pip`, `conda`, or `venv`.

Use a project-local user base if installing inference dependencies:

```bash
cd /work/chenyi/research-agent-training
source scripts/env.sh
export PYTHONUSERBASE=/work/chenyi/research-agent-training/.pyuser
export PATH="$PYTHONUSERBASE/bin:$PATH"
export PIP_CACHE_DIR=/datacache/chenyi/pip
```

After `pip` is available, install inference dependencies into the project-local user base:

```bash
python3 -m pip install --user --break-system-packages torch transformers accelerate
```

Then check:

```bash
python3 -m scripts.run_base_inference --check-only
```

Prefetch the base model into `/datacache/chenyi/huggingface` before inference. If direct Hugging Face access is blocked, use the mirror endpoint:

```bash
HF_ENDPOINT=https://hf-mirror.com python3 -m scripts.prefetch_base_model \
  --model Qwen/Qwen2.5-7B-Instruct \
  --output outputs/model_prefetch_status.json
```

Run a smoke baseline before the full eval:

```bash
CUDA_VISIBLE_DEVICES=0 BASE_LIMIT=20 BASE_LOCAL_FILES_ONLY=1 \
  bash scripts/run_base_inference.sh data/eval/eval.jsonl outputs/predictions/base_smoke_outputs.jsonl
bash scripts/run_eval.sh outputs/predictions/base_smoke_outputs.jsonl outputs/eval/base_smoke_report.json outputs/eval/base_smoke_summary.md
```

Full baseline:

```bash
CUDA_VISIBLE_DEVICES=0 BASE_LOCAL_FILES_ONLY=1 \
  bash scripts/run_base_inference.sh data/eval/eval.jsonl outputs/predictions/base_outputs.jsonl
bash scripts/run_eval.sh outputs/predictions/base_outputs.jsonl outputs/eval/base_report.json outputs/eval/base_summary.md
```

Current full baseline on 100 eval examples:

```text
Tool Selection Accuracy: 0.7150
Argument F1: 0.1650
Format Valid Rate: 1.0000
Plan Completeness: 0.6975
```
