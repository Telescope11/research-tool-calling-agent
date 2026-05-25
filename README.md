# Tool-Calling Research Agent for Paper Reading and Experiment Reproduction

面向论文研读与实验复现的 Tool-Calling Research Agent 后训练与评测系统。

This project builds a small but complete post-training pipeline for a research-oriented Tool-Calling Agent. Given a paper-related query, the agent learns to search a local paper store, call evidence extraction tools, generate reproduction plans, and answer with claims grounded in parsed paper evidence.

## Highlights

- **Tool-calling post-training pipeline**: prepares SFT and DPO data for learning paper search, method extraction, experiment extraction, and reproduction planning.
- **Evidence-aware paper corpus**: parses 48 papers from a 50-paper seed list covering RAG, Agent, RLHF, DPO, Toolformer, ReAct, SWE-bench, evaluation, and reasoning.
- **Hard-negative learning loop**: mines real model errors from evaluation predictions and turns them into second-round SFT/DPO data.
- **RAG + Agent architecture**: separates local paper retrieval/evidence extraction from agent planning and answer synthesis.
- **Held-out evaluation set**: uses `eval_v2` with rewritten queries to reduce format memorization and measure tool-call generalization.
- **Reproducible reports**: stores lightweight predictions, evaluation summaries, and demo traces in `outputs/` while excluding raw PDFs and model checkpoints.

## System Overview

```text
user query
  -> ResearchAgent planner
  -> tool calls
       search_paper
       extract_method_sections
       extract_experiment_settings
       generate_reproduction_plan
  -> tool observations from parsed paper evidence
  -> evidence-grounded answer / reproduction plan
```

The training pipeline is:

```text
paper list
  -> PDF parsing
  -> parsed paper evidence
  -> SFT / DPO / Eval data
  -> base model inference
  -> error analysis
  -> hard-negative SFT/DPO data
  -> LoRA SFT
  -> tool-call DPO
  -> eval_v2 comparison
```

## Repository Layout

```text
agent/          ResearchAgent, tool executor, tool schema
tools/          local PaperStore search and evidence access
training/       LoRA SFT and DPO entrypoints
evaluation/     tool-call and plan evaluation metrics
scripts/        data building, inference, evaluation, hard-negative mining
configs/        Qwen2.5-7B LoRA SFT/DPO configs
data/           metadata, parsed papers, SFT/DPO/eval datasets
docs/           design notes, reports, and project summaries
outputs/        lightweight prediction/evaluation/demo reports
tests/          unit tests for data, tools, agent, training entrypoints
```

Raw PDFs and trained model weights are intentionally excluded from git:

```text
data/raw_papers/
outputs/*checkpoint*/
outputs/*adapter_model*.safetensors
```

## Data

The project starts from `data/paper_list.csv` and builds:

```text
data/paper_metadata.jsonl        paper metadata and local ids
data/parsed_papers/*.json        parsed evidence from papers
data/sft/                        first-round SFT data
data/dpo/                        first-round preference data
data/eval/                       first evaluation set
data/sft_hard/                   hard-negative SFT data mined from errors
data/dpo_hard/                   hard-negative DPO data mined from errors
data/sft_round2/                 SFT + hard-negative merged data
data/dpo_round2/                 DPO + hard-negative merged data
data/dpo_toolcall/               final tool-call-focused DPO data
data/eval_v2/                    held-out evaluation set with rewritten queries
```

The final SFT format follows a tool-use conversation:

```text
user
assistant(tool_calls)
tool(observation)
assistant(evidence-grounded answer policy)
```

The final DPO format prefers correct tool calls over real model mistakes:

```json
{
  "prompt": "paper-related tool-call prompt",
  "chosen": "[gold tool calls]",
  "rejected": "[model's wrong tool calls]",
  "rejection_type": "wrong_argument",
  "source_paper_id": "self-rag-2023"
}
```

## Key Results

Evaluation is run on `data/eval_v2/eval.jsonl`.

| Model | Tool Selection Accuracy | Argument F1 | Format Valid Rate | Plan Completeness |
| --- | ---: | ---: | ---: | ---: |
| Base Qwen2.5-7B-Instruct | 0.6550 | 0.0300 | 1.0000 | 0.6825 |
| SFT hard-negative LoRA | 0.7050 | 0.2300 | 1.0000 | 0.6525 |
| DPO tool-call LoRA | 0.7050 | 0.2450 | 1.0000 | 0.6625 |

Compared with the base model:

- Tool Selection Accuracy improves from **65.50% to 70.50%**: +5.00 percentage points.
- Argument F1 improves from **3.00% to 24.50%**: +21.50 percentage points.
- Format Valid Rate stays at **100%**.
- Plan Completeness slightly decreases from **68.25% to 66.25%**, showing a remaining trade-off between stricter tool-call optimization and broader plan coverage.

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run tests:

```bash
python3 -m unittest discover -s tests
```

Build all generated data:

```bash
bash scripts/build_all_data.sh
python3 -m scripts.build_eval_v2
python3 -m scripts.build_round2_data
python3 -m scripts.build_dpo_toolcall_data
```

Run heuristic agent demo:

```bash
python3 -m scripts.run_research_agent \
  --planner heuristic \
  --query "How does Self-RAG decide when to retrieve?"
```

Run demo case pack:

```bash
python3 -m scripts.run_demo_cases \
  --cases data/demo_cases.json \
  --planner heuristic \
  --output-dir outputs/demo_case_pack \
  --summary-md docs/demo_case_pack.md
```

## Training

Default model:

```text
Qwen/Qwen2.5-7B-Instruct
```

Recommended server layout:

```text
project: /work/chenyi/research-agent-training
cache:   /datacache/chenyi/huggingface
GPU:     NVIDIA A100
```

SFT:

```bash
CUDA_VISIBLE_DEVICES=0 TRAIN_LOCAL_FILES_ONLY=1 bash scripts/run_sft.sh
```

DPO:

```bash
CUDA_VISIBLE_DEVICES=0 TRAIN_LOCAL_FILES_ONLY=1 bash scripts/run_dpo.sh
```

## Evaluation

Run inference first, then evaluate:

```bash
CUDA_VISIBLE_DEVICES=0 BASE_LOCAL_FILES_ONLY=1 \
  bash scripts/run_base_inference.sh \
  data/eval_v2/eval.jsonl \
  outputs/predictions/base_v2_outputs.jsonl

EVAL_FILE=data/eval_v2/eval.jsonl \
  bash scripts/run_eval.sh \
  outputs/predictions/base_v2_outputs.jsonl \
  outputs/eval/base_v2_report.json \
  outputs/eval/base_v2_summary.md
```

Oracle check:

```bash
python3 -m scripts.make_oracle_predictions \
  --eval data/eval_v2/eval.jsonl \
  --output outputs/predictions/oracle_outputs.jsonl
```

## Important Files

```text
tools/paper_store.py                       local paper search and evidence retrieval
agent/tool_executor.py                     tool execution layer
agent/research_agent.py                    planning, tool execution, answer synthesis
scripts/run_base_inference.py              model tool-call inference
evaluation/metrics.py                      evaluation metrics
scripts/analyze_prediction_errors.py       error mining
scripts/build_hard_negative_data.py        hard-negative SFT/DPO construction
scripts/build_dpo_toolcall_data.py         final tool-call DPO data builder
training/train_sft.py                      LoRA SFT training
training/train_dpo.py                      LoRA DPO training
```

## Notes

This repository is prepared as a GitHub-friendly research project. It includes code, configs, metadata, generated training/evaluation JSONL files, and lightweight reports. It does not include raw paper PDFs, Hugging Face model cache, Python dependency cache, or large LoRA checkpoint files.
