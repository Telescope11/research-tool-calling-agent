# Research Agent Demo Case Pack

This pack contains fixed, reproducible examples for showing the Research Agent pipeline: query -> tool calls -> local paper observations -> evidence-grounded answer.

Current best checkpoint for model-planner demos:

`outputs/dpo-toolcall-hardnegative-smoke5-qwen2_5-7b-lora`

## Eval v2 Snapshot

| Model | Tool Selection | Argument F1 | Format Valid | Plan Completeness |
|---|---:|---:|---:|---:|
| Base_v2 | 0.6550 | 0.0300 | 1.0000 | 0.6825 |
| SFT_hardnegative_v2 | 0.7050 | 0.2300 | 1.0000 | 0.6525 |
| DPO_toolcall_smoke5_v2 | 0.7050 | 0.2450 | 1.0000 | 0.6625 |

## Cases

| Case | Status | Tool Calls | Output |
|---|---|---:|---|
| DPO reproduction plan | ok | 2 | `demo_case_pack/dpo-reproduction-plan.json` |
| Self-RAG method | ok | 2 | `demo_case_pack/self-rag-method.json` |
| ReAct method | ok | 2 | `demo_case_pack/react-method.json` |
| Toolformer method | ok | 2 | `demo_case_pack/toolformer-method.json` |
| RAG experiment settings | ok | 2 | `demo_case_pack/rag-experiments.json` |

## Run

```bash
python3 -m scripts.run_demo_cases \
  --cases data/demo_cases.json \
  --planner heuristic \
  --output-dir outputs/demo_case_pack \
  --summary-md docs/demo_case_pack.md
```

Adapter-backed single-case model planner demo:

```bash
CUDA_VISIBLE_DEVICES=0 python3 -m scripts.run_research_agent \
  --planner model \
  --local-files-only \
  --adapter outputs/dpo-toolcall-hardnegative-smoke5-qwen2_5-7b-lora \
  --query "Generate a reproduction plan for Self-RAG on one A100." \
  --output-json outputs/research_agent_model_self_rag_plan.json
```

## What To Show

Each JSON file contains the query, predicted tool calls, canonicalized paper ids, tool observations, and final evidence-grounded answer. In interviews, use this to explain how the model's tool-call behavior is connected to the local RAG evidence layer.
