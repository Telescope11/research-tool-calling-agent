# Eval v2 Held-out Query Results

## Purpose

`eval_v2` rewrites the original evaluation prompts into held-out query forms while keeping the same source papers and gold tool-call targets. The goal is to check whether the tool-call SFT improvement transfers beyond the original phrasing.

This split is used only for evaluation. Hard-negative data is mined from the original evaluation predictions, so `eval_v2` remains the safer reference for measuring the next round.

## Current Results

| Model | Tool Selection Accuracy | Argument F1 | Format Valid | Claim Support Rate | Plan Completeness | Hallucination Flag |
|---|---:|---:|---:|---:|---:|---:|
| Base_v2 | 0.6550 | 0.0300 | 1.0000 | 0.0100 | 0.6825 | 0.0000 |
| SFT_toolcall_v2 | 0.6600 | 0.0900 | 1.0000 | 0.0100 | 0.6675 | 0.0000 |
| SFT_hardnegative_v2 | 0.7050 | 0.2300 | 1.0000 | 0.0100 | 0.6525 | 0.0000 |
| DPO_toolcall_smoke5_v2 | 0.7050 | 0.2450 | 1.0000 | 0.0100 | 0.6625 | 0.0000 |

## Interpretation

The first tool-call SFT improved argument quality on held-out query wording, especially paper/tool arguments, but its tool-selection gain was small. The second hard-negative SFT improves both tool selection and argument F1 on `eval_v2`, which suggests the mined errors are useful and do not merely overfit the original evaluation wording.

Remaining weak points are:

- missing or extra tools
- wrong tool order in reproduction-plan tasks
- wrong `paper_id` grounding
- distinguishing method, experiment, and reproduction-plan tasks

The current result supports using `outputs/dpo-toolcall-hardnegative-smoke5-qwen2_5-7b-lora` as the best checkpoint for tool-call evaluation. It improves argument F1 and plan completeness over the hard-negative SFT checkpoint without reducing tool-selection accuracy.

## Files

- Eval data: `data/eval_v2/eval.jsonl`
- Base predictions: `outputs/predictions/base_v2_outputs.jsonl`
- SFT predictions: `outputs/predictions/sft_toolcall_v2_outputs.jsonl`
- Base report: `outputs/eval/base_v2_report.json`
- SFT report: `outputs/eval/sft_toolcall_v2_report.json`
- Hard-negative SFT predictions: `outputs/predictions/sft_hardnegative_v2_outputs.jsonl`
- Hard-negative SFT report: `outputs/eval/sft_hardnegative_v2_report.json`
- Hard-negative SFT adapter: `outputs/sft-hardnegative-qwen2_5-7b-lora`
- Tool-call DPO predictions: `outputs/predictions/dpo_toolcall_hardnegative_smoke5_v2_outputs.jsonl`
- Tool-call DPO report: `outputs/eval/dpo_toolcall_hardnegative_smoke5_v2_report.json`
- Tool-call DPO adapter: `outputs/dpo-toolcall-hardnegative-smoke5-qwen2_5-7b-lora`
- Comparison: `outputs/eval/eval_v2_comparison.md`
