# DPO Tool-call Smoke Results

## Purpose

The DPO round2 smoke test checks whether preference optimization improves the current best SFT checkpoint before launching a full DPO run.

Base SFT checkpoint:

`outputs/sft-hardnegative-qwen2_5-7b-lora`

Initial mixed-data DPO smoke checkpoint:

`outputs/dpo-hardnegative-smoke-qwen2_5-7b-lora`

Tool-call-only DPO checkpoint:

`outputs/dpo-toolcall-hardnegative-smoke5-qwen2_5-7b-lora`

The first smoke run used mixed DPO data and performed worse than SFT. The fixed run uses only tool-call hard-negative preferences, appends a stable `Assistant:` prompt suffix, and sets `completion_prefix` to an empty string so TRL does not see tokenized prompt-prefix mismatches.

## Same-20 Comparison

| Model | Tool Selection Accuracy | Argument F1 | Format Valid | Claim Support Rate | Plan Completeness | Hallucination Flag |
|---|---:|---:|---:|---:|---:|---:|
| SFT_hardnegative_v2_20 | 0.6500 | 0.1750 | 1.0000 | 0.0500 | 0.6375 | 0.0000 |
| DPO_hardnegative_smoke_v2_20 | 0.6000 | 0.1500 | 1.0000 | 0.0500 | 0.5125 | 0.0000 |
| DPO_toolcall_smoke5_v2_20 | 0.6500 | 0.1750 | 1.0000 | 0.0500 | 0.6500 | 0.0000 |

## Full Eval v2 Comparison

| Model | Tool Selection Accuracy | Argument F1 | Format Valid | Claim Support Rate | Plan Completeness | Hallucination Flag |
|---|---:|---:|---:|---:|---:|---:|
| SFT_hardnegative_v2 | 0.7050 | 0.2300 | 1.0000 | 0.0100 | 0.6525 | 0.0000 |
| DPO_toolcall_smoke5_v2 | 0.7050 | 0.2450 | 1.0000 | 0.0100 | 0.6625 | 0.0000 |

## Decision

Do not use the mixed DPO data. It lowers tool selection, argument matching, and plan completeness compared with the current SFT checkpoint.

Use the tool-call-only DPO checkpoint as the current best DPO candidate. It keeps tool selection stable and improves argument matching and plan completeness on full `eval_v2`.

Current best checkpoint:

`outputs/dpo-toolcall-hardnegative-smoke5-qwen2_5-7b-lora`

## Notes

The original DPO smoke run emitted repeated TRL warnings about mismatch between the tokenized prompt and the start of tokenized prompt-plus-completion. The tool-call-only dataset fixes this by moving the separator into the prompt and avoiding an added completion prefix.
