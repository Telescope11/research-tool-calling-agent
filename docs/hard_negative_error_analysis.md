# Hard-negative Error Analysis

## Purpose

This analysis compares base predictions against the optimized tool-call SFT predictions and extracts model-observed errors as hard negatives.

The generated hard-negative files are:

```text
data/sft_hard/train.jsonl
data/dpo_hard/train.jsonl
```

## Important Evaluation Boundary

These hard negatives are derived from the current eval set predictions. They should not be mixed into training data and then evaluated on the same `data/eval/eval.jsonl` as if it were a clean held-out benchmark.

Safe next options:

```text
1. Use hard negatives for diagnosis only.
2. Train with hard negatives, but create a new eval_v2 before reporting metrics.
3. Split the current eval into error-mining and held-out subsets before doing another measured round.
```

## Current Summary

```text
Improved by tool-call SFT: 23
Worsened by tool-call SFT: 9
Unchanged: 68
SFT hard-negative SFT rows: 100
SFT hard-negative DPO rows: 99
```

The main remaining error types are:

```text
wrong_paper_id
wrong_argument
missing_tool
extra_tool
wrong_constraints
```

This suggests the next data iteration should focus on paper identity grounding and plan-task tool ordering.
