# Dataset Design

This project builds three datasets from one curated paper corpus.

## Corpus

`data/paper_list.csv` contains the seed paper list. `scripts/bootstrap_from_paper_list.py` converts it into `data/paper_metadata.jsonl`. When PDFs are available, `scripts/parse_papers.py` creates `data/parsed_papers/<paper_id>.json`.

## SFT Data

`data/sft/train.jsonl` and `data/sft/valid.jsonl` teach the model which research tool to call. When parsed paper evidence is available, rows include an assistant tool call, a `tool` observation containing a real paper snippet, and a final assistant instruction for evidence-grounded answering.

Validation command:

```bash
python -m scripts.validate_sft_data data/sft/train.jsonl
```

## DPO Data

`data/dpo/train.jsonl` and `data/dpo/valid.jsonl` encode preference pairs. Chosen responses use tools, cite parsed paper evidence, and produce reproducible plans. Rejected responses represent unsupported claims, missing tools, or incomplete plans.

## Eval Data

`data/eval/eval.jsonl` is independent from training data and contains `gold_tool_calls`. When parsed evidence is available, each row also includes `required_claims` extracted from method or experiment sections.
