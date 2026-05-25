import argparse
import json
from pathlib import Path

from scripts.run_base_inference import build_prompt


def build_hard_negative_pairs(analysis, source="sft"):
    pairs = []
    for item in analysis.get("items", []):
        result = item.get(source, {})
        if result.get("exact_match"):
            continue
        rejected_calls = item.get(f"{source}_predicted_tool_calls") or []
        if not rejected_calls:
            continue
        error_types = result.get("error_types") or ["tool_call_error"]
        pairs.append(
            {
                "id": f"{item['id']}-{source}-hard-negative",
                "prompt": build_prompt({"query": item["query"]}),
                "chosen": json.dumps(item["gold_tool_calls"], ensure_ascii=False),
                "rejected": json.dumps(rejected_calls, ensure_ascii=False),
                "rejection_type": "model_observed_" + "_".join(error_types),
                "source_paper_id": item.get("source_paper_id", ""),
                "source_prediction": source,
            }
        )
    return pairs


def build_hard_negative_sft_rows(analysis, source="sft"):
    rows = []
    for item in analysis.get("items", []):
        result = item.get(source, {})
        if result.get("exact_match"):
            continue
        rows.append(
            {
                "id": f"{item['id']}-{source}-hard-sft",
                "format": "tool_call_json",
                "prompt": build_prompt({"query": item["query"]}),
                "completion": json.dumps(item["gold_tool_calls"], ensure_ascii=False),
                "source_paper_id": item.get("source_paper_id", ""),
                "source_error_types": result.get("error_types", []),
            }
        )
    return rows


def write_jsonl(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", default="outputs/analysis/toolcall_sft_error_analysis.json")
    parser.add_argument("--source", default="sft", choices=["base", "sft"])
    parser.add_argument("--sft-output", default="data/sft_hard/train.jsonl")
    parser.add_argument("--dpo-output", default="data/dpo_hard/train.jsonl")
    args = parser.parse_args()
    analysis = json.loads(Path(args.analysis).read_text(encoding="utf-8"))
    sft_rows = build_hard_negative_sft_rows(analysis, source=args.source)
    dpo_rows = build_hard_negative_pairs(analysis, source=args.source)
    write_jsonl(sft_rows, args.sft_output)
    write_jsonl(dpo_rows, args.dpo_output)
    print(json.dumps({"sft_hard": len(sft_rows), "dpo_hard": len(dpo_rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
