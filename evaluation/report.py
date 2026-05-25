import argparse
import json
from pathlib import Path

from evaluation.metrics import evaluate_text_quality, evaluate_tool_calls


def load_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def evaluate_predictions(predictions_path, eval_path):
    eval_rows = {row["id"]: row for row in load_jsonl(eval_path)}
    predictions = load_jsonl(predictions_path)
    totals = {
        "tool_selection_accuracy": 0.0,
        "argument_f1": 0.0,
        "format_valid": 0.0,
        "claim_support_rate": 0.0,
        "plan_completeness": 0.0,
        "hallucination_flag": 0.0,
    }
    count = 0
    per_item = []
    for pred in predictions:
        item_id = pred["id"]
        gold = eval_rows[item_id]["gold_tool_calls"]
        predicted = pred.get("predicted_tool_calls", [])
        scores = {
            **evaluate_tool_calls(predicted, gold),
            **evaluate_text_quality(pred, eval_rows[item_id]),
        }
        per_item.append({"id": item_id, **scores})
        for key in totals:
            totals[key] += scores[key]
        count += 1
    summary = {key: (value / count if count else 0.0) for key, value in totals.items()}
    return {"summary": summary, "items": per_item}


def write_markdown(report, output_path):
    summary = report["summary"]
    lines = [
        "| Metric | Value |",
        "|---|---:|",
        f"| Tool Selection Accuracy | {summary['tool_selection_accuracy']:.4f} |",
        f"| Argument F1 | {summary['argument_f1']:.4f} |",
        f"| Format Valid Rate | {summary['format_valid']:.4f} |",
        f"| Claim Support Rate | {summary['claim_support_rate']:.4f} |",
        f"| Plan Completeness | {summary['plan_completeness']:.4f} |",
        f"| Hallucination Flag Rate | {summary['hallucination_flag']:.4f} |",
    ]
    Path(output_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--eval", default="data/eval/eval.jsonl")
    parser.add_argument("--output-json", default="outputs/eval/report.json")
    parser.add_argument("--output-md", default="outputs/eval/summary.md")
    args = parser.parse_args()
    report = evaluate_predictions(args.predictions, args.eval)
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, args.output_md)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
