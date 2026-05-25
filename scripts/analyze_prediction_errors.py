import argparse
import json
from collections import Counter
from pathlib import Path

from evaluation.metrics import argument_f1, evaluate_tool_calls, normalize_tool_call


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def classify_prediction(predicted, gold):
    predicted = predicted or []
    gold = gold or []
    scores = evaluate_tool_calls(predicted, gold)
    errors = []
    normalized_pred = [normalize_tool_call(call) for call in predicted]
    normalized_gold = [normalize_tool_call(call) for call in gold]
    if any(call is None for call in normalized_pred) or any(call is None for call in normalized_gold):
        return {"exact_match": False, "error_types": ["invalid_format"], **scores}

    pred_names = [call["name"] for call in normalized_pred]
    gold_names = [call["name"] for call in normalized_gold]
    missing_tools = sorted((Counter(gold_names) - Counter(pred_names)).elements())
    extra_tools = sorted((Counter(pred_names) - Counter(gold_names)).elements())
    if missing_tools:
        errors.append("missing_tool")
    if extra_tools:
        errors.append("extra_tool")

    wrong_arguments = []
    specific_argument_errors = []
    for gold_call in normalized_gold:
        candidates = [call for call in normalized_pred if call["name"] == gold_call["name"]]
        if not candidates:
            continue
        best_candidate = max(candidates, key=lambda candidate: argument_f1(candidate["arguments"], gold_call["arguments"]))
        best = argument_f1(best_candidate["arguments"], gold_call["arguments"])
        if best < 1.0:
            wrong_arguments.append(gold_call["name"])
            specific_argument_errors.extend(_specific_argument_errors(best_candidate["arguments"], gold_call["arguments"]))
    if wrong_arguments:
        errors.append("wrong_argument")
        errors.extend(specific_argument_errors)
    if not normalized_pred and normalized_gold:
        errors.append("empty_prediction")

    exact_match = not errors and len(normalized_pred) == len(normalized_gold)
    return {
        "exact_match": exact_match,
        "error_types": errors,
        "missing_tools": missing_tools,
        "extra_tools": extra_tools,
        "wrong_argument_tools": wrong_arguments,
        **scores,
    }


def compare_prediction_sets(eval_rows, base_predictions, sft_predictions):
    eval_by_id = {row["id"]: row for row in eval_rows}
    base_by_id = {row["id"]: row for row in base_predictions}
    sft_by_id = {row["id"]: row for row in sft_predictions}
    items = []
    status_counts = Counter()
    error_counts = Counter()
    for item_id, item in eval_by_id.items():
        gold = item.get("gold_tool_calls", [])
        base_pred = base_by_id.get(item_id, {}).get("predicted_tool_calls", [])
        sft_pred = sft_by_id.get(item_id, {}).get("predicted_tool_calls", [])
        base_result = classify_prediction(base_pred, gold)
        sft_result = classify_prediction(sft_pred, gold)
        status = _status(base_result["exact_match"], sft_result["exact_match"])
        score_delta = _score(sft_result) - _score(base_result)
        status_counts[status] += 1
        if score_delta > 1e-9:
            status_counts["improved_by_sft"] += 1
        elif score_delta < -1e-9:
            status_counts["worsened_by_sft"] += 1
        else:
            status_counts["unchanged_by_sft"] += 1
        error_counts.update(f"sft_{error}" for error in sft_result["error_types"])
        error_counts.update(f"base_{error}" for error in base_result["error_types"])
        items.append(
            {
                "id": item_id,
                "query": item.get("query", ""),
                "source_paper_id": item.get("source_paper_id", ""),
                "gold_tool_calls": gold,
                "base_predicted_tool_calls": base_pred,
                "sft_predicted_tool_calls": sft_pred,
                "base": base_result,
                "sft": sft_result,
                "status": status,
                "score_delta": score_delta,
            }
        )
    return {
        "summary": {
            "total": len(items),
            "fixed_by_sft": status_counts["fixed_by_sft"],
            "regressed_by_sft": status_counts["regressed_by_sft"],
            "still_wrong": status_counts["still_wrong"],
            "both_correct": status_counts["both_correct"],
            "improved_by_sft": status_counts["improved_by_sft"],
            "worsened_by_sft": status_counts["worsened_by_sft"],
            "unchanged_by_sft": status_counts["unchanged_by_sft"],
            "error_counts": dict(sorted(error_counts.items())),
        },
        "items": items,
    }


def write_markdown(report, output_path):
    summary = report["summary"]
    lines = [
        "# Prediction Error Analysis",
        "",
        "| Bucket | Count |",
        "|---|---:|",
        f"| Fixed by SFT | {summary['fixed_by_sft']} |",
        f"| Regressed by SFT | {summary['regressed_by_sft']} |",
        f"| Still wrong | {summary['still_wrong']} |",
        f"| Both correct | {summary['both_correct']} |",
        f"| Improved by SFT | {summary['improved_by_sft']} |",
        f"| Worsened by SFT | {summary['worsened_by_sft']} |",
        f"| Unchanged by SFT | {summary['unchanged_by_sft']} |",
        "",
        "## Error Counts",
        "",
        "| Error | Count |",
        "|---|---:|",
    ]
    for name, count in summary["error_counts"].items():
        lines.append(f"| {name} | {count} |")
    Path(output_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _status(base_correct, sft_correct):
    if base_correct and sft_correct:
        return "both_correct"
    if not base_correct and sft_correct:
        return "fixed_by_sft"
    if base_correct and not sft_correct:
        return "regressed_by_sft"
    return "still_wrong"


def _score(result):
    return float(result.get("tool_selection_accuracy", 0.0)) + float(result.get("argument_f1", 0.0))


def _specific_argument_errors(predicted_args, gold_args):
    errors = []
    for key, label in [
        ("paper_id", "wrong_paper_id"),
        ("query", "wrong_query"),
        ("constraints", "wrong_constraints"),
    ]:
        if key in gold_args and predicted_args.get(key) != gold_args.get(key):
            errors.append(label)
    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", default="data/eval/eval.jsonl")
    parser.add_argument("--base", default="outputs/predictions/base_outputs.jsonl")
    parser.add_argument("--sft", default="outputs/predictions/sft_toolcall_outputs.jsonl")
    parser.add_argument("--output-json", default="outputs/analysis/toolcall_sft_error_analysis.json")
    parser.add_argument("--output-md", default="outputs/analysis/toolcall_sft_error_summary.md")
    args = parser.parse_args()
    report = compare_prediction_sets(load_jsonl(args.eval), load_jsonl(args.base), load_jsonl(args.sft))
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, args.output_md)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
