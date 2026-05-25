import argparse
import json
from pathlib import Path


def load_summary(path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    return report["summary"]


def build_comparison(rows):
    metrics = [
        "tool_selection_accuracy",
        "argument_f1",
        "format_valid",
        "claim_support_rate",
        "plan_completeness",
        "hallucination_flag",
    ]
    return {
        "models": [
            {"name": name, "metrics": {metric: summary.get(metric, 0.0) for metric in metrics}}
            for name, summary in rows
        ]
    }


def write_markdown(comparison, output_path):
    metrics = list(comparison["models"][0]["metrics"]) if comparison["models"] else []
    header = "| Model | " + " | ".join(_title(metric) for metric in metrics) + " |"
    separator = "|---" + "|---:" * len(metrics) + "|"
    lines = [header, separator]
    for row in comparison["models"]:
        values = " | ".join(f"{row['metrics'][metric]:.4f}" for metric in metrics)
        lines.append(f"| {row['name']} | {values} |")
    Path(output_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _title(metric):
    return metric.replace("_", " ").title()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="append", nargs=2, metavar=("NAME", "PATH"), required=True)
    parser.add_argument("--output-json", default="outputs/eval/adapter_comparison.json")
    parser.add_argument("--output-md", default="outputs/eval/adapter_comparison.md")
    args = parser.parse_args()
    comparison = build_comparison([(name, load_summary(path)) for name, path in args.report])
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(comparison, args.output_md)
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
