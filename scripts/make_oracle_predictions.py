import argparse
import json
from pathlib import Path


def make_oracle_predictions(eval_path, output_path):
    rows = []
    with Path(eval_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            rows.append(
                {
                    "id": item["id"],
                    "predicted_tool_calls": item["gold_tool_calls"],
                }
            )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", default="data/eval/eval.jsonl")
    parser.add_argument("--output", default="outputs/predictions/oracle_outputs.jsonl")
    args = parser.parse_args()
    print({"predictions": make_oracle_predictions(args.eval, args.output), "output": args.output})


if __name__ == "__main__":
    main()
