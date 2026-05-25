import argparse
import json
from pathlib import Path


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    sft = load_jsonl("data/sft/train.jsonl")
    dpo = load_jsonl("data/dpo/train.jsonl")
    eval_rows = load_jsonl("data/eval/eval.jsonl")
    parsed = list(Path("data/parsed_papers").glob("*.json"))
    def dpo_has_evidence(row):
        try:
            chosen = json.loads(row["chosen"])
        except (json.JSONDecodeError, TypeError):
            return False
        if not isinstance(chosen, dict):
            return False
        evidence = chosen.get("evidence") or {}
        return bool(evidence.get("method") or evidence.get("experiments"))

    def dpo_is_tool_call_json(row):
        try:
            chosen = json.loads(row["chosen"])
        except (json.JSONDecodeError, TypeError):
            return False
        return isinstance(chosen, list) and all(isinstance(call, dict) and "name" in call for call in chosen)

    summary = {
        "parsed_papers": len(parsed),
        "sft_train": len(sft),
        "sft_with_tool_observation": sum(
            any(message.get("role") == "tool" for message in row.get("messages", [])) for row in sft
        ),
        "sft_tool_call_json": sum(row.get("format") == "tool_call_json" for row in sft),
        "dpo_train": len(dpo),
        "dpo_with_evidence": sum(dpo_has_evidence(row) for row in dpo),
        "dpo_tool_call_json": sum(dpo_is_tool_call_json(row) for row in dpo),
        "eval": len(eval_rows),
        "eval_with_claims": sum(bool(row.get("required_claims")) for row in eval_rows),
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
