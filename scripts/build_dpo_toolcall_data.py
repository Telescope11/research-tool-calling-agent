import argparse
import json
from pathlib import Path


PROMPT_SUFFIX = "\n\nAssistant:\n"


def read_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def build_toolcall_dpo_rows(rows):
    built = []
    for row in rows:
        if not (_is_tool_call_list(row.get("chosen")) and _is_tool_call_list(row.get("rejected"))):
            continue
        prompt = row.get("prompt", "").rstrip() + PROMPT_SUFFIX
        built.append(
            {
                **row,
                "prompt": prompt,
                "completion_prefix": "",
                "format": "tool_call_json_preference",
            }
        )
    return built


def split_rows(rows, valid_size=20):
    valid_size = max(0, min(valid_size, len(rows)))
    if valid_size == 0:
        return rows, []
    return rows[:-valid_size], rows[-valid_size:]


def _is_tool_call_list(text):
    try:
        parsed = json.loads(text or "")
    except json.JSONDecodeError:
        return False
    if not isinstance(parsed, list):
        return False
    return all(isinstance(call, dict) for call in parsed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/dpo_hard/train.jsonl")
    parser.add_argument("--output-dir", default="data/dpo_toolcall")
    parser.add_argument("--valid-size", type=int, default=20)
    args = parser.parse_args()
    rows = build_toolcall_dpo_rows(read_jsonl(args.source))
    train_rows, valid_rows = split_rows(rows, valid_size=args.valid_size)
    write_jsonl(train_rows, Path(args.output_dir) / "train.jsonl")
    write_jsonl(valid_rows, Path(args.output_dir) / "valid.jsonl")
    print(json.dumps({"train": len(train_rows), "valid": len(valid_rows)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
