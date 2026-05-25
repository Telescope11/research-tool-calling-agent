import argparse
import json
import shutil
from pathlib import Path


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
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


def merge_unique_rows(base_rows, extra_rows):
    merged = []
    seen = set()
    for row in list(base_rows) + list(extra_rows):
        row_id = row.get("id")
        if row_id in seen:
            continue
        seen.add(row_id)
        merged.append(row)
    return merged


def build_round2_data(args):
    sft_rows = merge_unique_rows(read_jsonl(args.sft_base), read_jsonl(args.sft_hard))
    dpo_rows = merge_unique_rows(read_jsonl(args.dpo_base), read_jsonl(args.dpo_hard))

    write_jsonl(sft_rows, Path(args.sft_output_dir) / "train.jsonl")
    Path(args.sft_output_dir).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.sft_valid, Path(args.sft_output_dir) / "valid.jsonl")
    write_jsonl(dpo_rows, Path(args.dpo_output_dir) / "train.jsonl")

    return {
        "sft_round2_train": len(sft_rows),
        "dpo_round2_train": len(dpo_rows),
        "sft_output_dir": args.sft_output_dir,
        "dpo_output_dir": args.dpo_output_dir,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-base", default="data/sft/train.jsonl")
    parser.add_argument("--sft-hard", default="data/sft_hard/train.jsonl")
    parser.add_argument("--sft-valid", default="data/sft/valid.jsonl")
    parser.add_argument("--sft-output-dir", default="data/sft_round2")
    parser.add_argument("--dpo-base", default="data/dpo/train.jsonl")
    parser.add_argument("--dpo-hard", default="data/dpo_hard/train.jsonl")
    parser.add_argument("--dpo-output-dir", default="data/dpo_round2")
    args = parser.parse_args()
    summary = build_round2_data(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
