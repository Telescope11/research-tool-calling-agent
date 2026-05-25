import argparse
import json
from pathlib import Path

from scripts.evidence_utils import load_parsed_papers, select_evidence
from scripts.run_base_inference import build_prompt


def load_metadata(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _tool_observation(tool_name, paper_id, content):
    return {
        "role": "tool",
        "name": tool_name,
        "content": content,
        "paper_id": paper_id,
    }


def build_examples(metadata_rows, parsed_papers=None):
    parsed_papers = parsed_papers or {}
    examples = []
    for row in metadata_rows:
        paper_id = row["paper_id"]
        title = row["title"]
        method_evidence = select_evidence(parsed_papers, paper_id, "method")
        experiment_evidence = select_evidence(parsed_papers, paper_id, "experiments")

        method_messages = [
            {"role": "user", "content": f"Summarize the core method of {title}."},
            {
                "role": "assistant",
                "tool_calls": [
                    {"name": "get_paper_metadata", "arguments": {"paper_id": paper_id}},
                    {"name": "extract_method_sections", "arguments": {"paper_id": paper_id}},
                ],
            },
        ]
        if method_evidence:
            method_messages.extend(
                [
                    _tool_observation("extract_method_sections", paper_id, method_evidence),
                    {
                        "role": "assistant",
                        "content": "Use the retrieved method evidence to summarize the method and avoid unsupported claims.",
                    },
                ]
            )

        experiment_messages = [
            {"role": "user", "content": f"What datasets and metrics are used in {title}?"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "name": "extract_experiment_settings",
                        "arguments": {"paper_id": paper_id},
                    }
                ],
            },
        ]
        if experiment_evidence:
            experiment_messages.extend(
                [
                    _tool_observation("extract_experiment_settings", paper_id, experiment_evidence),
                    {
                        "role": "assistant",
                        "content": "Extract datasets, metrics, and baselines from the evidence. State when fields are missing.",
                    },
                ]
            )

        examples.extend(
            [
                {"id": f"{paper_id}-method", "messages": method_messages},
                {"id": f"{paper_id}-experiments", "messages": experiment_messages},
                {
                    "id": f"{paper_id}-plan",
                    "messages": [
                        {"role": "user", "content": f"Give me a reproduction plan for {title}."},
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "name": "generate_reproduction_plan",
                                    "arguments": {
                                        "paper_id": paper_id,
                                        "constraints": {"compute": "single A100"},
                                    },
                                }
                            ],
                        },
                    ],
                },
            ]
        )
    examples.extend(build_tool_call_json_examples(metadata_rows))
    return examples


def build_tool_call_json_examples(metadata_rows):
    examples = []
    for row in metadata_rows:
        paper_id = row["paper_id"]
        title = row["title"]
        method_item = {
            "query": f"Summarize the method section of {title}.",
            "gold_tool_calls": [
                {"name": "search_paper", "arguments": {"query": title}},
                {"name": "extract_method_sections", "arguments": {"paper_id": paper_id}},
            ],
        }
        plan_item = {
            "query": f"Plan a reproducible experiment for {title} using one A100.",
            "gold_tool_calls": [
                {"name": "extract_experiment_settings", "arguments": {"paper_id": paper_id}},
                {
                    "name": "generate_reproduction_plan",
                    "arguments": {"paper_id": paper_id, "constraints": {"compute": "single A100"}},
                },
            ],
        }
        for suffix, item in [("method-tool-json", method_item), ("plan-tool-json", plan_item)]:
            examples.append(
                {
                    "id": f"{paper_id}-{suffix}",
                    "format": "tool_call_json",
                    "prompt": build_prompt(item),
                    "completion": json.dumps(item["gold_tool_calls"], ensure_ascii=False),
                }
            )
    return examples


def write_split(examples, output_dir, valid_ratio=0.1):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    valid_size = max(1, int(len(examples) * valid_ratio)) if examples else 0
    if valid_size:
        stride = max(1, len(examples) // valid_size)
        valid_indices = set(range(0, len(examples), stride))
        valid_indices = set(sorted(valid_indices)[:valid_size])
    else:
        valid_indices = set()
    valid = [row for index, row in enumerate(examples) if index in valid_indices]
    train = [row for index, row in enumerate(examples) if index not in valid_indices]
    for name, rows in [("train.jsonl", train), ("valid.jsonl", valid)]:
        (output_dir / name).write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""),
            encoding="utf-8",
        )
    return {"train": len(train), "valid": len(valid)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", default="data/paper_metadata.jsonl")
    parser.add_argument("--parsed-dir", default="data/parsed_papers")
    parser.add_argument("--output-dir", default="data/sft")
    args = parser.parse_args()
    examples = build_examples(load_metadata(args.metadata), load_parsed_papers(args.parsed_dir))
    print(write_split(examples, args.output_dir))


if __name__ == "__main__":
    main()
