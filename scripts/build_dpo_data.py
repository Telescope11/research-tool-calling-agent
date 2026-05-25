import argparse
import json
from pathlib import Path

from scripts.build_sft_data import load_metadata
from scripts.evidence_utils import load_parsed_papers, select_evidence
from scripts.run_base_inference import build_prompt


def build_pairs(metadata_rows, parsed_papers=None):
    parsed_papers = parsed_papers or {}
    pairs = []
    for row in metadata_rows:
        paper_id = row["paper_id"]
        title = row["title"]
        method_evidence = select_evidence(parsed_papers, paper_id, "method")
        experiment_evidence = select_evidence(parsed_papers, paper_id, "experiments")
        if method_evidence or experiment_evidence:
            chosen_summary = {
                "tool_calls": [
                    {"name": "extract_method_sections", "arguments": {"paper_id": paper_id}},
                    {"name": "extract_experiment_settings", "arguments": {"paper_id": paper_id}},
                ],
                "evidence": {
                    "method": method_evidence,
                    "experiments": experiment_evidence,
                },
                "answer_policy": "Summarize only claims supported by the evidence and state missing experiment details.",
            }
        else:
            chosen_summary = {
                "tool_calls": [
                    {"name": "extract_method_sections", "arguments": {"paper_id": paper_id}},
                    {"name": "extract_experiment_settings", "arguments": {"paper_id": paper_id}},
                ],
                "answer_policy": "Use tool outputs before answering; if evidence is missing, say so explicitly.",
            }
        pairs.append(
            {
                "id": f"{paper_id}-evidence-preference",
                "prompt": f"Summarize the method and experiments of {title}.",
                "chosen": json.dumps(chosen_summary, ensure_ascii=False),
                "rejected": "The paper proves the method is best on all benchmarks and needs no further verification.",
                "rejection_type": "unsupported_claim",
                "source_paper_id": paper_id,
            }
        )
        pairs.append(
            {
                "id": f"{paper_id}-plan-preference",
                "prompt": f"Create a reproducible experiment plan for {title}.",
                "chosen": json.dumps(
                    {
                        "tool_calls": [
                            {
                                "name": "generate_reproduction_plan",
                                "arguments": {
                                    "paper_id": paper_id,
                                    "constraints": {"compute": "single A100"},
                                },
                            }
                        ],
                        "response_policy": "Include datasets, metrics, baselines, and failure analysis.",
                    },
                    ensure_ascii=False,
                ),
                "rejected": "Run the code and compare the result. This should reproduce the paper.",
                "rejection_type": "incomplete_plan",
                "source_paper_id": paper_id,
            }
        )
    pairs.extend(build_tool_call_preference_pairs(metadata_rows))
    return pairs


def build_tool_call_preference_pairs(metadata_rows):
    pairs = []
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
        for suffix, item in [("method-tool-preference", method_item), ("plan-tool-preference", plan_item)]:
            rejected = [
                {
                    "name": "search_paper",
                    "arguments": {"query": title},
                },
                {
                    "name": item["gold_tool_calls"][-1]["name"],
                    "arguments": {"paper_id": "unknown"},
                },
            ]
            pairs.append(
                {
                    "id": f"{paper_id}-{suffix}",
                    "prompt": build_prompt(item),
                    "chosen": json.dumps(item["gold_tool_calls"], ensure_ascii=False),
                    "rejected": json.dumps(rejected, ensure_ascii=False),
                    "rejection_type": "missing_or_wrong_tool_use",
                    "source_paper_id": paper_id,
                }
            )
    return pairs


def write_split(rows, output_dir, valid_ratio=0.1):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    valid_size = max(1, int(len(rows) * valid_ratio)) if rows else 0
    tool_call_indices = [
        index for index, row in enumerate(rows) if row.get("rejection_type") == "missing_or_wrong_tool_use"
    ]
    if valid_size and len(tool_call_indices) >= valid_size:
        stride = max(1, len(tool_call_indices) // valid_size)
        valid_indices = set(tool_call_indices[::stride][:valid_size])
    elif valid_size:
        stride = max(1, len(rows) // valid_size)
        valid_indices = set(sorted(range(0, len(rows), stride))[:valid_size])
    else:
        valid_indices = set()
    valid = [row for index, row in enumerate(rows) if index in valid_indices]
    train = [row for index, row in enumerate(rows) if index not in valid_indices]
    for name, split in [("train.jsonl", train), ("valid.jsonl", valid)]:
        (output_dir / name).write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in split) + ("\n" if split else ""),
            encoding="utf-8",
        )
    return {"train": len(train), "valid": len(valid)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", default="data/paper_metadata.jsonl")
    parser.add_argument("--parsed-dir", default="data/parsed_papers")
    parser.add_argument("--output-dir", default="data/dpo")
    args = parser.parse_args()
    print(write_split(build_pairs(load_metadata(args.metadata), load_parsed_papers(args.parsed_dir)), args.output_dir))


if __name__ == "__main__":
    main()
