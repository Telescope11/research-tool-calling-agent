import argparse
import json
from pathlib import Path

from scripts.build_sft_data import load_metadata
from scripts.evidence_utils import claim_from_text, load_parsed_papers, select_evidence


def build_eval_v2_rows(metadata_rows, parsed_papers=None):
    parsed_papers = parsed_papers or {}
    rows = []
    for row in metadata_rows:
        paper_id = row["paper_id"]
        title = row["title"]
        method_claim = claim_from_text(select_evidence(parsed_papers, paper_id, "method"))
        experiment_claim = claim_from_text(select_evidence(parsed_papers, paper_id, "experiments"))
        rows.append(
            {
                "id": f"{paper_id}-approach-tool-eval-v2",
                "query": f"Identify the tool calls needed to inspect the proposed approach in {title}.",
                "gold_tool_calls": [
                    {"name": "search_paper", "arguments": {"query": title}},
                    {"name": "extract_method_sections", "arguments": {"paper_id": paper_id}},
                ],
                "required_sections": ["method"],
                "required_claims": [claim for claim in [method_claim] if claim],
                "source_paper_id": paper_id,
                "eval_version": "v2_heldout_query",
            }
        )
        rows.append(
            {
                "id": f"{paper_id}-repro-tool-eval-v2",
                "query": f"Which evidence and planning tools are required before reproducing {title} on one A100?",
                "gold_tool_calls": [
                    {"name": "extract_experiment_settings", "arguments": {"paper_id": paper_id}},
                    {
                        "name": "generate_reproduction_plan",
                        "arguments": {
                            "paper_id": paper_id,
                            "constraints": {"compute": "single A100"},
                        },
                    },
                ],
                "required_sections": ["datasets", "metrics", "baselines", "steps"],
                "required_claims": [claim for claim in [experiment_claim] if claim],
                "source_paper_id": paper_id,
                "eval_version": "v2_heldout_query",
            }
        )
    return rows


def write_jsonl(rows, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", default="data/paper_metadata.jsonl")
    parser.add_argument("--parsed-dir", default="data/parsed_papers")
    parser.add_argument("--output", default="data/eval_v2/eval.jsonl")
    args = parser.parse_args()
    rows = build_eval_v2_rows(load_metadata(args.metadata), load_parsed_papers(args.parsed_dir))
    write_jsonl(rows, args.output)
    print(json.dumps({"eval_v2": len(rows), "output": args.output}, ensure_ascii=False))


if __name__ == "__main__":
    main()
