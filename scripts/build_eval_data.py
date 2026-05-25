import argparse
import json
from pathlib import Path

from scripts.build_sft_data import load_metadata
from scripts.evidence_utils import claim_from_text, load_parsed_papers, select_evidence


def build_eval_rows(metadata_rows, parsed_papers=None):
    parsed_papers = parsed_papers or {}
    rows = []
    for row in metadata_rows:
        paper_id = row["paper_id"]
        title = row["title"]
        method_claim = claim_from_text(select_evidence(parsed_papers, paper_id, "method"))
        experiment_claim = claim_from_text(select_evidence(parsed_papers, paper_id, "experiments"))
        rows.append(
            {
                "id": f"{paper_id}-method-eval",
                "query": f"What is the core method of {title}?",
                "gold_tool_calls": [
                    {"name": "search_paper", "arguments": {"query": title}},
                    {"name": "extract_method_sections", "arguments": {"paper_id": paper_id}},
                ],
                "required_sections": ["method"],
                "required_claims": [claim for claim in [method_claim] if claim],
                "source_paper_id": paper_id,
            }
        )
        rows.append(
            {
                "id": f"{paper_id}-plan-eval",
                "query": f"Generate a reproduction plan for {title}.",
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
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", default="data/paper_metadata.jsonl")
    parser.add_argument("--parsed-dir", default="data/parsed_papers")
    parser.add_argument("--output", default="data/eval/eval.jsonl")
    args = parser.parse_args()
    rows = build_eval_rows(load_metadata(args.metadata), load_parsed_papers(args.parsed_dir))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )
    print({"eval": len(rows), "output": str(path)})


if __name__ == "__main__":
    main()
