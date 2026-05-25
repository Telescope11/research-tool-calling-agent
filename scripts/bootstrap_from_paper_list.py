import argparse
import csv
import json
from pathlib import Path


def bootstrap(paper_list, metadata_output):
    rows = []
    with Path(paper_list).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "paper_id": row["paper_id"],
                    "title": row["title"],
                    "year": int(row["year"]) if row.get("year") else None,
                    "topic": row.get("topic", ""),
                    "arxiv_url": row.get("arxiv_url", ""),
                    "pdf_path": f"data/raw_papers/{row['paper_id']}.pdf",
                    "code_url": row.get("code_url", ""),
                    "notes": row.get("notes", ""),
                }
            )
    output = Path(metadata_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-list", default="data/paper_list.csv")
    parser.add_argument("--metadata-output", default="data/paper_metadata.jsonl")
    args = parser.parse_args()
    print({"metadata": bootstrap(args.paper_list, args.metadata_output)})


if __name__ == "__main__":
    main()
