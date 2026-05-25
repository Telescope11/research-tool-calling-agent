import argparse
import csv
import urllib.error
import urllib.request
from pathlib import Path


def download_papers(paper_list, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with Path(paper_list).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            paper_id = row["paper_id"]
            url = row.get("pdf_url", "").strip()
            target = output_dir / f"{paper_id}.pdf"
            if not url:
                results.append((paper_id, "skipped_no_url", ""))
                continue
            if target.exists() and target.stat().st_size > 0:
                results.append((paper_id, "exists", str(target)))
                continue
            try:
                urllib.request.urlretrieve(url, target)
                results.append((paper_id, "downloaded", str(target)))
            except (urllib.error.URLError, OSError) as exc:
                results.append((paper_id, "failed", str(exc)))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-list", default="data/paper_list.csv")
    parser.add_argument("--output-dir", default="data/raw_papers")
    args = parser.parse_args()
    for paper_id, status, detail in download_papers(args.paper_list, args.output_dir):
        print(f"{paper_id}\t{status}\t{detail}")


if __name__ == "__main__":
    main()
