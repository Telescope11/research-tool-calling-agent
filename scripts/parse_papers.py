import argparse
import csv
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


SECTION_ALIASES = {
    "abstract": ["abstract"],
    "introduction": ["introduction"],
    "method": ["method", "methodology", "approach", "model"],
    "experiments": ["experiment", "experiments", "evaluation", "experimental setup"],
    "results": ["results", "analysis"],
    "limitations": ["limitations", "discussion"],
}


def extract_pdf_text(path):
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            subprocess.run(
                [pdftotext, "-layout", "-enc", "UTF-8", str(path), str(tmp_path)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            return tmp_path.read_text(encoding="utf-8", errors="ignore")
        finally:
            tmp_path.unlink(missing_ok=True)
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("Install pypdf to parse PDFs: pip install pypdf") from exc
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def split_sections(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    joined = "\n".join(lines)
    sections = {}
    header_pattern = re.compile(
        r"(?im)^\s*(?:\d+(?:\.\d+)*\.?\s+)?([A-Z][A-Za-z][A-Za-z \-/&]{1,70})\s*$"
    )
    headers = []
    for match in header_pattern.finditer(joined):
        heading = match.group(1).strip().lower()
        headers.append((match.start(), match.end(), heading))

    def header_matches(heading, aliases):
        return any(alias in heading for alias in aliases)

    for canonical, aliases in SECTION_ALIASES.items():
        for index, (_, end_pos, heading) in enumerate(headers):
            if not header_matches(heading, aliases):
                continue
            next_start = headers[index + 1][0] if index + 1 < len(headers) else min(len(joined), end_pos + 6000)
            sections[canonical] = joined[end_pos:next_start].strip()
            break
    if "abstract" not in sections:
        sections["abstract"] = joined[:2000]
    return sections


def parse_papers(paper_list, raw_dir, output_dir, metadata_output):
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_rows = []
    errors = []
    with Path(paper_list).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            paper_id = row["paper_id"]
            pdf_path = raw_dir / f"{paper_id}.pdf"
            metadata = {
                "paper_id": paper_id,
                "title": row["title"],
                "year": int(row["year"]) if row.get("year") else None,
                "topic": row.get("topic", ""),
                "arxiv_url": row.get("arxiv_url", ""),
                "pdf_path": str(pdf_path),
                "code_url": row.get("code_url", ""),
                "notes": row.get("notes", ""),
            }
            metadata_rows.append(metadata)
            if not pdf_path.exists():
                errors.append({"paper_id": paper_id, "error": "missing_pdf", "path": str(pdf_path)})
                continue
            try:
                text = extract_pdf_text(pdf_path)
                sections = split_sections(text)
                parsed = {
                    "paper_id": paper_id,
                    "title": row["title"],
                    "abstract": sections.get("abstract", ""),
                    "sections": sections,
                    "full_text": text,
                    "references": [],
                }
                (output_dir / f"{paper_id}.json").write_text(
                    json.dumps(parsed, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception as exc:
                errors.append({"paper_id": paper_id, "error": type(exc).__name__, "message": str(exc)})
    Path(metadata_output).write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in metadata_rows) + "\n",
        encoding="utf-8",
    )
    error_path = output_dir.parent / "parse_errors.jsonl"
    error_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in errors) + ("\n" if errors else ""),
        encoding="utf-8",
    )
    return {"metadata": len(metadata_rows), "errors": len(errors)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-list", default="data/paper_list.csv")
    parser.add_argument("--raw-dir", default="data/raw_papers")
    parser.add_argument("--output-dir", default="data/parsed_papers")
    parser.add_argument("--metadata-output", default="data/paper_metadata.jsonl")
    args = parser.parse_args()
    print(parse_papers(args.paper_list, args.raw_dir, args.output_dir, args.metadata_output))


if __name__ == "__main__":
    main()
