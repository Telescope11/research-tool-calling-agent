import argparse
import json
import re
from pathlib import Path

from scripts.evidence_utils import load_parsed_papers, select_evidence


CORE_PAPER_IDS = {
    "self-rag-2023",
    "crag-2024",
    "rag-2020",
    "react-2022",
    "toolformer-2023",
    "dpo-2023",
    "rlhf-instructgpt-2022",
    "grpo-2024",
    "ragas-2023",
    "swe-bench-2023",
}


def audit_papers(parsed_papers, core_paper_ids=None, min_chars=120):
    core_paper_ids = set(core_paper_ids or CORE_PAPER_IDS)
    rows = []
    for paper_id in sorted(parsed_papers):
        for section in ["method", "experiments"]:
            evidence = select_evidence(parsed_papers, paper_id, section)
            issues = evidence_issues(evidence, min_chars=min_chars)
            if paper_id in core_paper_ids and issues:
                issues.append("core_paper_issue")
            if issues:
                rows.append(
                    {
                        "paper_id": paper_id,
                        "section": section,
                        "evidence_chars": len(evidence or ""),
                        "issues": sorted(set(issues)),
                        "preview": (evidence or "")[:240],
                    }
                )
    return rows


def evidence_issues(evidence, min_chars=120):
    issues = []
    text = evidence or ""
    if len(text.strip()) < min_chars:
        issues.append("short_evidence")
    if _url_email_density(text) > 0.08:
        issues.append("url_or_email_heavy")
    if _reference_like(text):
        issues.append("reference_like")
    if _low_alpha_density(text):
        issues.append("low_text_density")
    return issues


def write_report(rows, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def _url_email_density(text):
    tokens = re.findall(r"\S+", text or "")
    if not tokens:
        return 0.0
    noisy = [token for token in tokens if "http" in token.lower() or "@" in token]
    return len(noisy) / len(tokens)


def _reference_like(text):
    lower = (text or "").lower()
    if lower.strip().startswith("references"):
        return True
    bibliography_markers = len(
        re.findall(r"\bproceedings\b|\btransactions\b|\bconference\b|\bjournal\b|\bdoi\b|\bvol\.", lower)
    )
    dense_citations = len(re.findall(r"\bet al\.", lower))
    author_contact = len(re.findall(r"@|university|institute|department", lower))
    return bibliography_markers >= 3 or (dense_citations >= 8 and author_contact >= 2)


def _low_alpha_density(text):
    if not text:
        return True
    alpha = sum(ch.isalpha() for ch in text)
    return alpha / max(len(text), 1) < 0.45


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parsed-dir", default="data/parsed_papers")
    parser.add_argument("--output", default="outputs/evidence/bad_evidence_report.jsonl")
    args = parser.parse_args()
    rows = audit_papers(load_parsed_papers(args.parsed_dir))
    write_report(rows, args.output)
    print(json.dumps({"bad_evidence_rows": len(rows), "output": args.output}, ensure_ascii=False))


if __name__ == "__main__":
    main()
