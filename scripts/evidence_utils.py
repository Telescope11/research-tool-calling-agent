import json
import re
from pathlib import Path


def load_parsed_papers(parsed_dir):
    parsed_dir = Path(parsed_dir)
    papers = {}
    if not parsed_dir.exists():
        return papers
    for path in parsed_dir.glob("*.json"):
        with path.open("r", encoding="utf-8") as handle:
            paper = json.load(handle)
        papers[paper["paper_id"]] = paper
    return papers


def section_text(parsed_papers, paper_id, section_name):
    paper = parsed_papers.get(paper_id) or {}
    sections = paper.get("sections") or {}
    return sections.get(section_name, "")


SECTION_KEYWORDS = {
    "method": [
        "method",
        "approach",
        "we propose",
        "we introduce",
        "retrieve",
        "training",
    ],
    "experiments": [
        "experiment",
        "evaluation",
        "dataset",
        "benchmark",
        "metric",
        "accuracy",
        "f1",
        "exact match",
        "baseline",
    ],
}


def evidence_snippet(text, max_chars=900):
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    last_sentence = max(cut.rfind(". "), cut.rfind("; "), cut.rfind(": "))
    if last_sentence > max_chars * 0.45:
        return cut[: last_sentence + 1].strip()
    return cut.strip()


def select_evidence(parsed_papers, paper_id, section_name, min_chars=120, max_chars=900):
    """Return a useful evidence snippet, falling back to keyword windows from full text."""
    direct = evidence_snippet(section_text(parsed_papers, paper_id, section_name), max_chars=max_chars)
    keywords = SECTION_KEYWORDS.get(section_name, [])
    if _is_informative(direct, min_chars=min_chars) and _keyword_score(direct, keywords) > 0:
        return direct

    paper = parsed_papers.get(paper_id) or {}
    full_text = paper.get("full_text") or " ".join((paper.get("sections") or {}).values())
    fallback = _keyword_window(full_text, keywords, max_chars=max_chars)
    if _is_informative(fallback, min_chars=min_chars) or (
        _keyword_score(fallback, keywords) > 0 and _is_brief_evidence(fallback, min_chars=50)
    ):
        return fallback
    return direct


def claim_from_text(text, max_words=24):
    text = evidence_snippet(text, max_chars=300)
    if not text:
        return ""
    sentence = re.split(r"(?<=[.!?])\s+", text)[0]
    words = sentence.split()
    return " ".join(words[:max_words])


def _is_informative(text, min_chars=120):
    if not text or len(text.strip()) < min_chars:
        return False
    if _alpha_density(text) < 0.45:
        return False
    if _url_email_density(text) > 0.08:
        return False
    if _looks_like_table_of_contents(text):
        return False
    tokens = re.findall(r"[A-Za-z][A-Za-z-]+", text)
    return len(set(token.lower() for token in tokens)) >= 12


def _keyword_window(text, keywords, max_chars=900):
    normalized = re.sub(r"\s+", " ", text or "").strip()
    if not normalized:
        return ""
    lower = normalized.lower()
    positions = []
    for keyword in keywords:
        positions.extend(match.start() for match in re.finditer(re.escape(keyword), lower))
    if not positions:
        return evidence_snippet(normalized, max_chars=max_chars)
    candidates = []
    for center in sorted(set(positions)):
        sentence_start = lower.rfind(". ", 0, center)
        start = sentence_start + 2 if sentence_start != -1 else max(0, center - 120)
        end = min(len(normalized), start + max_chars)
        candidate = evidence_snippet(normalized[start:end], max_chars=max_chars)
        score = _keyword_score(candidate, keywords) + _alpha_density(candidate)
        if _is_informative(candidate, min_chars=50) or _is_brief_evidence(candidate, min_chars=50):
            candidates.append((score, candidate))
    if candidates:
        return max(candidates, key=lambda item: item[0])[1]
    center = min(position for position in positions if position >= 0)
    start = max(0, center - 120)
    end = min(len(normalized), start + max_chars)
    return evidence_snippet(normalized[start:end], max_chars=max_chars)


def _keyword_score(text, keywords):
    lower = (text or "").lower()
    return sum(1 for keyword in keywords if keyword in lower)


def _is_brief_evidence(text, min_chars=50):
    if not text or len(text.strip()) < min_chars:
        return False
    if _alpha_density(text) < 0.45 or _url_email_density(text) > 0.08 or _looks_like_table_of_contents(text):
        return False
    tokens = re.findall(r"[A-Za-z][A-Za-z-]+", text)
    return len(set(token.lower() for token in tokens)) >= 5


def _alpha_density(text):
    if not text:
        return 0.0
    return sum(ch.isalpha() for ch in text) / max(len(text), 1)


def _url_email_density(text):
    tokens = re.findall(r"\S+", text or "")
    if not tokens:
        return 0.0
    noisy = [token for token in tokens if "http" in token.lower() or "@" in token]
    return len(noisy) / len(tokens)


def _looks_like_table_of_contents(text):
    lower = (text or "").lower()
    dot_leaders = len(re.findall(r"\.{4,}", text or ""))
    numbered_short_headings = len(re.findall(r"\b\d+(?:\.\d+)+\s+[A-Za-z][A-Za-z ]{3,40}", text or ""))
    return dot_leaders >= 4 or ("contents" in lower[:120] and numbered_short_headings >= 4)


def has_evidence(parsed_papers, paper_id):
    return bool(section_text(parsed_papers, paper_id, "method") or section_text(parsed_papers, paper_id, "experiments"))
