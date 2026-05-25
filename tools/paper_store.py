import json
import re
from pathlib import Path


DATASET_HINTS = {
    "PopQA",
    "TriviaQA",
    "PubHealth",
    "MMLU",
    "GSM8K",
    "HumanEval",
    "HotpotQA",
    "Natural Questions",
    "NQ",
    "FEVER",
}

METRIC_HINTS = {
    "Accuracy",
    "accuracy",
    "EM",
    "Exact Match",
    "F1",
    "BLEU",
    "ROUGE",
    "Pass@1",
    "pass@1",
}

SEARCH_STOPWORDS = {
    "a",
    "an",
    "and",
    "core",
    "does",
    "for",
    "how",
    "in",
    "method",
    "of",
    "on",
    "paper",
    "summarize",
    "the",
    "to",
    "what",
    "when",
}


class PaperStore:
    """Small local paper corpus wrapper backed by metadata JSONL and parsed JSON files."""

    def __init__(self, metadata_path, parsed_dir):
        self.metadata_path = Path(metadata_path)
        self.parsed_dir = Path(parsed_dir)
        self.metadata = self._load_metadata()

    def _load_metadata(self):
        records = {}
        if not self.metadata_path.exists():
            return records
        with self.metadata_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                records[row["paper_id"]] = row
        return records

    def get_metadata(self, paper_id):
        return self.metadata.get(paper_id)

    def get_paper(self, paper_id):
        path = self.parsed_dir / f"{paper_id}.json"
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def search(self, query, top_k=5):
        query_terms = self._terms(query)
        scoring_terms = query_terms - SEARCH_STOPWORDS or query_terms
        scored = []
        for paper_id, meta in self.metadata.items():
            paper = self.get_paper(paper_id) or {}
            title_terms = self._terms(meta.get("title", ""))
            id_terms = self._terms(paper_id)
            haystack = " ".join(
                [
                    meta.get("title", ""),
                    meta.get("topic", ""),
                    paper.get("abstract", ""),
                    " ".join((paper.get("sections") or {}).values()),
                ]
            )
            terms = self._terms(haystack)
            score = len(scoring_terms & terms)
            score += 8 * len(scoring_terms & title_terms)
            score += 6 * len(scoring_terms & id_terms)
            if query.lower() in haystack.lower():
                score += 3
            if score > 0:
                scored.append((score, meta))
        scored.sort(key=lambda item: (-item[0], item[1].get("year", 0) * -1))
        return [meta for _, meta in scored[:top_k]]

    def method_text(self, paper_id):
        paper = self.get_paper(paper_id)
        if not paper:
            return None
        sections = paper.get("sections") or {}
        method_parts = []
        for name, text in sections.items():
            if any(marker in name.lower() for marker in ["method", "approach", "model"]):
                method_parts.append(text)
        return "\n\n".join(method_parts) or sections.get("method") or paper.get("abstract", "")

    def experiment_text(self, paper_id):
        paper = self.get_paper(paper_id)
        if not paper:
            return None
        sections = paper.get("sections") or {}
        parts = []
        for name, text in sections.items():
            if any(marker in name.lower() for marker in ["experiment", "evaluation", "result"]):
                parts.append(text)
        return "\n\n".join(parts) or sections.get("experiments") or ""

    @staticmethod
    def extract_datasets(text):
        return sorted({hint for hint in DATASET_HINTS if hint in text})

    @staticmethod
    def extract_metrics(text):
        return sorted({hint for hint in METRIC_HINTS if hint in text})

    @staticmethod
    def _terms(text):
        terms = set()
        for token in re.findall(r"[A-Za-z0-9]+(?:[_.-][A-Za-z0-9]+)*", text.lower()):
            terms.add(token)
            terms.update(part for part in re.split(r"[_.-]+", token) if part)
        return terms
