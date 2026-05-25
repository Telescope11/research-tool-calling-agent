from tools.paper_store import PaperStore


class ToolExecutor:
    """Executes the project tool schema against a local PaperStore."""

    def __init__(self, paper_store: PaperStore):
        self.paper_store = paper_store

    def execute(self, tool_name, arguments):
        handlers = {
            "search_paper": self._search_paper,
            "get_paper_metadata": self._get_paper_metadata,
            "extract_method_sections": self._extract_method_sections,
            "extract_experiment_settings": self._extract_experiment_settings,
            "compare_papers": self._compare_papers,
            "search_code_repo": self._search_code_repo,
            "generate_reproduction_plan": self._generate_reproduction_plan,
            "verify_claim_with_sources": self._verify_claim_with_sources,
        }
        handler = handlers.get(tool_name)
        if handler is None:
            return {
                "status": "error",
                "error_type": "unknown_tool",
                "message": f"Unknown tool: {tool_name}",
            }
        try:
            return handler(arguments or {})
        except KeyError as exc:
            return {
                "status": "error",
                "error_type": "missing_argument",
                "message": f"Missing required argument: {exc.args[0]}",
            }

    def _search_paper(self, arguments):
        query = arguments["query"]
        top_k = int(arguments.get("top_k", 5))
        return {"status": "ok", "papers": self.paper_store.search(query, top_k=top_k)}

    def _get_paper_metadata(self, arguments):
        paper_id = arguments["paper_id"]
        metadata = self.paper_store.get_metadata(paper_id)
        if not metadata:
            return self._paper_not_found(paper_id)
        return {"status": "ok", "metadata": metadata}

    def _extract_method_sections(self, arguments):
        paper_id = arguments["paper_id"]
        text = self.paper_store.method_text(paper_id)
        if text is None:
            return self._paper_not_found(paper_id)
        return {"status": "ok", "paper_id": paper_id, "method": text}

    def _extract_experiment_settings(self, arguments):
        paper_id = arguments["paper_id"]
        text = self.paper_store.experiment_text(paper_id)
        if text is None:
            return self._paper_not_found(paper_id)
        return {
            "status": "ok",
            "paper_id": paper_id,
            "datasets": self.paper_store.extract_datasets(text),
            "metrics": self.paper_store.extract_metrics(text),
            "baselines": [],
            "evidence": text,
        }

    def _compare_papers(self, arguments):
        paper_ids = arguments["paper_ids"]
        aspects = arguments.get("aspects") or ["method", "experiments"]
        rows = []
        for paper_id in paper_ids:
            metadata = self.paper_store.get_metadata(paper_id)
            if not metadata:
                rows.append({"paper_id": paper_id, "status": "missing"})
                continue
            rows.append(
                {
                    "paper_id": paper_id,
                    "status": "ok",
                    "title": metadata.get("title", ""),
                    "aspects": {
                        "method": self.paper_store.method_text(paper_id) or "",
                        "experiments": self.paper_store.experiment_text(paper_id) or "",
                    },
                }
            )
        return {"status": "ok", "requested_aspects": aspects, "comparison": rows}

    def _search_code_repo(self, arguments):
        title = arguments["paper_title"].lower()
        matches = []
        for metadata in self.paper_store.metadata.values():
            if metadata.get("title", "").lower() in title or title in metadata.get("title", "").lower():
                if metadata.get("code_url"):
                    matches.append({"paper_id": metadata["paper_id"], "code_url": metadata["code_url"]})
        return {"status": "ok", "repositories": matches}

    def _generate_reproduction_plan(self, arguments):
        paper_id = arguments["paper_id"]
        metadata = self.paper_store.get_metadata(paper_id)
        if not metadata:
            return self._paper_not_found(paper_id)
        experiments = self.paper_store.experiment_text(paper_id) or ""
        return {
            "status": "ok",
            "paper_id": paper_id,
            "plan": {
                "goal": f"Reproduce core results for {metadata.get('title', paper_id)}.",
                "datasets": self.paper_store.extract_datasets(experiments),
                "metrics": self.paper_store.extract_metrics(experiments),
                "steps": [
                    "Prepare the listed datasets and preprocessing scripts.",
                    "Run the strongest available baseline.",
                    "Run the target method under matched decoding and retrieval settings.",
                    "Compare metrics and inspect failure cases.",
                ],
            },
        }

    def _verify_claim_with_sources(self, arguments):
        claim = arguments["claim"]
        paper_ids = arguments["paper_ids"]
        claim_terms = self.paper_store._terms(claim)
        evidence = []
        for paper_id in paper_ids:
            paper = self.paper_store.get_paper(paper_id)
            if not paper:
                continue
            text = " ".join((paper.get("sections") or {}).values())
            overlap = len(claim_terms & self.paper_store._terms(text))
            if overlap:
                evidence.append({"paper_id": paper_id, "overlap_terms": overlap})
        return {"status": "ok", "supported": bool(evidence), "evidence": evidence}

    @staticmethod
    def _paper_not_found(paper_id):
        return {
            "status": "error",
            "error_type": "paper_not_found",
            "message": f"Paper not found: {paper_id}",
        }
