import json
import shutil
import unittest
from pathlib import Path

from agent.tool_executor import ToolExecutor
from tools.paper_store import PaperStore


class ToolExecutorTest(unittest.TestCase):
    def setUp(self):
        root = Path.cwd() / ".tmp_tests" / self._testMethodName
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True, exist_ok=True)
        self.tmp_root = root
        parsed = root / "parsed_papers"
        parsed.mkdir(exist_ok=True)
        metadata = root / "paper_metadata.jsonl"
        metadata.write_text(
            json.dumps(
                {
                    "paper_id": "self-rag-2023",
                    "title": "Self-RAG: Learning to Retrieve, Generate, and Critique",
                    "year": 2023,
                    "topic": "RAG",
                    "code_url": "https://github.com/AkariAsai/self-rag",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        (parsed / "self-rag-2023.json").write_text(
            json.dumps(
                {
                    "paper_id": "self-rag-2023",
                    "title": "Self-RAG: Learning to Retrieve, Generate, and Critique",
                    "abstract": "Self-RAG trains a model to retrieve and critique its generations.",
                    "sections": {
                        "method": "The method introduces reflection tokens for retrieval and critique.",
                        "experiments": "Experiments report PopQA, TriviaQA, and PubHealth with EM and accuracy.",
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        self.store = PaperStore(metadata_path=metadata, parsed_dir=parsed)
        self.executor = ToolExecutor(self.store)

    def tearDown(self):
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    def test_search_paper_returns_matching_metadata(self):
        result = self.executor.execute("search_paper", {"query": "Self-RAG retrieval"})

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["papers"][0]["paper_id"], "self-rag-2023")
        self.assertIn("Self-RAG", result["papers"][0]["title"])

    def test_extract_experiment_settings_returns_datasets_and_metrics(self):
        result = self.executor.execute(
            "extract_experiment_settings", {"paper_id": "self-rag-2023"}
        )

        self.assertEqual(result["status"], "ok")
        self.assertIn("PopQA", result["datasets"])
        self.assertIn("EM", result["metrics"])
        self.assertIn("Experiments", result["evidence"])

    def test_unknown_tool_returns_structured_error(self):
        result = self.executor.execute("missing_tool", {})

        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_type"], "unknown_tool")


if __name__ == "__main__":
    unittest.main()
