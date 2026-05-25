import json
import shutil
import unittest
from pathlib import Path

from scripts.run_research_agent import main


class ResearchAgentCliTest(unittest.TestCase):
    def setUp(self):
        root = Path.cwd() / ".tmp_tests" / self._testMethodName
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True, exist_ok=True)
        self.tmp_root = root
        parsed = root / "parsed_papers"
        parsed.mkdir(exist_ok=True)
        self.metadata = root / "paper_metadata.jsonl"
        self.output = root / "agent_output.json"
        self.metadata.write_text(
            json.dumps(
                {
                    "paper_id": "self-rag-2023",
                    "title": "Self-RAG: Learning to Retrieve, Generate, and Critique",
                    "year": 2023,
                    "topic": "RAG",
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
                    "title": "Self-RAG",
                    "abstract": "Self-RAG retrieves on demand.",
                    "sections": {
                        "method": "The method uses reflection tokens.",
                        "experiments": "Experiments use PopQA with accuracy.",
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        self.parsed = parsed

    def tearDown(self):
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    def test_cli_writes_json_output_with_heuristic_planner(self):
        exit_code = main(
            [
                "--query",
                "Summarize the method of Self-RAG.",
                "--planner",
                "heuristic",
                "--metadata",
                str(self.metadata),
                "--parsed-dir",
                str(self.parsed),
                "--output-json",
                str(self.output),
            ]
        )

        self.assertEqual(exit_code, 0)
        result = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(result["query"], "Summarize the method of Self-RAG.")
        self.assertIn("reflection tokens", result["answer"])


if __name__ == "__main__":
    unittest.main()
