import json
import shutil
import unittest
import uuid
from pathlib import Path

from scripts.run_demo_cases import main


class DemoCasesTest(unittest.TestCase):
    def setUp(self):
        root = Path.cwd() / ".tmp_tests" / f"{self._testMethodName}_{uuid.uuid4().hex}"
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True, exist_ok=True)
        self.tmp_root = root
        parsed = root / "parsed_papers"
        parsed.mkdir(exist_ok=True)
        self.metadata = root / "paper_metadata.jsonl"
        self.cases = root / "demo_cases.json"
        self.output_dir = root / "outputs"
        self.summary = root / "summary.md"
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
                        "method": "Self-RAG uses reflection tokens to decide retrieval and critique evidence.",
                        "experiments": "Experiments use PopQA and PubHealth with accuracy.",
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        self.cases.write_text(
            json.dumps(
                [
                    {
                        "id": "self-rag-method",
                        "title": "Self-RAG method",
                        "query": "How does Self-RAG decide when to retrieve?",
                        "planner": "heuristic",
                    }
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        self.parsed = parsed

    def tearDown(self):
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    def test_run_demo_cases_writes_case_outputs_and_markdown_summary(self):
        exit_code = main(
            [
                "--cases",
                str(self.cases),
                "--metadata",
                str(self.metadata),
                "--parsed-dir",
                str(self.parsed),
                "--output-dir",
                str(self.output_dir),
                "--summary-md",
                str(self.summary),
            ]
        )

        self.assertEqual(exit_code, 0)
        case_output = self.output_dir / "self-rag-method.json"
        self.assertTrue(case_output.exists())
        result = json.loads(case_output.read_text(encoding="utf-8"))
        self.assertEqual(result["case_id"], "self-rag-method")
        self.assertEqual(result["status"], "ok")
        self.assertIn("reflection tokens", result["answer"])
        summary = self.summary.read_text(encoding="utf-8")
        self.assertIn("Self-RAG method", summary)
        self.assertIn("self-rag-method.json", summary)


if __name__ == "__main__":
    unittest.main()
