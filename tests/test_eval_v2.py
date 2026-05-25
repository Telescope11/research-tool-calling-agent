import unittest

from scripts.build_eval_v2 import build_eval_v2_rows


class EvalV2Test(unittest.TestCase):
    def test_build_eval_v2_uses_heldout_query_templates(self):
        metadata = [
            {
                "paper_id": "self-rag-2023",
                "title": "Self-RAG",
                "topic": "RAG",
            }
        ]
        parsed = {
            "self-rag-2023": {
                "sections": {
                    "method": "Self-RAG introduces reflection tokens to decide retrieval and critique.",
                    "experiments": "Experiments evaluate PopQA and PubHealth using Accuracy.",
                }
            }
        }

        rows = build_eval_v2_rows(metadata, parsed)

        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["eval_version"] == "v2_heldout_query" for row in rows))
        self.assertTrue(all(row["source_paper_id"] == "self-rag-2023" for row in rows))
        queries = [row["query"] for row in rows]
        self.assertNotIn("What is the core method of Self-RAG?", queries)
        self.assertNotIn("Generate a reproduction plan for Self-RAG.", queries)
        self.assertEqual(rows[0]["gold_tool_calls"][0]["name"], "search_paper")
        self.assertEqual(rows[1]["gold_tool_calls"][-1]["name"], "generate_reproduction_plan")


if __name__ == "__main__":
    unittest.main()
