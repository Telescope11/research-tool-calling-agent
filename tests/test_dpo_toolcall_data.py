import unittest

from scripts.build_dpo_toolcall_data import build_toolcall_dpo_rows, split_rows


class DpoToolcallDataTest(unittest.TestCase):
    def test_build_toolcall_dpo_rows_adds_stable_prompt_suffix_and_keeps_json_completion(self):
        rows = [
            {
                "id": "case-1",
                "prompt": "Return only JSON.",
                "chosen": '[{"name": "search_paper", "arguments": {"query": "Self-RAG"}}]',
                "rejected": "[]",
                "source_paper_id": "self-rag-2023",
            }
        ]

        built = build_toolcall_dpo_rows(rows)

        self.assertEqual(len(built), 1)
        self.assertTrue(built[0]["prompt"].endswith("\n\nAssistant:\n"))
        self.assertEqual(built[0]["completion_prefix"], "")
        self.assertTrue(built[0]["chosen"].startswith("["))
        self.assertEqual(built[0]["rejected"], "[]")

    def test_build_toolcall_dpo_rows_filters_non_json_tool_lists(self):
        rows = [
            {"id": "bad", "prompt": "p", "chosen": "not json", "rejected": "[]"},
            {"id": "good", "prompt": "p", "chosen": "[]", "rejected": "[]"},
        ]

        built = build_toolcall_dpo_rows(rows)

        self.assertEqual([row["id"] for row in built], ["good"])

    def test_split_rows_keeps_requested_validation_tail(self):
        train, valid = split_rows([{"id": str(i)} for i in range(5)], valid_size=2)

        self.assertEqual([row["id"] for row in train], ["0", "1", "2"])
        self.assertEqual([row["id"] for row in valid], ["3", "4"])


if __name__ == "__main__":
    unittest.main()
