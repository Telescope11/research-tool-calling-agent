import unittest

from scripts.build_round2_data import merge_unique_rows


class Round2DataTest(unittest.TestCase):
    def test_merge_unique_rows_preserves_base_order_and_skips_duplicate_ids(self):
        base_rows = [
            {"id": "sft-1", "prompt": "base one"},
            {"id": "sft-2", "prompt": "base two"},
        ]
        hard_rows = [
            {"id": "sft-2", "prompt": "duplicate hard row"},
            {"id": "hard-1", "prompt": "hard one"},
        ]

        merged = merge_unique_rows(base_rows, hard_rows)

        self.assertEqual([row["id"] for row in merged], ["sft-1", "sft-2", "hard-1"])
        self.assertEqual(merged[1]["prompt"], "base two")


if __name__ == "__main__":
    unittest.main()
