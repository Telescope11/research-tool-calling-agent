import json
import shutil
import unittest
from pathlib import Path

from scripts.analyze_prediction_errors import classify_prediction, compare_prediction_sets
from scripts.build_hard_negative_data import build_hard_negative_pairs


class ErrorAnalysisTest(unittest.TestCase):
    def test_classify_prediction_detects_missing_tool_and_wrong_argument(self):
        gold = [
            {"name": "search_paper", "arguments": {"query": "Self-RAG"}},
            {"name": "extract_method_sections", "arguments": {"paper_id": "self-rag-2023"}},
        ]
        predicted = [
            {"name": "search_paper", "arguments": {"query": "Self-RAG"}},
            {"name": "extract_method_sections", "arguments": {"paper_id": "unknown"}},
        ]

        result = classify_prediction(predicted, gold)

        self.assertFalse(result["exact_match"])
        self.assertIn("wrong_argument", result["error_types"])
        self.assertNotIn("missing_tool", result["error_types"])

    def test_compare_prediction_sets_marks_sft_fixed_base_error(self):
        eval_rows = [
            {
                "id": "self-rag-method",
                "query": "What is Self-RAG?",
                "gold_tool_calls": [{"name": "search_paper", "arguments": {"query": "Self-RAG"}}],
            }
        ]
        base_predictions = [
            {
                "id": "self-rag-method",
                "predicted_tool_calls": [{"name": "extract_method_sections", "arguments": {"paper_id": "unknown"}}],
            }
        ]
        sft_predictions = [
            {
                "id": "self-rag-method",
                "predicted_tool_calls": [{"name": "search_paper", "arguments": {"query": "Self-RAG"}}],
            }
        ]

        report = compare_prediction_sets(eval_rows, base_predictions, sft_predictions)

        self.assertEqual(report["summary"]["fixed_by_sft"], 1)
        self.assertEqual(report["summary"]["improved_by_sft"], 1)
        self.assertEqual(report["items"][0]["status"], "fixed_by_sft")

    def test_classify_prediction_marks_specific_argument_error_types(self):
        gold = [
            {
                "name": "generate_reproduction_plan",
                "arguments": {"paper_id": "self-rag-2023", "constraints": {"compute": "single A100"}},
            }
        ]
        predicted = [
            {
                "name": "generate_reproduction_plan",
                "arguments": {"paper_id": "unknown", "constraints": {}},
            }
        ]

        result = classify_prediction(predicted, gold)

        self.assertIn("wrong_argument", result["error_types"])
        self.assertIn("wrong_paper_id", result["error_types"])
        self.assertIn("wrong_constraints", result["error_types"])

    def test_build_hard_negative_pairs_uses_model_error_as_rejected(self):
        analysis = {
            "items": [
                {
                    "id": "self-rag-method",
                    "query": "What is Self-RAG?",
                    "gold_tool_calls": [{"name": "search_paper", "arguments": {"query": "Self-RAG"}}],
                    "sft_predicted_tool_calls": [
                        {"name": "search_paper", "arguments": {"query": "wrong"}}
                    ],
                    "sft": {"exact_match": False, "error_types": ["wrong_argument"]},
                    "status": "still_wrong",
                    "source_paper_id": "self-rag-2023",
                }
            ]
        }

        pairs = build_hard_negative_pairs(analysis)

        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["rejection_type"], "model_observed_wrong_argument")
        self.assertIn('"query": "Self-RAG"', pairs[0]["chosen"])
        self.assertIn('"query": "wrong"', pairs[0]["rejected"])


if __name__ == "__main__":
    unittest.main()
