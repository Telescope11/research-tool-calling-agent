import json
import shutil
import unittest
from pathlib import Path

from scripts.build_dpo_data import build_pairs, build_tool_call_preference_pairs
from scripts.build_eval_data import build_eval_rows
from scripts.build_sft_data import build_examples, build_tool_call_json_examples
from scripts.compare_eval_reports import build_comparison
from scripts.evidence_utils import select_evidence
from scripts.audit_evidence import audit_papers
from scripts.pretrain_readiness import build_readiness_report
from scripts.run_base_inference import (
    check_inference_dependencies,
    extract_tool_calls_from_text,
    build_prompt,
    resolve_model_path,
)
from evaluation.metrics import argument_f1, evaluate_text_quality, evaluate_tool_calls
from scripts.parse_papers import split_sections
from scripts.validate_sft_data import validate_sft_file


class ValidationAndMetricsTest(unittest.TestCase):
    def test_validate_sft_file_rejects_unknown_tool(self):
        tmp = Path.cwd() / ".tmp_tests" / "validate_sft"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            path = tmp / "train.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "id": "bad-1",
                        "messages": [
                            {"role": "user", "content": "Find Self-RAG"},
                            {
                                "role": "assistant",
                                "tool_calls": [
                                    {"name": "not_a_tool", "arguments": {"query": "Self-RAG"}}
                                ],
                            },
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            errors = validate_sft_file(path)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        self.assertEqual(len(errors), 1)
        self.assertIn("unknown tool", errors[0].message)

    def test_validate_sft_file_accepts_tool_observation_final_answer(self):
        tmp = Path.cwd() / ".tmp_tests" / "validate_sft_tool_observation"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            path = tmp / "train.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "id": "ok-1",
                        "messages": [
                            {"role": "user", "content": "Summarize Self-RAG"},
                            {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "name": "extract_method_sections",
                                        "arguments": {"paper_id": "self-rag-2023"},
                                    }
                                ],
                            },
                            {
                                "role": "tool",
                                "name": "extract_method_sections",
                                "content": "Self-RAG introduces reflection tokens.",
                            },
                            {"role": "assistant", "content": "Self-RAG uses reflection tokens."},
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            errors = validate_sft_file(path)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        self.assertEqual(errors, [])

    def test_validate_sft_file_accepts_tool_call_json_rows(self):
        tmp = Path.cwd() / ".tmp_tests" / "validate_sft_tool_json"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            path = tmp / "train.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "id": "ok-json-1",
                        "format": "tool_call_json",
                        "prompt": "Return only a JSON array.\nUser query: Summarize Self-RAG.\n",
                        "completion": json.dumps(
                            [{"name": "search_paper", "arguments": {"query": "Self-RAG"}}],
                            ensure_ascii=False,
                        ),
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            errors = validate_sft_file(path)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        self.assertEqual(errors, [])

    def test_evaluate_tool_calls_counts_order_insensitive_matches(self):
        gold = [
            {"name": "search_paper", "arguments": {"query": "Self-RAG"}},
            {"name": "extract_method_sections", "arguments": {"paper_id": "self-rag-2023"}},
        ]
        predicted = [
            {"name": "extract_method_sections", "arguments": {"paper_id": "self-rag-2023"}},
            {"name": "search_paper", "arguments": {"query": "Self-RAG"}},
        ]

        scores = evaluate_tool_calls(predicted, gold)

        self.assertEqual(scores["tool_selection_accuracy"], 1.0)
        self.assertEqual(scores["format_valid"], 1.0)

    def test_argument_f1_scores_partial_argument_overlap(self):
        predicted = {"paper_id": "self-rag-2023", "aspects": ["method", "training"]}
        gold = {"paper_id": "self-rag-2023", "aspects": ["method", "experiments"]}

        score = argument_f1(predicted, gold)

        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)

    def test_evaluate_text_quality_scores_claims_and_plan_sections(self):
        item = {
            "required_claims": ["Self-RAG introduces reflection tokens"],
            "required_sections": ["datasets", "metrics", "steps"],
        }
        prediction = {
            "final_response": "Self-RAG introduces reflection tokens. Datasets: PopQA. Metrics: EM. Steps: run retrieval and compare."
        }

        scores = evaluate_text_quality(prediction, item)

        self.assertEqual(scores["claim_support_rate"], 1.0)
        self.assertEqual(scores["plan_completeness"], 1.0)
        self.assertEqual(scores["hallucination_flag"], 0.0)

    def test_split_sections_recognizes_numbered_paper_headings(self):
        text = """
        Abstract
        This paper studies retrieval augmented generation.

        1 Introduction
        Intro text.

        2 Method
        We introduce a retrieval critic.

        3 Experiments
        We evaluate on PopQA using EM.

        4 Limitations
        The setup is compute intensive.
        """

        sections = split_sections(text)

        self.assertIn("retrieval critic", sections["method"])
        self.assertIn("PopQA", sections["experiments"])
        self.assertIn("compute intensive", sections["limitations"])

    def test_build_dpo_pairs_include_parsed_paper_evidence(self):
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
                    "experiments": "The experiments evaluate PopQA and PubHealth using Accuracy.",
                }
            }
        }

        pairs = build_pairs(metadata, parsed)

        self.assertIn("reflection tokens", pairs[0]["chosen"])
        self.assertIn("PopQA", pairs[0]["chosen"])
        self.assertEqual(pairs[0]["source_paper_id"], "self-rag-2023")

    def test_build_tool_call_preference_pairs_prefer_correct_json_calls(self):
        metadata = [
            {
                "paper_id": "self-rag-2023",
                "title": "Self-RAG",
                "topic": "RAG",
            }
        ]

        pairs = build_tool_call_preference_pairs(metadata)

        self.assertEqual(pairs[0]["rejection_type"], "missing_or_wrong_tool_use")
        self.assertIn("Return only a JSON array", pairs[0]["prompt"])
        self.assertIn('"name": "search_paper"', pairs[0]["chosen"])
        self.assertIn('"paper_id": "self-rag-2023"', pairs[0]["chosen"])
        self.assertIn('"paper_id": "unknown"', pairs[0]["rejected"])

    def test_build_eval_rows_include_required_claims_from_parsed_paper(self):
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
                    "experiments": "The experiments evaluate PopQA and PubHealth using Accuracy.",
                }
            }
        }

        rows = build_eval_rows(metadata, parsed)

        self.assertTrue(rows[0]["required_claims"])
        self.assertIn("reflection tokens", rows[0]["required_claims"][0])
        self.assertIn("PopQA", " ".join(rows[1]["required_claims"]))

    def test_build_sft_examples_include_tool_observation_when_evidence_exists(self):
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
                    "experiments": "The experiments evaluate PopQA and PubHealth using Accuracy.",
                }
            }
        }

        examples = build_examples(metadata, parsed)
        method_example = examples[0]

        self.assertEqual(method_example["messages"][2]["role"], "tool")
        self.assertIn("reflection tokens", method_example["messages"][2]["content"])
        self.assertEqual(method_example["messages"][3]["role"], "assistant")

    def test_build_tool_call_json_examples_use_eval_style_prompt_without_exact_eval_query(self):
        metadata = [
            {
                "paper_id": "self-rag-2023",
                "title": "Self-RAG",
                "topic": "RAG",
            }
        ]

        examples = build_tool_call_json_examples(metadata)

        method = examples[0]
        self.assertEqual(method["format"], "tool_call_json")
        self.assertIn("Return only a JSON array", method["prompt"])
        self.assertNotIn("What is the core method of Self-RAG?", method["prompt"])
        self.assertIn('"name": "search_paper"', method["completion"])
        self.assertIn('"paper_id": "self-rag-2023"', method["completion"])

    def test_select_evidence_falls_back_to_full_text_when_section_is_too_short(self):
        parsed = {
            "flare-2023": {
                "sections": {
                    "method": "probability tokens.",
                },
                "full_text": (
                    "Introduction. Active retrieval augmented generation studies when to retrieve. "
                    "Method. FLARE iteratively predicts upcoming sentences and triggers retrieval "
                    "when the model confidence is low, using retrieved documents to regenerate the answer. "
                    "Experiments evaluate retrieval-heavy QA tasks with exact match and F1."
                ),
            }
        }

        evidence = select_evidence(parsed, "flare-2023", "method")

        self.assertIn("triggers retrieval", evidence)
        self.assertGreater(len(evidence), 80)

    def test_audit_papers_flags_short_and_url_heavy_evidence(self):
        parsed = {
            "short-paper": {
                "sections": {"method": "short", "experiments": "tiny"},
                "full_text": "short tiny",
            },
            "url-paper": {
                "sections": {
                    "method": "http://a.example http://b.example author@example.com code https://repo.example "
                    "This method evidence is long enough but dominated by links and contact details.",
                    "experiments": "Experiments evaluate PopQA using EM with a baseline.",
                },
                "full_text": "",
            },
        }

        rows = audit_papers(parsed, core_paper_ids={"short-paper"})

        by_id = {(row["paper_id"], row["section"]): row for row in rows}
        self.assertIn("short_evidence", by_id[("short-paper", "method")]["issues"])
        self.assertIn("core_paper_issue", by_id[("short-paper", "method")]["issues"])
        self.assertIn("url_or_email_heavy", by_id[("url-paper", "method")]["issues"])

    def test_build_readiness_report_marks_thresholds(self):
        summary = {
            "sft_train": 135,
            "sft_with_tool_observation": 86,
            "dpo_train": 90,
            "dpo_with_evidence": 43,
            "eval": 100,
            "eval_with_claims": 96,
        }
        report = build_readiness_report(summary, bad_core_evidence_count=0, base_report_exists=True)

        self.assertTrue(report["ready_for_training"])
        self.assertEqual(report["checks"]["sft_observation_coverage"]["status"], "pass")
        self.assertEqual(report["checks"]["base_report_exists"]["status"], "pass")

    def test_extract_tool_calls_from_text_parses_json_array(self):
        text = """
        Here is the plan:
        [
          {"name": "search_paper", "arguments": {"query": "Self-RAG"}},
          {"name": "extract_method_sections", "arguments": {"paper_id": "self-rag-2023"}}
        ]
        """

        calls = extract_tool_calls_from_text(text)

        self.assertEqual(calls[0]["name"], "search_paper")
        self.assertEqual(calls[1]["arguments"]["paper_id"], "self-rag-2023")

    def test_build_prompt_contains_available_tools_and_json_contract(self):
        item = {"query": "What is Self-RAG?"}

        prompt = build_prompt(item)

        self.assertIn("Available tools", prompt)
        self.assertIn("Return only a JSON array", prompt)
        self.assertIn("What is Self-RAG?", prompt)

    def test_check_inference_dependencies_requires_peft_for_adapter(self):
        calls = []

        def fake_import(name):
            calls.append(name)
            return object()

        check_inference_dependencies(adapter_path="outputs/sft", import_fn=fake_import)

        self.assertIn("torch", calls)
        self.assertIn("transformers", calls)
        self.assertIn("peft", calls)

    def test_resolve_model_path_uses_cached_snapshot_when_offline(self):
        calls = []

        def fake_snapshot_download(**kwargs):
            calls.append(kwargs)
            return "/cache/qwen"

        resolved = resolve_model_path(
            "Qwen/Qwen2.5-7B-Instruct",
            local_files_only=True,
            snapshot_download_fn=fake_snapshot_download,
        )

        self.assertEqual(resolved, "/cache/qwen")
        self.assertEqual(calls[0]["repo_id"], "Qwen/Qwen2.5-7B-Instruct")
        self.assertTrue(calls[0]["local_files_only"])

    def test_build_comparison_keeps_metric_order_and_model_names(self):
        comparison = build_comparison(
            [
                ("Base", {"tool_selection_accuracy": 0.7, "argument_f1": 0.2, "format_valid": 1.0}),
                ("SFT", {"tool_selection_accuracy": 0.8, "argument_f1": 0.3, "format_valid": 1.0}),
            ]
        )

        self.assertEqual(comparison["models"][0]["name"], "Base")
        self.assertEqual(comparison["models"][1]["metrics"]["argument_f1"], 0.3)


if __name__ == "__main__":
    unittest.main()
