import json
import shutil
import unittest
from pathlib import Path


class TrainingEntrypointsTest(unittest.TestCase):
    def test_load_training_config_resolves_relative_paths(self):
        from training.common import load_training_config

        tmp = Path.cwd() / ".tmp_tests" / "training_config"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            (tmp / "train.jsonl").write_text("", encoding="utf-8")
            (tmp / "valid.jsonl").write_text("", encoding="utf-8")
            config_path = tmp / "config.yaml"
            config_path.write_text(
                "\n".join(
                    [
                        "model_name_or_path: Qwen/Qwen2.5-7B-Instruct",
                        "train_file: train.jsonl",
                        "validation_file: valid.jsonl",
                        "output_dir: outputs/sft",
                        "learning_rate: 0.00002",
                    ]
                ),
                encoding="utf-8",
            )

            config = load_training_config(config_path)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        self.assertEqual(config["train_file"], str(tmp / "train.jsonl"))
        self.assertEqual(config["validation_file"], str(tmp / "valid.jsonl"))
        self.assertEqual(config["output_dir"], str(tmp / "outputs" / "sft"))
        self.assertEqual(config["learning_rate"], 0.00002)

    def test_format_sft_example_serializes_tool_calls_and_observations(self):
        from training.train_sft import format_sft_example

        row = {
            "messages": [
                {"role": "user", "content": "Summarize Self-RAG."},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"name": "extract_method_sections", "arguments": {"paper_id": "self-rag-2023"}}
                    ],
                },
                {"role": "tool", "name": "extract_method_sections", "content": "Self-RAG uses reflection tokens."},
                {"role": "assistant", "content": "Use evidence only."},
            ]
        }

        text = format_sft_example(row)

        self.assertIn("<tool_call>", text)
        self.assertIn('"paper_id": "self-rag-2023"', text)
        self.assertIn("<tool_response name=\"extract_method_sections\">", text)
        self.assertIn("Use evidence only.", text)

    def test_format_sft_example_accepts_json_tool_call_rows(self):
        from training.train_sft import format_sft_example

        row = {
            "format": "tool_call_json",
            "prompt": "Return only a JSON array.\nUser query: Summarize Self-RAG.\n",
            "completion": '[{"name": "search_paper", "arguments": {"query": "Self-RAG"}}]',
        }

        text = format_sft_example(row)

        self.assertTrue(text.startswith("Return only a JSON array."))
        self.assertIn('"name": "search_paper"', text)
        self.assertTrue(text.endswith("<|end|>"))

    def test_resolve_model_path_uses_cached_snapshot_for_offline_remote_model(self):
        from training.common import resolve_model_path

        calls = []

        def fake_snapshot_download(**kwargs):
            calls.append(kwargs)
            return "/cache/models/qwen-snapshot"

        resolved = resolve_model_path(
            "Qwen/Qwen2.5-7B-Instruct",
            local_files_only=True,
            snapshot_download_fn=fake_snapshot_download,
        )

        self.assertEqual(resolved, "/cache/models/qwen-snapshot")
        self.assertEqual(calls[0]["repo_id"], "Qwen/Qwen2.5-7B-Instruct")
        self.assertTrue(calls[0]["local_files_only"])

    def test_filter_kwargs_for_callable_drops_unsupported_arguments(self):
        from training.common import filter_kwargs_for_callable

        def target(required, optional=1):
            return required + optional

        filtered = filter_kwargs_for_callable(target, {"required": 1, "optional": 2, "unknown": 3})

        self.assertEqual(filtered, {"required": 1, "optional": 2})

    def test_format_dpo_example_preserves_prompt_chosen_and_rejected(self):
        from training.train_dpo import format_dpo_example

        row = {
            "prompt": "Summarize Self-RAG.",
            "chosen": json.dumps({"evidence": {"method": "Self-RAG uses reflection tokens."}}),
            "rejected": "Unsupported answer.",
            "source_paper_id": "self-rag-2023",
        }

        formatted = format_dpo_example(row)

        self.assertEqual(formatted["prompt"], "Summarize Self-RAG.")
        self.assertTrue(formatted["chosen"].startswith("\n"))
        self.assertTrue(formatted["rejected"].startswith("\n"))
        self.assertIn("reflection tokens", formatted["chosen"])
        self.assertIn("Unsupported answer.", formatted["rejected"])

    def test_format_dpo_example_allows_explicit_empty_completion_prefix(self):
        from training.train_dpo import format_dpo_example

        row = {
            "prompt": "Return JSON only.\n\nAssistant:\n",
            "chosen": '[{"name": "search_paper", "arguments": {"query": "Self-RAG"}}]',
            "rejected": "[]",
            "completion_prefix": "",
        }

        formatted = format_dpo_example(row)

        self.assertEqual(formatted["prompt"], "Return JSON only.\n\nAssistant:\n")
        self.assertTrue(formatted["chosen"].startswith("["))
        self.assertEqual(formatted["rejected"], "[]")


if __name__ == "__main__":
    unittest.main()
