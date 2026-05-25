import json
import shutil
import unittest
from pathlib import Path

from agent.research_agent import HeuristicToolCallPlanner, ResearchAgent
from agent.tool_executor import ToolExecutor
from tools.paper_store import PaperStore


class ResearchAgentTest(unittest.TestCase):
    def setUp(self):
        root = Path.cwd() / ".tmp_tests" / self._testMethodName
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True, exist_ok=True)
        self.tmp_root = root
        parsed = root / "parsed_papers"
        parsed.mkdir(exist_ok=True)
        metadata = root / "paper_metadata.jsonl"
        metadata.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "paper_id": "self-rag-2023",
                            "title": "Self-RAG: Learning to Retrieve, Generate, and Critique",
                            "year": 2023,
                            "topic": "RAG",
                        },
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        {
                            "paper_id": "decoy-agent-2023",
                            "title": "A Decoy Agent Paper",
                            "year": 2023,
                            "topic": "Agent",
                        },
                        ensure_ascii=False,
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (parsed / "self-rag-2023.json").write_text(
            json.dumps(
                {
                    "paper_id": "self-rag-2023",
                    "title": "Self-RAG: Learning to Retrieve, Generate, and Critique",
                    "abstract": "Self-RAG trains a model to retrieve and critique generations.",
                    "sections": {
                        "method": "Self-RAG introduces reflection tokens for retrieval and critique.",
                        "experiments": "Experiments report PopQA and PubHealth with EM and accuracy.",
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (parsed / "decoy-agent-2023.json").write_text(
            json.dumps(
                {
                    "paper_id": "decoy-agent-2023",
                    "title": "A Decoy Agent Paper",
                    "abstract": "This paper discusses how agents decide when to retrieve memories and reflect.",
                    "sections": {
                        "method": "Agents retrieve memories, critique actions, and generate behavior.",
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        self.store = PaperStore(metadata_path=metadata, parsed_dir=parsed)

    def tearDown(self):
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    def test_agent_executes_planned_tools_and_returns_grounded_answer(self):
        agent = ResearchAgent(
            tool_executor=ToolExecutor(self.store),
            planner=HeuristicToolCallPlanner(self.store),
        )

        result = agent.run("How does Self-RAG decide when to retrieve?")

        self.assertEqual(result["query"], "How does Self-RAG decide when to retrieve?")
        self.assertGreaterEqual(len(result["tool_calls"]), 2)
        self.assertEqual(result["observations"][0]["status"], "ok")
        self.assertIn("reflection tokens", result["answer"])
        self.assertIn("self-rag-2023", result["answer"])

    def test_search_prioritizes_query_title_mentions_over_body_overlap(self):
        result = self.store.search("How does Self-RAG decide when to retrieve?", top_k=2)

        self.assertEqual(result[0]["paper_id"], "self-rag-2023")

    def test_search_prioritizes_short_title_entity_over_generic_body_terms(self):
        result = self.store.search("Summarize the core method of Self-RAG.", top_k=2)

        self.assertEqual(result[0]["paper_id"], "self-rag-2023")

    def test_agent_keeps_structured_errors_in_trace(self):
        class MissingPlanner:
            def predict(self, query):
                return [{"name": "extract_method_sections", "arguments": {"paper_id": "missing-paper"}}]

        agent = ResearchAgent(tool_executor=ToolExecutor(self.store), planner=MissingPlanner())

        result = agent.run("Summarize a missing paper.")

        self.assertEqual(result["observations"][0]["status"], "error")
        self.assertEqual(result["observations"][0]["error_type"], "paper_not_found")
        self.assertIn("could not retrieve", result["answer"].lower())

    def test_agent_resolves_noncanonical_paper_id_before_tool_execution(self):
        class AliasPlanner:
            def predict(self, query):
                return [
                    {
                        "name": "generate_reproduction_plan",
                        "arguments": {"paper_id": "Self-RAG", "constraints": {"gpu_type": "A100"}},
                    }
                ]

        agent = ResearchAgent(tool_executor=ToolExecutor(self.store), planner=AliasPlanner())

        result = agent.run("Generate a reproduction plan for Self-RAG on one A100.")

        self.assertEqual(result["tool_calls"][0]["arguments"]["paper_id"], "self-rag-2023")
        self.assertEqual(result["observations"][0]["status"], "ok")
        self.assertIn("Reproduction plan", result["answer"])

    def test_answer_synthesis_prefers_informative_sentence_over_noisy_header(self):
        class HeaderPlanner:
            def predict(self, query):
                return [{"name": "extract_method_sections", "arguments": {"paper_id": "self-rag-2023"}}]

        paper_path = self.tmp_root / "parsed_papers" / "self-rag-2023.json"
        paper = json.loads(paper_path.read_text(encoding="utf-8"))
        paper["sections"]["method"] = (
            "Preprint. SELF-RAG Akari Asai University of Washington arXiv:2310.11511. "
            "The method introduces reflection tokens that let the model decide when to retrieve "
            "and critique retrieved evidence before generating an answer."
        )
        paper_path.write_text(json.dumps(paper, ensure_ascii=False), encoding="utf-8")
        agent = ResearchAgent(tool_executor=ToolExecutor(self.store), planner=HeaderPlanner())

        result = agent.run("How does Self-RAG decide when to retrieve?")

        self.assertIn("reflection tokens", result["answer"])
        self.assertNotIn("University of Washington", result["answer"])

    def test_heuristic_planner_selects_reproduction_tools(self):
        planner = HeuristicToolCallPlanner(self.store)

        calls = planner.predict("Generate a reproduction plan for Self-RAG on one A100.")

        self.assertEqual(calls[-1]["name"], "generate_reproduction_plan")
        self.assertEqual(calls[-1]["arguments"]["paper_id"], "self-rag-2023")
        self.assertEqual(calls[-1]["arguments"]["constraints"]["compute"], "one A100")


if __name__ == "__main__":
    unittest.main()
