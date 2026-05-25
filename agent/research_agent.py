import json
import re
from dataclasses import dataclass

from scripts.run_base_inference import build_prompt, extract_tool_calls_from_text, resolve_model_path


class HeuristicToolCallPlanner:
    """Deterministic planner for tests and CPU-only demos."""

    def __init__(self, paper_store):
        self.paper_store = paper_store

    def predict(self, query):
        paper = self._best_paper(query)
        if not paper:
            return [{"name": "search_paper", "arguments": {"query": query, "top_k": 3}}]
        paper_id = paper["paper_id"]
        lower = query.lower()
        if any(term in lower for term in ["reproduce", "reproduction", "replicate", "a100"]):
            return [
                {"name": "extract_experiment_settings", "arguments": {"paper_id": paper_id}},
                {
                    "name": "generate_reproduction_plan",
                    "arguments": {"paper_id": paper_id, "constraints": self._constraints(query)},
                },
            ]
        if any(term in lower for term in ["dataset", "metric", "experiment", "benchmark", "result"]):
            return [
                {"name": "search_paper", "arguments": {"query": query, "top_k": 3}},
                {"name": "extract_experiment_settings", "arguments": {"paper_id": paper_id}},
            ]
        return [
            {"name": "search_paper", "arguments": {"query": query, "top_k": 3}},
            {"name": "extract_method_sections", "arguments": {"paper_id": paper_id}},
        ]

    def _best_paper(self, query):
        matches = self.paper_store.search(query, top_k=1)
        return matches[0] if matches else None

    @staticmethod
    def _constraints(query):
        lower = query.lower()
        constraints = {}
        if "a100" in lower:
            constraints["compute"] = "one A100" if "one a100" in lower or "single a100" in lower else "A100"
        return constraints


class ModelToolCallPlanner:
    """Adapter-backed planner using the same prompt contract as offline eval."""

    def __init__(
        self,
        model_name="Qwen/Qwen2.5-7B-Instruct",
        adapter_path="",
        local_files_only=False,
        max_new_tokens=256,
    ):
        self.model_name = model_name
        self.adapter_path = adapter_path
        self.local_files_only = local_files_only
        self.max_new_tokens = max_new_tokens
        self._tokenizer = None
        self._model = None

    def predict(self, query):
        raw = self.generate_raw(query)
        return extract_tool_calls_from_text(raw)

    def generate_raw(self, query):
        self._load()
        import torch

        prompt = build_prompt({"query": query})
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        with torch.inference_mode():
            generated = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        return self._tokenizer.decode(
            generated[0][inputs["input_ids"].shape[-1] :],
            skip_special_tokens=True,
        )

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_path = resolve_model_path(self.model_name, local_files_only=self.local_files_only)
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=self.local_files_only,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=self.local_files_only,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        if self.adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.adapter_path)
        model.eval()
        self._tokenizer = tokenizer
        self._model = model


@dataclass
class ResearchAgent:
    tool_executor: object
    planner: object
    max_observation_chars: int = 900

    def run(self, query):
        tool_calls = self.planner.predict(query)
        tool_calls = [self._canonicalize_call(call) for call in tool_calls]
        observations = []
        for call in tool_calls:
            name = call.get("name", "")
            arguments = call.get("arguments") or {}
            observation = self.tool_executor.execute(name, arguments)
            observations.append({"tool": name, "arguments": arguments, **self._trim_observation(observation)})
        return {
            "query": query,
            "tool_calls": tool_calls,
            "observations": observations,
            "answer": self._synthesize_answer(query, observations),
        }

    def _canonicalize_call(self, call):
        normalized = {"name": call.get("name", ""), "arguments": dict(call.get("arguments") or {})}
        arguments = normalized["arguments"]
        if "paper_id" in arguments:
            arguments["paper_id"] = self._canonical_paper_id(arguments["paper_id"])
        if "paper_ids" in arguments and isinstance(arguments["paper_ids"], list):
            arguments["paper_ids"] = [self._canonical_paper_id(paper_id) for paper_id in arguments["paper_ids"]]
        return normalized

    def _canonical_paper_id(self, paper_id):
        if not isinstance(paper_id, str):
            return paper_id
        store = self.tool_executor.paper_store
        if store.get_metadata(paper_id):
            return paper_id
        matches = store.search(paper_id, top_k=1)
        return matches[0]["paper_id"] if matches else paper_id

    def _trim_observation(self, observation):
        trimmed = {}
        for key, value in observation.items():
            if isinstance(value, str):
                trimmed[key] = _clip(value, self.max_observation_chars)
            elif isinstance(value, dict):
                trimmed[key] = {
                    child_key: _clip(child_value, self.max_observation_chars)
                    if isinstance(child_value, str)
                    else child_value
                    for child_key, child_value in value.items()
                }
            else:
                trimmed[key] = value
        return trimmed

    def _synthesize_answer(self, query, observations):
        ok = [item for item in observations if item.get("status") == "ok"]
        if not ok:
            return "I could not retrieve supporting evidence for this query from the local paper corpus."
        lines = [f"Question: {query}", "", "Evidence-grounded answer:"]
        for item in ok:
            paper_id = item.get("paper_id") or _first_paper_id(item)
            if item.get("method"):
                lines.append(f"- [{paper_id}] Method evidence: {_focused_excerpt(item['method'], _method_keywords(query), 500)}")
            if item.get("evidence"):
                datasets = ", ".join(item.get("datasets") or []) or "not identified"
                metrics = ", ".join(item.get("metrics") or []) or "not identified"
                lines.append(
                    f"- [{paper_id}] Experiment evidence: datasets={datasets}; metrics={metrics}; "
                    f"{_focused_excerpt(item['evidence'], _experiment_keywords(query), 500)}"
                )
            if item.get("plan"):
                plan = item["plan"]
                steps = "; ".join(plan.get("steps") or [])
                lines.append(f"- [{paper_id}] Reproduction plan: {steps}")
            if item.get("papers"):
                titles = ", ".join(f"{paper['paper_id']} ({paper.get('title', '')})" for paper in item["papers"][:3])
                lines.append(f"- Search matched: {titles}")
        return "\n".join(lines)


def result_to_json(result):
    return json.dumps(result, ensure_ascii=False, indent=2)


def _first_paper_id(item):
    papers = item.get("papers") or []
    if papers:
        return papers[0].get("paper_id", "unknown")
    return item.get("arguments", {}).get("paper_id", "unknown")


def _clip(text, limit):
    text = " ".join((text or "").split())
    return text[:limit].rstrip() + ("..." if len(text) > limit else "")


def _focused_excerpt(text, keywords, limit):
    cleaned = " ".join((text or "").split())
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    candidates = []
    for sentence in sentences:
        if _looks_like_header(sentence):
            continue
        lower = sentence.lower()
        score = sum(1 for keyword in keywords if keyword in lower)
        if score:
            candidates.append((score, len(sentence), sentence))
    if candidates:
        return _clip(max(candidates, key=lambda item: (item[0], item[1]))[2], limit)
    return _clip(cleaned, limit)


def _looks_like_header(sentence):
    lower = sentence.lower()
    noisy_markers = ["university", "arxiv", "@", "preprint", "abstract"]
    return sum(1 for marker in noisy_markers if marker in lower) >= 2


def _method_keywords(query):
    base = ["method", "approach", "retrieve", "retrieval", "reflection", "critique", "decide"]
    return base + [token.lower() for token in re.findall(r"[A-Za-z][A-Za-z-]+", query or "") if len(token) > 4]


def _experiment_keywords(query):
    return ["experiment", "dataset", "benchmark", "metric", "accuracy", "f1", "baseline"] + _method_keywords(query)
