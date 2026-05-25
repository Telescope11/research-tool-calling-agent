import argparse
import json
from pathlib import Path

from agent.research_agent import HeuristicToolCallPlanner, ModelToolCallPlanner, ResearchAgent
from agent.tool_executor import ToolExecutor
from tools.paper_store import PaperStore


def build_agent(args):
    store = PaperStore(metadata_path=args.metadata, parsed_dir=args.parsed_dir)
    if args.planner == "model":
        planner = ModelToolCallPlanner(
            model_name=args.model,
            adapter_path=args.adapter,
            local_files_only=args.local_files_only,
            max_new_tokens=args.max_new_tokens,
        )
    else:
        planner = HeuristicToolCallPlanner(store)
    return ResearchAgent(tool_executor=ToolExecutor(store), planner=planner)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--metadata", default="data/paper_metadata.jsonl")
    parser.add_argument("--parsed-dir", default="data/parsed_papers")
    parser.add_argument("--planner", choices=["heuristic", "model"], default="model")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--output-json", default="")
    args = parser.parse_args(argv)

    result = build_agent(args).run(args.query)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output_json:
        output = Path(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
