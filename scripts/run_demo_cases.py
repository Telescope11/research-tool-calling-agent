import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.run_research_agent import build_agent


def load_cases(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_case(case, args):
    planner = case.get("planner") or args.planner
    agent_args = SimpleNamespace(
        metadata=args.metadata,
        parsed_dir=args.parsed_dir,
        planner=planner,
        model=args.model,
        adapter=case.get("adapter") or args.adapter,
        local_files_only=args.local_files_only,
        max_new_tokens=args.max_new_tokens,
    )
    result = build_agent(agent_args).run(case["query"])
    status = "ok" if any(item.get("status") == "ok" for item in result["observations"]) else "error"
    return {
        "case_id": case["id"],
        "title": case.get("title", case["id"]),
        "status": status,
        **result,
    }


def write_summary(results, output_dir, summary_path):
    lines = [
        "# Research Agent Demo Case Pack",
        "",
        "This pack contains fixed, reproducible examples for showing the Research Agent pipeline: query -> tool calls -> local paper observations -> evidence-grounded answer.",
        "",
        "Current best checkpoint for model-planner demos:",
        "",
        "`outputs/dpo-toolcall-hardnegative-smoke5-qwen2_5-7b-lora`",
        "",
        "## Eval v2 Snapshot",
        "",
        "| Model | Tool Selection | Argument F1 | Format Valid | Plan Completeness |",
        "|---|---:|---:|---:|---:|",
        "| Base_v2 | 0.6550 | 0.0300 | 1.0000 | 0.6825 |",
        "| SFT_hardnegative_v2 | 0.7050 | 0.2300 | 1.0000 | 0.6525 |",
        "| DPO_toolcall_smoke5_v2 | 0.7050 | 0.2450 | 1.0000 | 0.6625 |",
        "",
        "## Cases",
        "",
        "| Case | Status | Tool Calls | Output |",
        "|---|---|---:|---|",
    ]
    for result in results:
        output_name = f"{result['case_id']}.json"
        lines.append(
            f"| {result['title']} | {result['status']} | {len(result['tool_calls'])} | "
            f"`{Path(output_dir).name}/{output_name}` |"
        )
    lines.extend(
        [
            "",
            "## Run",
            "",
            "```bash",
            "python3 -m scripts.run_demo_cases \\",
            "  --cases data/demo_cases.json \\",
            "  --planner heuristic \\",
            "  --output-dir outputs/demo_case_pack \\",
            "  --summary-md docs/demo_case_pack.md",
            "```",
            "",
            "Adapter-backed single-case model planner demo:",
            "",
            "```bash",
            "CUDA_VISIBLE_DEVICES=0 python3 -m scripts.run_research_agent \\",
            "  --planner model \\",
            "  --local-files-only \\",
            "  --adapter outputs/dpo-toolcall-hardnegative-smoke5-qwen2_5-7b-lora \\",
            "  --query \"Generate a reproduction plan for Self-RAG on one A100.\" \\",
            "  --output-json outputs/research_agent_model_self_rag_plan.json",
            "```",
            "",
            "## What To Show",
            "",
            "Each JSON file contains the query, predicted tool calls, canonicalized paper ids, tool observations, and final evidence-grounded answer. In interviews, use this to explain how the model's tool-call behavior is connected to the local RAG evidence layer.",
        ]
    )
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    Path(summary_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="data/demo_cases.json")
    parser.add_argument("--metadata", default="data/paper_metadata.jsonl")
    parser.add_argument("--parsed-dir", default="data/parsed_papers")
    parser.add_argument("--output-dir", default="outputs/demo_cases")
    parser.add_argument("--summary-md", default="docs/demo_case_pack.md")
    parser.add_argument("--planner", choices=["heuristic", "model"], default="heuristic")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for case in load_cases(args.cases):
        result = run_case(case, args)
        (output_dir / f"{case['id']}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        results.append(result)
    write_summary(results, output_dir, args.summary_md)
    print(json.dumps({"cases": len(results), "output_dir": str(output_dir)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
