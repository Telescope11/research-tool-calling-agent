import argparse
import json
import re
from pathlib import Path


TOOL_CONTRACT = [
    {"name": "search_paper", "arguments": {"query": "string"}},
    {"name": "get_paper_metadata", "arguments": {"paper_id": "string"}},
    {"name": "extract_method_sections", "arguments": {"paper_id": "string"}},
    {"name": "extract_experiment_settings", "arguments": {"paper_id": "string"}},
    {"name": "compare_papers", "arguments": {"paper_ids": ["string"], "aspects": ["string"]}},
    {"name": "generate_reproduction_plan", "arguments": {"paper_id": "string", "constraints": {}}},
]


def build_prompt(item):
    return (
        "You are a research tool-calling agent. Choose the tools needed to answer the user query.\n"
        "Available tools:\n"
        f"{json.dumps(TOOL_CONTRACT, ensure_ascii=False, indent=2)}\n\n"
        "Return only a JSON array of tool calls. Each element must have name and arguments.\n"
        f"User query: {item['query']}\n"
    )


def extract_tool_calls_from_text(text):
    text = (text or "").strip()
    candidates = []
    if text.startswith("["):
        candidates.append(text)
    candidates.extend(re.findall(r"```(?:json)?\s*(\[.*?\])\s*```", text, flags=re.S))
    match = re.search(r"(\[\s*\{.*?\}\s*\])", text, flags=re.S)
    if match:
        candidates.append(match.group(1))
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            calls = []
            for call in parsed:
                if isinstance(call, dict) and isinstance(call.get("name"), str) and isinstance(call.get("arguments"), dict):
                    calls.append({"name": call["name"], "arguments": call["arguments"]})
            return calls
    return []


def load_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def check_inference_dependencies(adapter_path="", import_fn=__import__):
    missing = []
    modules = ["torch", "transformers"]
    if adapter_path:
        modules.append("peft")
    for module in modules:
        try:
            import_fn(module)
        except Exception as exc:
            missing.append(f"{module}: {type(exc).__name__}: {exc}")
    if missing:
        raise RuntimeError(
            "Missing inference dependencies. Install torch and transformers in the project environment. "
            + " | ".join(missing)
        )


def resolve_model_path(model_name_or_path, local_files_only=False, snapshot_download_fn=None):
    if not local_files_only or not _looks_like_remote_model(model_name_or_path):
        return model_name_or_path
    if snapshot_download_fn is None:
        from huggingface_hub import snapshot_download

        snapshot_download_fn = snapshot_download
    return snapshot_download_fn(repo_id=model_name_or_path, local_files_only=True)


def run_inference(
    eval_path,
    output_path,
    model_name,
    limit=None,
    max_new_tokens=256,
    local_files_only=False,
    adapter_path="",
):
    check_inference_dependencies(adapter_path=adapter_path)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if adapter_path:
        from peft import PeftModel

    rows = load_jsonl(eval_path)
    if limit:
        rows = rows[:limit]
    model_path = resolve_model_path(model_name, local_files_only=local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=local_files_only,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    outputs = []
    for item in rows:
        prompt = build_prompt(item)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                pad_token_id=tokenizer.eos_token_id,
            )
        raw = tokenizer.decode(generated[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True)
        outputs.append(
            {
                "id": item["id"],
                "predicted_tool_calls": extract_tool_calls_from_text(raw),
                "raw_response": raw,
            }
        )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in outputs) + ("\n" if outputs else ""),
        encoding="utf-8",
    )
    return len(outputs)


def _looks_like_remote_model(value):
    return "/" in value and not value.startswith((".", "/", "data/", "outputs/")) and not Path(value).exists()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", default="data/eval/eval.jsonl")
    parser.add_argument("--output", default="outputs/predictions/base_outputs.jsonl")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--adapter", default="")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        check_inference_dependencies()
        print(json.dumps({"status": "ok", "model": args.model}, ensure_ascii=False))
        return
    count = run_inference(
        args.eval,
        args.output,
        args.model,
        limit=args.limit or None,
        max_new_tokens=args.max_new_tokens,
        local_files_only=args.local_files_only,
        adapter_path=args.adapter,
    )
    print(json.dumps({"predictions": count, "output": args.output}, ensure_ascii=False))


if __name__ == "__main__":
    main()
