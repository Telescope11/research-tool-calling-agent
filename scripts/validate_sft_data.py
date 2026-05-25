import argparse
import json
from dataclasses import dataclass
from pathlib import Path


KNOWN_TOOLS = {
    "search_paper",
    "get_paper_metadata",
    "extract_method_sections",
    "extract_experiment_settings",
    "compare_papers",
    "search_code_repo",
    "generate_reproduction_plan",
    "verify_claim_with_sources",
}


@dataclass
class ValidationError:
    line_number: int
    message: str


def validate_sft_file(path):
    path = Path(path)
    errors = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(ValidationError(line_number, f"invalid json: {exc}"))
                continue
            errors.extend(_validate_row(row, line_number))
    return errors


def _validate_row(row, line_number):
    errors = []
    if row.get("format") == "tool_call_json":
        return _validate_tool_call_json_row(row, line_number)
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return [ValidationError(line_number, "messages must contain user and assistant turns")]
    assistant_tool_turns = [
        message
        for message in messages
        if isinstance(message, dict)
        and message.get("role") == "assistant"
        and isinstance(message.get("tool_calls"), list)
        and message.get("tool_calls")
    ]
    if not assistant_tool_turns:
        errors.append(ValidationError(line_number, "at least one assistant turn must contain tool_calls"))
        return errors
    for turn_index, assistant in enumerate(assistant_tool_turns):
        for index, call in enumerate(assistant["tool_calls"]):
            name = call.get("name") if isinstance(call, dict) else None
            arguments = call.get("arguments") if isinstance(call, dict) else None
            if name not in KNOWN_TOOLS:
                errors.append(
                    ValidationError(
                        line_number,
                        f"unknown tool at assistant_tool_turns[{turn_index}].tool_calls[{index}]: {name}",
                    )
                )
            if not isinstance(arguments, dict):
                errors.append(
                    ValidationError(
                        line_number,
                        f"arguments must be object at assistant_tool_turns[{turn_index}].tool_calls[{index}]",
                    )
                )
    return errors


def _validate_tool_call_json_row(row, line_number):
    errors = []
    if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
        errors.append(ValidationError(line_number, "tool_call_json prompt must be non-empty"))
    try:
        calls = json.loads(row.get("completion", ""))
    except json.JSONDecodeError as exc:
        return [ValidationError(line_number, f"tool_call_json completion must be JSON: {exc}")]
    if not isinstance(calls, list) or not calls:
        return [ValidationError(line_number, "tool_call_json completion must be a non-empty list")]
    for index, call in enumerate(calls):
        name = call.get("name") if isinstance(call, dict) else None
        arguments = call.get("arguments") if isinstance(call, dict) else None
        if name not in KNOWN_TOOLS:
            errors.append(ValidationError(line_number, f"unknown tool at completion[{index}]: {name}"))
        if not isinstance(arguments, dict):
            errors.append(ValidationError(line_number, f"arguments must be object at completion[{index}]"))
    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    args = parser.parse_args()
    errors = validate_sft_file(args.path)
    for error in errors:
        print(f"{error.line_number}: {error.message}")
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
