from collections import Counter
import re


def normalize_tool_call(call):
    if not isinstance(call, dict):
        return None
    name = call.get("name")
    arguments = call.get("arguments")
    if not isinstance(name, str) or not isinstance(arguments, dict):
        return None
    return {"name": name, "arguments": arguments}


def evaluate_tool_calls(predicted, gold):
    predicted_norm = [normalize_tool_call(call) for call in predicted]
    gold_norm = [normalize_tool_call(call) for call in gold]
    if any(call is None for call in predicted_norm) or any(call is None for call in gold_norm):
        return {
            "format_valid": 0.0,
            "tool_selection_accuracy": 0.0,
            "argument_f1": 0.0,
        }
    pred_names = Counter(call["name"] for call in predicted_norm)
    gold_names = Counter(call["name"] for call in gold_norm)
    matched_tools = sum((pred_names & gold_names).values())
    total_tools = max(sum(gold_names.values()), 1)
    arg_scores = []
    for gold_call in gold_norm:
        for pred_call in predicted_norm:
            if pred_call["name"] == gold_call["name"]:
                arg_scores.append(argument_f1(pred_call["arguments"], gold_call["arguments"]))
                break
    return {
        "format_valid": 1.0,
        "tool_selection_accuracy": matched_tools / total_tools,
        "argument_f1": sum(arg_scores) / len(arg_scores) if arg_scores else 0.0,
    }


def argument_f1(predicted, gold):
    pred_items = _flatten_arguments(predicted)
    gold_items = _flatten_arguments(gold)
    if not pred_items and not gold_items:
        return 1.0
    if not pred_items or not gold_items:
        return 0.0
    pred_counts = Counter(pred_items)
    gold_counts = Counter(gold_items)
    true_positive = sum((pred_counts & gold_counts).values())
    precision = true_positive / sum(pred_counts.values())
    recall = true_positive / sum(gold_counts.values())
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _flatten_arguments(value, prefix=""):
    if isinstance(value, dict):
        items = []
        for key, child in sorted(value.items()):
            child_prefix = f"{prefix}.{key}" if prefix else key
            items.extend(_flatten_arguments(child, child_prefix))
        return items
    if isinstance(value, list):
        items = []
        for child in value:
            items.extend(_flatten_arguments(child, prefix))
        return items
    return [(prefix, str(value).strip().lower())]


def evaluate_text_quality(prediction, eval_item):
    text = (
        prediction.get("final_response")
        or prediction.get("raw_response")
        or prediction.get("response")
        or ""
    )
    required_claims = eval_item.get("required_claims") or []
    required_sections = eval_item.get("required_sections") or []
    claim_support = _claim_support_rate(text, required_claims)
    plan_completeness = _section_coverage(text, required_sections)
    hallucination_flag = 1.0 if _has_hallucination_markers(text, required_claims) else 0.0
    return {
        "claim_support_rate": claim_support,
        "plan_completeness": plan_completeness,
        "hallucination_flag": hallucination_flag,
    }


def _claim_support_rate(text, claims):
    if not claims:
        return 0.0
    lower = text.lower()
    matched = 0
    for claim in claims:
        keywords = _keywords(claim)
        if keywords and sum(1 for keyword in keywords if keyword in lower) / len(keywords) >= 0.55:
            matched += 1
    return matched / len(claims)


def _section_coverage(text, sections):
    if not sections:
        return 0.0
    lower = text.lower()
    aliases = {
        "datasets": ["dataset", "data", "benchmark"],
        "metrics": ["metric", "accuracy", "f1", "em", "exact match", "rouge"],
        "baselines": ["baseline", "compare", "comparison"],
        "steps": ["step", "run", "reproduce", "train", "evaluate"],
        "method": ["method", "approach", "introduce", "propose"],
    }
    covered = 0
    for section in sections:
        terms = aliases.get(section, [section])
        if any(term in lower for term in terms):
            covered += 1
    return covered / len(sections)


def _has_hallucination_markers(text, claims):
    lower = text.lower()
    overconfident = [
        "best on all",
        "proves",
        "guaranteed",
        "no further verification",
        "state-of-the-art on every",
    ]
    return any(marker in lower for marker in overconfident) and not claims


def _keywords(text):
    stop = {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "uses",
        "using",
    }
    return [
        token
        for token in re.findall(r"[a-z0-9][a-z0-9-]+", text.lower())
        if token not in stop and len(token) > 2
    ][:12]
