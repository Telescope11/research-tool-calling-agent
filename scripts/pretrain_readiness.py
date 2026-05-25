import argparse
import json
from pathlib import Path


THRESHOLDS = {
    "sft_train": 135,
    "sft_with_tool_observation": 80,
    "dpo_train": 90,
    "dpo_with_evidence": 40,
    "eval": 100,
    "eval_with_claims": 90,
}


def build_readiness_report(summary, bad_core_evidence_count, base_report_exists):
    checks = {}
    for key, minimum in THRESHOLDS.items():
        value = int(summary.get(key, 0))
        checks[key if key != "sft_with_tool_observation" else "sft_observation_coverage"] = {
            "status": "pass" if value >= minimum else "fail",
            "value": value,
            "minimum": minimum,
        }
    checks["core_evidence_quality"] = {
        "status": "pass" if bad_core_evidence_count == 0 else "warn",
        "value": bad_core_evidence_count,
        "maximum": 0,
    }
    checks["base_report_exists"] = {
        "status": "pass" if base_report_exists else "fail",
        "value": bool(base_report_exists),
    }
    ready = all(check["status"] == "pass" for check in checks.values())
    return {"ready_for_training": ready, "checks": checks}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def count_bad_core_evidence(report_path):
    path = Path(report_path)
    if not path.exists():
        return 0
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "core_paper_issue" in row.get("issues", []):
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-json", default="outputs/data_summary.json")
    parser.add_argument("--bad-evidence-report", default="outputs/evidence/bad_evidence_report.jsonl")
    parser.add_argument("--base-report", default="outputs/eval/base_report.json")
    parser.add_argument("--output", default="outputs/pretrain_readiness.json")
    args = parser.parse_args()
    report = build_readiness_report(
        load_json(args.summary_json),
        bad_core_evidence_count=count_bad_core_evidence(args.bad_evidence_report),
        base_report_exists=Path(args.base_report).exists(),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["ready_for_training"] else 1)


if __name__ == "__main__":
    main()
