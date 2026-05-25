import argparse
import inspect
import json
from pathlib import Path

import yaml


PATH_KEYS = {
    "train_file",
    "validation_file",
    "output_dir",
    "model_name_or_path",
    "reference_model_name_or_path",
}


def load_training_config(config_path):
    config_path = Path(config_path)
    base_dir = config_path.parent.parent if config_path.parent.name == "configs" else config_path.parent
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    for key in PATH_KEYS:
        value = config.get(key)
        if not isinstance(value, str) or _looks_like_remote_model(value):
            continue
        candidate_from_cwd = Path(value)
        candidate_from_config = base_dir / value
        if candidate_from_cwd.exists():
            config[key] = str(candidate_from_cwd)
        else:
            config[key] = str(candidate_from_config)
    return config


def load_jsonl(path, limit=None):
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def add_common_train_args(parser):
    parser.add_argument("--config", required=True)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--valid-limit", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def dependency_report(modules):
    report = {}
    for module in modules:
        try:
            imported = __import__(module)
            report[module] = {"ok": True, "version": getattr(imported, "__version__", "")}
        except Exception as exc:
            report[module] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return report


def raise_for_missing_dependencies(modules):
    report = dependency_report(modules)
    missing = [f"{name}: {info['error']}" for name, info in report.items() if not info["ok"]]
    if missing:
        raise RuntimeError("Missing training dependencies: " + " | ".join(missing))
    return report


def resolve_model_path(model_name_or_path, local_files_only=False, snapshot_download_fn=None):
    if not local_files_only or not _looks_like_remote_model(model_name_or_path):
        return model_name_or_path
    if snapshot_download_fn is None:
        from huggingface_hub import snapshot_download

        snapshot_download_fn = snapshot_download
    return snapshot_download_fn(repo_id=model_name_or_path, local_files_only=True)


def filter_kwargs_for_callable(callable_obj, kwargs):
    signature = inspect.signature(callable_obj)
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values()):
        return dict(kwargs)
    return {key: value for key, value in kwargs.items() if key in signature.parameters}


def save_adapter_status(output_dir, payload):
    write_json(Path(output_dir) / "training_status.json", payload)


def positive_int_or_none(value):
    return value if value and value > 0 else None


def _looks_like_remote_model(value):
    return "/" in value and not value.startswith((".", "/", "data/", "outputs/")) and not Path(value).exists()
