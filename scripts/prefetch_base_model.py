import argparse
import json
import os
from pathlib import Path


def prefetch_model(model_name, cache_dir=None, local_dir=None, revision=None, max_workers=4):
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        raise RuntimeError(f"huggingface_hub is not available: {type(exc).__name__}: {exc}") from exc

    kwargs = {
        "repo_id": model_name,
        "revision": revision,
        "max_workers": max_workers,
        "resume_download": True,
    }
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    if local_dir:
        kwargs["local_dir"] = local_dir
    path = snapshot_download(**kwargs)
    return Path(path)


def check_model_loadable(model_name, local_files_only=True):
    try:
        from transformers import AutoConfig, AutoTokenizer
    except Exception as exc:
        raise RuntimeError(f"transformers is not available: {type(exc).__name__}: {exc}") from exc

    AutoConfig.from_pretrained(model_name, trust_remote_code=True, local_files_only=local_files_only)
    AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, local_files_only=local_files_only)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--cache-dir", default=os.environ.get("HF_HUB_CACHE", ""))
    parser.add_argument("--local-dir", default="")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--output", default="outputs/model_prefetch_status.json")
    args = parser.parse_args()

    if args.check_only:
        check_model_loadable(args.local_dir or args.model, local_files_only=True)
        status = {"status": "ok", "model": args.local_dir or args.model, "local_files_only": True}
    else:
        path = prefetch_model(
            args.model,
            cache_dir=args.cache_dir or None,
            local_dir=args.local_dir or None,
            revision=args.revision,
            max_workers=args.max_workers,
        )
        check_model_loadable(str(path), local_files_only=True)
        status = {"status": "ok", "model": args.model, "path": str(path)}

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(status, ensure_ascii=False))


if __name__ == "__main__":
    main()
