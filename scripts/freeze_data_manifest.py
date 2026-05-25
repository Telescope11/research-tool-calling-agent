import argparse
import hashlib
import json
from pathlib import Path


DEFAULT_PATTERNS = [
    "data/paper_list.csv",
    "data/paper_metadata.jsonl",
    "data/parse_errors.jsonl",
    "data/sft/*.jsonl",
    "data/dpo/*.jsonl",
    "data/eval/*.jsonl",
    "data/parsed_papers/*.json",
]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(patterns=None):
    files = []
    for pattern in patterns or DEFAULT_PATTERNS:
        files.extend(sorted(Path().glob(pattern)))
    rows = []
    for path in sorted(set(files)):
        if path.is_file():
            rows.append({"path": str(path).replace("\\", "/"), "bytes": path.stat().st_size, "sha256": sha256(path)})
    return {"files": rows, "file_count": len(rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="outputs/data_manifest.json")
    args = parser.parse_args()
    manifest = build_manifest()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"file_count": manifest["file_count"], "output": args.output}, ensure_ascii=False))


if __name__ == "__main__":
    main()
