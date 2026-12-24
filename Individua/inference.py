"""Resumable model-agnostic inference on public Individua items."""
import argparse
import importlib
import json
import os
import sys
sys.dont_write_bytecode = True
from pathlib import Path

from evaluate import read_rows, description_atoms


def resolve_media(root, reference):
    path = Path(reference)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Media paths must be relative without traversal")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("Media reference escapes root")
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return str(resolved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parent / "data/questions.jsonl")
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--adapter", required=True, help="module:function")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = read_rows(args.manifest)
    seen = set()
    permitted = {"id", "dimension", "subtask", "task_type", "question", "options", "media"}
    for row in rows:
        if set(row) - permitted:
            raise ValueError("Non-public fields in input manifest")
        key = row.get("id")
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("Invalid or duplicate public item ID")
        seen.add(key)
    done = set()
    if args.output.exists():
        for p in read_rows(args.output):
            key = p.get("id")
            if key not in seen or key in done:
                raise ValueError("Unknown/duplicate ID in resume file")
            done.add(key)
    module, function = args.adapter.rsplit(":", 1)
    predict = getattr(importlib.import_module(module), function)
    with args.output.open("a", encoding="utf-8") as stream:
        for row in rows:
            if row["id"] in done:
                continue
            paths = [resolve_media(args.media_root, p) for p in row["media"]]
            result = predict(row, paths)
            if not isinstance(result, dict) or "id" in result:
                raise ValueError("Adapter must return a prediction dict without ID")
            kind = row["task_type"]
            fields = {"single_choice": {"choice"}, "focused_caption": {"caption", "atoms"},
                      "temporal_localization": {"start", "end"}}[kind]
            if set(result) - fields or not result:
                raise ValueError("Unexpected adapter output fields")
            if kind == "focused_caption":
                result = {**result, "atoms": description_atoms(result)}
            stream.write(json.dumps({"id": row["id"], **result}, ensure_ascii=False, allow_nan=False)+"\n")
            stream.flush()
            os.fsync(stream.fileno())
            print(row["id"], flush=True)


if __name__ == "__main__":
    main()
