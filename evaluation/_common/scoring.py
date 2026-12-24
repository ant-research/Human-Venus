"""Aggregate prediction shards and compute final benchmark scores."""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
COMMON = Path(__file__).resolve().parent
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))


def aggregate_main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--predictions", nargs="+", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    manifest_sha = hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest()
    refs = [json.loads(l) for l in Path(a.manifest).open(encoding="utf-8") if l.strip()]
    expected = {r["sample_key"] for r in refs}
    rows = {}
    for filename in a.predictions:
        for line in Path(filename).open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            assert r["manifest_sha256"] == manifest_sha
            key = r["sample_key"]
            assert key not in rows, key
            rows[key] = r
    assert set(rows) == expected, {
        "missing": len(expected - set(rows)),
        "extra": len(set(rows) - expected),
    }
    assert len({r["model"] for r in rows.values()}) == 1
    tasks = collections.defaultdict(list)
    for r in rows.values():
        tasks[r["task"]].append(int(r["score"]["correct"]))
    total_correct = sum(sum(v) for v in tasks.values())
    result = {
        "n": len(rows),
        "correct": total_correct,
        "accuracy_percent": 100 * total_correct / len(rows),
        "tasks": {
            k: {"n": len(v), "correct": sum(v), "accuracy_percent": 100 * sum(v) / len(v)}
            for k, v in tasks.items()
        },
        "parse_failures": sum(not r["score"]["parse_valid"] for r in rows.values()),
        "runtime_failures": sum(bool(r["runtime_error"]) for r in rows.values()),
        "manifest_sha256": manifest_sha,
    }
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


def suite_main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--benchmark",
        required=True,
        choices=[
            "humanvbench",
            "favor",
            "humansense",
            "nextqa",
            "human_mme_project_8D",
            "video_holmes",
            "mvbench",
            "perception_test",
            "intentbench",
        ],
    )
    p.add_argument("--data-root")
    p.add_argument("--predictions", nargs="+", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    import config

    if a.data_root:
        config.set_data_root(a.data_root)
    cat = [{"key": r["sample_key"]} for r in config.load(a.benchmark)]
    expected = {r["key"] for r in cat}
    rows = {}
    for pred_path in a.predictions:
        for line in Path(pred_path).open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            k = r["sample_key"]
            assert k not in rows, k
            assert r["benchmark"] == a.benchmark and not r["runtime_error"]
            rows[k] = r
    assert set(rows) == expected, dict(
        missing=len(expected - set(rows)), extra=len(set(rows) - expected)
    )
    rs = [rows[c["key"]] for c in cat]
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.benchmark == "human_mme_project_8D":
        src = ROOT / "evaluation/_common/humanmme_scoring.py"
        spec = importlib.util.spec_from_file_location("project8D", src)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        assert m.sha(m.SPEC) == m.SPEC_SHA
        variant = rs[0].get("model", "Human-Venus") if rs else "Human-Venus"
        sem = m.semantic_components({variant: rs})
        per, report = m.score_variant(variant, rs, sem)
        assert report["denominator"] == 19945
        fp = out.with_suffix(".per_record.jsonl")
        with fp.open("w", encoding="utf-8") as f:
            for r in per:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        result = dict(
            benchmark=a.benchmark,
            report=report,
            per_record_sha256=hashlib.sha256(fp.read_bytes()).hexdigest(),
        )
    else:
        tasks = collections.defaultdict(list)
        for r in rs:
            tasks[r["task"]].append(float(r["score"]["selected_score"]))
        total = math.fsum(math.fsum(v) for v in tasks.values())
        result = dict(
            benchmark=a.benchmark,
            n=len(rs),
            correct=total,
            score_percent=100 * total / len(rs),
            tasks={
                k: dict(n=len(v), score_percent=100 * math.fsum(v) / len(v))
                for k, v in tasks.items()
            },
            parse_invalid=sum(not r["score"]["parse_valid"] for r in rs),
            runtime_errors=0,
        )
    result["prediction_sha256"] = {
        str(pred_path): hashlib.sha256(Path(pred_path).read_bytes()).hexdigest()
        for pred_path in a.predictions
    }
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    if mode == "fixed-video":
        aggregate_main()
    elif mode == "suite":
        suite_main()
    else:
        raise SystemExit("expected fixed-video or suite")
