"""Shared Human-Venus evaluation command line across all 12 benchmarks."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
COMMON = ROOT / "evaluation/_common"
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))

import config


def main(benchmark: str) -> None:
    p = argparse.ArgumentParser(description=f"Human-Venus evaluation — {benchmark}")
    p.add_argument(
        "--model",
        default=config.DEFAULT_MODEL_ID,
        help=f"Hugging Face repo ID or local model directory (default: {config.DEFAULT_MODEL_ID})",
    )
    p.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "bfloat16", "float16", "float32"],
        help="Model weights dtype; use 'auto' for both BF16 and FP8 checkpoints (default: auto)",
    )
    p.add_argument(
        "--data-root",
        help="Directory containing benchmark JSONL manifests (default: HUMAN_VENUS_EVAL_DATA_ROOT or ./datasets/manifests)",
    )
    p.add_argument(
        "--media-root",
        help="Media root directory (Individua: prepared Individua-data; other benchmarks: optional root for relative media paths)",
    )
    p.add_argument(
        "--humanmme-root",
        help="Extracted Human-MME directory (default: HUMAN_VENUS_HUMANMME_ROOT or ./datasets/Human-MME)",
    )
    p.add_argument("--output", help="Output JSONL path (inference) or JSON/dir path (--score)")
    p.add_argument(
        "--device",
        default="cuda:0",
        help="Target device such as 'cuda:0' or 'auto' for multi-GPU sharding (default: cuda:0)",
    )
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, help="Optional cap on number of items to process")
    p.add_argument("--score", action="store_true", help="Aggregate prediction shards and compute scores")
    p.add_argument("--predictions", nargs="+", help="Prediction JSONL files to score with --score")
    p.add_argument(
        "--check-inputs",
        action="store_true",
        help="Validate manifest and media preprocessing on CPU without loading model weights",
    )
    p.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load model/processor strictly from local cache without network access",
    )
    a = p.parse_args()
    assert 0 <= a.shard_index < a.num_shards, "require 0 <= shard-index < num-shards"

    if a.data_root:
        config.set_data_root(a.data_root)
        os.environ["HUMAN_VENUS_EVAL_DATA_ROOT"] = str(config.get_data_root())
    if a.humanmme_root:
        config.set_humanmme_root(a.humanmme_root)
        os.environ["HUMAN_VENUS_HUMANMME_ROOT"] = str(config.get_humanmme_root())

    if a.score:
        assert a.output and a.predictions, "--score requires --output and --predictions"
        if benchmark in ["haic", "motionbench"]:
            command = [
                sys.executable,
                str(COMMON / "scoring.py"),
                "fixed-video",
                "--manifest",
                str(config.path(benchmark)),
                "--predictions",
                *a.predictions,
                "--output",
                a.output,
            ]
        elif benchmark == "individua":
            dest = Path(a.output)
            dest.mkdir(parents=True, exist_ok=True)
            raw = dest / "raw.jsonl"
            with raw.open("w", encoding="utf-8") as f:
                for name in a.predictions:
                    with open(name, encoding="utf-8") as source:
                        for line in source:
                            f.write(line)
            subprocess.run(
                [
                    sys.executable,
                    str(COMMON / "individua_scoring.py"),
                    "parse",
                    "--source",
                    str(raw),
                    "--public-manifest",
                    str(ROOT / "Individua/data/questions.jsonl"),
                    "--output",
                    str(dest / "predictions.jsonl"),
                ],
                check=True,
            )
            command = [
                sys.executable,
                str(COMMON / "individua_scoring.py"),
                "score",
                "--questions",
                str(ROOT / "Individua/data/questions.jsonl"),
                "--answers",
                str(ROOT / "Individua/data/answers.jsonl"),
                "--predictions",
                str(dest / "predictions.jsonl"),
                "--output",
                str(dest / "scores.json"),
            ]
        else:
            command = [
                sys.executable,
                str(COMMON / "scoring.py"),
                "suite",
                "--benchmark",
                benchmark,
                "--data-root",
                str(config.get_data_root()),
                "--predictions",
                *a.predictions,
                "--output",
                a.output,
            ]
            if benchmark == "human_mme_project_8D":
                os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.execvpe(command[0], command, os.environ)

    model_label = Path(str(a.model).rstrip("/")).name or "Human-Venus"

    if a.check_inputs:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(
            a.model, trust_remote_code=True, local_files_only=a.local_files_only
        )
        model = None
    else:
        assert a.output, "--output is required for inference"
        from model_loader import generate, load_model

        model, processor = load_model(
            a.model,
            device=a.device,
            dtype=a.dtype,
            local_files_only=a.local_files_only,
        )

    if benchmark in ["haic", "motionbench"]:
        from parsing import score_fixed_video as score_fn
        from preprocessing import prepare_fixed_video as prepare_fn

        manifest = config.path(benchmark)
        data = config.load(benchmark, media_root=a.media_root)
        manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
        keys = [r["sample_key"] for r in data]

        def get(i):
            batch, info = prepare_fn(processor, data[i])
            return (batch, info, data[i]["prompt"], 128)

        def grade(i, text):
            return score_fn(data[i], text)

    elif benchmark == "individua":
        from individua import Individua, TASK_MAX_NEW_TOKENS

        suite = Individua(processor, media_root=a.media_root)
        data = suite.items
        keys = [r["id"] for r in data]

        def get(i):
            batch, info, text = suite.prepare(i)
            return (batch, info, text, TASK_MAX_NEW_TOKENS[data[i]["task_type"]])

    else:
        from inputs import Suite

        suite = Suite(benchmark, processor, media_root=a.media_root)
        data = suite.catalog
        keys = [r["key"] for r in data]

        def get(i):
            batch, info, text = suite.prepare(i)
            return (batch, info, text, info["generation"]["max_new_tokens"])

        def grade(i, text):
            return suite.score(i, text)

    indices = [
        i
        for i, k in enumerate(keys)
        if (
            int(hashlib.sha256(k.encode()).hexdigest(), 16) % a.num_shards
            if benchmark == "individua"
            else i % a.num_shards
        )
        == a.shard_index
    ]
    if a.limit is not None:
        indices = indices[: a.limit]
    elif a.check_inputs:
        indices = indices[:1]

    if a.check_inputs:
        proof = []
        for i in indices:
            batch, info, prompt_text, budget = get(i)
            proof.append(dict(sample_key=keys[i], input_audit=info, max_new_tokens=budget))
            del batch
        result = dict(
            model=model_label,
            benchmark=benchmark,
            status="PASS",
            input_checks=len(proof),
            proofs=proof,
        )
        if a.output:
            Path(a.output).write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        print(json.dumps(result, ensure_ascii=False))
        return

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with out.open(encoding="utf-8") as existing:
            for line in existing:
                if line.strip():
                    rec = json.loads(line)
                    done.add(rec.get("sample_key", rec.get("id")))

    with out.open("a", encoding="utf-8") as f:
        for i in indices:
            key = keys[i]
            if key in done:
                continue
            start = time.time()
            batch, info, prompt_text, budget = get(i)
            seed = 215 if benchmark == "motionbench" else 20260807
            text, ids, routes = generate(model, processor, batch, budget, seed)
            r = dict(
                sample_key=key,
                benchmark=benchmark,
                index=i,
                model=model_label,
                prompt=prompt_text,
                output=text,
                inference=dict(info, enable_thinking=False),
                routing=routes,
                generated_token_ids=ids,
                generated_token_count=len(ids),
                length_cap_hit=len(ids) >= budget,
                runtime_error="",
                seconds=time.time() - start,
            )
            if benchmark == "individua":
                v = data[i]
                r.update(
                    id=key,
                    dimension=v["dimension"],
                    subtask=v["subtask"],
                    task_type=v["task_type"],
                    inference_audit=info,
                )
            else:
                r.update(task=data[i].get("task", "unknown"), score=grade(i, text))
                if benchmark in ["haic", "motionbench"]:
                    r.update(manifest_sha256=manifest_sha)
                else:
                    r.update(**suite.record_extra(i))
                if benchmark == "human_mme_project_8D":
                    r.update(
                        response=r["score"],
                        raw_output=text,
                        parse_valid=bool(r["score"]["parse_valid"]),
                        error="" if r["score"]["parse_valid"] else "parse_failure",
                        input_image_size=info["image_size"],
                        font_route=info["font_route"],
                        inference_audit=dict(
                            info, processor_input_ids=info["native_inputs"]["input_ids"]["shape"]
                        ),
                    )
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            print(json.dumps({"benchmark": benchmark, "index": i, "seconds": r["seconds"]}), flush=True)
