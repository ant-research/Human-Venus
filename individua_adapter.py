"""Human-Venus adapter for Individua/inference.py.

Usage:
    PYTHONPATH=. HUMAN_VENUS_MODEL=AntResearch/Human-Venus \\
      python Individua/inference.py \\
      --media-root /path/to/Individua-data \\
      --adapter individua_adapter:predict \\
      --output outputs/individua_predictions.jsonl

Environment variables:
    HUMAN_VENUS_MODEL            HF repo ID or local path (default: AntResearch/Human-Venus)
    HUMAN_VENUS_DTYPE            auto | bfloat16 | float16 | float32 (default: auto)
    HUMAN_VENUS_DEVICE           cuda:0 | auto (default: cuda:0)
    HUMAN_VENUS_LOCAL_FILES_ONLY Set to 1 for offline cache-only loading (default: 0)
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent
COMMON = ROOT / "evaluation/_common"
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))

from config import DEFAULT_MODEL_ID  # noqa: E402
from individua import TASK_MAX_NEW_TOKENS, prepare_individua_item  # noqa: E402
from individua_scoring import parse_choice, parse_nonchoice  # noqa: E402
from model_loader import generate, load_model  # noqa: E402

_STATE: dict[str, Any] = {"model": None, "processor": None}


def _get_model():
    if _STATE["model"] is None:
        model_id = os.environ.get("HUMAN_VENUS_MODEL", DEFAULT_MODEL_ID)
        dtype = os.environ.get("HUMAN_VENUS_DTYPE", "auto")
        device = os.environ.get("HUMAN_VENUS_DEVICE", "cuda:0")
        local_only = os.environ.get("HUMAN_VENUS_LOCAL_FILES_ONLY", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        model, processor = load_model(
            model_id, device=device, dtype=dtype, local_files_only=local_only
        )
        _STATE["model"] = model
        _STATE["processor"] = processor
    return _STATE["model"], _STATE["processor"]


def predict(item: dict[str, Any], media_paths: list[str]) -> dict[str, Any]:
    """Run Human-Venus on one public Individua item and return a validated prediction dict."""
    if len(media_paths) != 1:
        raise ValueError(f"Expected exactly 1 media path per Individua item, got {len(media_paths)}")
    model, processor = _get_model()
    batch, _info, _prompt = prepare_individua_item(processor, item, media_paths[0])
    task_type = item["task_type"]
    max_new_tokens = TASK_MAX_NEW_TOKENS[task_type]
    text, _ids, _routes = generate(model, processor, batch, max_new_tokens=max_new_tokens)

    if task_type == "single_choice":
        allowed = "".join(str(opt["label"]).upper() for opt in item["options"])
        parsed, valid, _route = parse_choice(text, allowed)
        choice = parsed.get("choice", "").strip().upper()
        if not valid or not choice:
            choice = str(item["options"][0]["label"]).upper()
        return {"choice": choice}

    if task_type == "focused_caption":
        parsed, _valid, _route = parse_nonchoice(item, text)
        caption = str(parsed.get("caption") or text.strip() or "No description.")
        atoms = parsed.get("atoms") or [caption]
        return {"caption": caption, "atoms": atoms}

    if task_type == "temporal_localization":
        parsed, valid, _route = parse_nonchoice(item, text)
        start = parsed.get("start")
        end = parsed.get("end")
        if not valid or start is None or end is None:
            return {"start": 0.0, "end": 0.01}
        start_f = max(0.0, float(start))
        end_f = float(end)
        if end_f <= start_f:
            end_f = start_f + 0.01
        return {"start": start_f, "end": end_f}

    raise ValueError(f"Unsupported Individua task_type: {task_type!r}")
