"""Evaluation protocol configuration and benchmark manifest loader."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMMON_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_ID = "AntResearch/Human-Venus"

DATA = Path(
    os.environ.get("HUMAN_VENUS_EVAL_DATA_ROOT", str(ROOT / "datasets" / "manifests"))
)
HUMANMME_ROOT = Path(
    os.environ.get("HUMAN_VENUS_HUMANMME_ROOT", str(ROOT / "datasets" / "Human-MME"))
)

_CONTRACTS = {
    "video_holmes": {
        "modality": "visual_only_no_audio_ASR_external_subtitles",
        "sampler": "fixed_uniform_floor",
        "frames": 64,
        "fps": 2.0,
        "max_frames": 64,
        "min_pixels": 112896,
        "max_pixels": 401408,
        "total_pixel_coupling": False,
        "source": "original_media_and_original_temporal_bounds",
        "generation": {"max_new_tokens": 128, "do_sample": False, "num_beams": 1},
        "prompt": "direct_single_choice_no_required_CoT",
        "primary_metric": "project_unambiguous_choice_accuracy",
    },
    "videomme": {
        "modality": "visual_only_no_audio_ASR_external_subtitles",
        "sampler": "legacy_2fps_uniform_floor",
        "frames": 32,
        "fps": 2.0,
        "max_frames": 64,
        "min_pixels": 112896,
        "max_pixels": 200704,
        "total_pixel_coupling": False,
        "source": "original_media_and_original_temporal_bounds",
        "generation": {"max_new_tokens": 128, "do_sample": False, "num_beams": 1},
        "prompt": "direct_single_choice_no_required_CoT",
        "primary_metric": "project_unambiguous_choice_accuracy",
    },
    "mvbench": {
        "modality": "visual_only_no_audio_ASR_external_subtitles",
        "sampler": "fixed_uniform_floor",
        "frames": 32,
        "fps": 2.0,
        "max_frames": 32,
        "min_pixels": 112896,
        "max_pixels": 200704,
        "total_pixel_coupling": False,
        "source": "original_media_and_original_temporal_bounds",
        "generation": {"max_new_tokens": 128, "do_sample": False, "num_beams": 1},
        "prompt": "direct_single_choice_no_required_CoT",
        "primary_metric": "project_unambiguous_choice_accuracy",
    },
}

RENDER = {
    "contracts": _CONTRACTS,
    "core": ["video_holmes", "videomme", "mvbench"],
    "model": {
        "label": "Human-Venus",
        "adapter": "qwen35",
        "profile": "qwen35",
        "kind": "q35",
    },
    "benchmarks": {
        "human_mme_project_8D": {"prefix": "", "max_new_tokens": 1024},
        "perception_test": {"prefix": "", "max_new_tokens": 2048},
        "favor": {"prefix": "", "max_new_tokens": 8},
        "humanvbench": {"prefix": "", "max_new_tokens": 8},
        "haic": {"prefix": "", "max_new_tokens": 128},
        "humansense": {"prefix": "", "max_new_tokens": 128},
        "video_holmes": {"prefix": "", "max_new_tokens": 128},
        "mvbench": {"prefix": "", "max_new_tokens": 128},
        "intentbench": {"prefix": "", "max_new_tokens": 2048},
        "motionbench": {"prefix": "", "max_new_tokens": 128},
        "nextqa": {"prefix": "", "max_new_tokens": 8},
        "individua": {"prefix": "", "max_new_tokens": 256},
    },
    "denominators": {
        "individua": 5000,
        "humanvbench": 1923,
        "humansense": 3291,
        "motionbench": 4018,
        "favor": 8184,
        "haic": 2000,
        "nextqa": 8564,
        "intentbench": 2689,
        "mvbench": 4000,
        "perception_test": 19140,
        "video_holmes": 1837,
        "human_mme_project_8D": 19945,
    },
    "thinking": False,
    "interpolation_cap": 401408,
    "humanmme_extract": str(HUMANMME_ROOT),
}


def set_data_root(root: str | Path) -> None:
    """Override the directory containing benchmark JSONL manifests."""
    global DATA
    DATA = Path(root).expanduser().resolve()


def get_data_root() -> Path:
    """Return the active directory containing benchmark JSONL manifests."""
    return DATA


def set_humanmme_root(root: str | Path) -> None:
    """Override the extracted Human-MME benchmark root directory."""
    global HUMANMME_ROOT
    HUMANMME_ROOT = Path(root).expanduser().resolve()
    RENDER["humanmme_extract"] = str(HUMANMME_ROOT)


def get_humanmme_root() -> Path:
    """Return the active extracted Human-MME benchmark root directory."""
    return HUMANMME_ROOT


def get_config(root: str = "render") -> dict:
    """Return a copy of the active evaluation configuration."""
    cfg = copy.deepcopy(RENDER)
    cfg["humanmme_extract"] = str(HUMANMME_ROOT)
    return cfg


def path(benchmark: str, data_root: str | Path | None = None) -> Path:
    """Return the manifest JSONL path for a benchmark."""
    base = Path(data_root).expanduser().resolve() if data_root else DATA
    return base / f"{benchmark}.jsonl"


def _resolve_media_field(value: str, media_root: Path | None, manifest_dir: Path) -> str:
    p = Path(value)
    if p.is_absolute():
        return str(p)
    base = media_root if media_root is not None else manifest_dir
    return str((base / p).resolve())


def load(
    benchmark: str,
    data_root: str | Path | None = None,
    media_root: str | Path | None = None,
) -> list[dict]:
    """Load a benchmark JSONL manifest and resolve relative media paths if needed."""
    manifest_path = path(benchmark, data_root=data_root)
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. "
            f"Pass --data-root or set HUMAN_VENUS_EVAL_DATA_ROOT to the directory "
            f"containing '{benchmark}.jsonl'. See evaluation/README.md for manifest schemas."
        )
    resolved_media_root = (
        Path(media_root).expanduser().resolve() if media_root is not None else None
    )
    manifest_dir = manifest_path.parent
    rows = []
    with manifest_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            for field in ("video", "source_media"):
                if isinstance(row.get(field), str) and row[field]:
                    row[field] = _resolve_media_field(
                        row[field], resolved_media_root, manifest_dir
                    )
            rows.append(row)
    return rows
