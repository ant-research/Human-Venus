"""Individua benchmark prompt formatting and multimodal input preparation."""
from __future__ import annotations

import json
import os
from pathlib import Path

from PIL import Image

from video_sampling import Qwen2VLPlugin

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Individua"

TASK_MAX_NEW_TOKENS = {
    "single_choice": 16,
    "focused_caption": 256,
    "temporal_localization": 64,
}


def prompt(row: dict) -> str:
    """Format an Individua question using the exact evaluated task prompts."""
    q = row["question"]
    tt = row["task_type"]
    if tt == "single_choice":
        opts = "\n".join(f"({x['label']}) {x['text']}" for x in row["options"])
        return (
            f"Inspect the visual input carefully.\n"
            f"Question: {q}\n"
            f"Options:\n{opts}\n"
            f"Answer with only the option letter."
        )
    if tt == "focused_caption":
        return (
            "Inspect the visual input carefully and answer the focused question. "
            "Identify persons and objects only by the labels visible in the input "
            "(for example P1 or O1). Return one JSON object with keys caption and atoms. "
            "caption is a concise answer; atoms is a list of short, independent atomic facts "
            "using the same visible labels. Do not add facts not visible.\n"
            "Question: " + q
        )
    return (
        "Inspect the video and localize the requested event in seconds. "
        "Return only one JSON object with numeric keys start and end, where 0 <= start <= end.\n"
        "Question: " + q
    )


def prepare_individua_item(processor, row: dict, media_path: str | Path):
    """Build processor tensors for a single Individua item and resolved media file."""
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    from transformers.video_utils import VideoMetadata

    path = Path(media_path)
    text = prompt(row)
    is_image = path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    if is_image:
        im = Image.open(path).convert("RGB")
        content = [dict(type="image", image="frozen-pil-image"), dict(type="text", text=text)]
        wire = processor.apply_chat_template(
            [dict(role="user", content=content)],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        batch = processor(text=[wire], images=[im], padding=True, return_tensors="pt")
        return batch, dict(frames=1), text

    helper = Qwen2VLPlugin()
    v = helper._regularize_videos(
        [str(path)],
        video_fps=2.0,
        video_maxlen=32,
        image_max_pixels=112896,
        image_min_pixels=4096,
    )
    frames = []
    ids = list(v["frames_indices"][0])
    for f in v["videos"][0]:
        h, w = smart_resize(f.height, f.width, factor=28, min_pixels=4096, max_pixels=112896)
        frames.append(f.convert("RGB").resize((w, h), Image.Resampling.BICUBIC))
    wire = processor.apply_chat_template(
        [
            dict(
                role="user",
                content=[
                    dict(type="video", video="frozen-pil-sequence"),
                    dict(type="text", text=text),
                ],
            )
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    batch = processor(
        text=[wire],
        images=None,
        videos=[frames],
        video_metadata=[VideoMetadata(total_num_frames=len(frames), fps=2.0, frames_indices=ids)],
        do_sample_frames=False,
        padding=True,
        return_tensors="pt",
    )
    return batch, dict(frames=len(frames)), text


class Individua:
    def __init__(self, processor, media_root=None):
        self.processor = processor
        self.items = [json.loads(l) for l in (DATA / "data/questions.jsonl").open(encoding="utf-8")]
        assert len(self.items) == len({x["id"] for x in self.items}) == 5000
        default_media = (
            os.environ.get("INDIVIDUA_MEDIA_ROOT")
            or os.environ.get("IC_INDIVIDUA_MEDIA_ROOT")
            or str(ROOT.parent / "Individua-data")
        )
        self.media_root = Path(media_root or default_media).expanduser().resolve()
        self.media = {
            r["package_path"]: r
            for r in json.loads((DATA / "data/media.json").read_text(encoding="utf-8"))["media"]
        }

    def prepare(self, index: int):
        row = self.items[index]
        refs = row["media"]
        assert len(refs) == 1
        reference = Path(refs[0])
        if reference.is_absolute() or ".." in reference.parts or refs[0] not in self.media:
            raise ValueError("Invalid public media reference: " + refs[0])
        path = (self.media_root / reference).resolve()
        if not path.is_relative_to(self.media_root):
            raise ValueError("Media reference escapes its root")
        if not path.is_file():
            raise FileNotFoundError(
                "Prepare Individua media with Individua/prepare.py and set --media-root: "
                + str(path)
            )
        return prepare_individua_item(self.processor, row, path)
