#!/usr/bin/env python3
"""Standalone inference CLI for Human-Venus (BF16 and FP8 checkpoints).

Supports single-image, multi-image, video, and text-only queries using the exact
preprocessing and deterministic decoding protocol used during evaluation.

Examples:
    # Single image
    python infer.py --image example.jpg --question "Describe the person's posture and action."

    # Multiple images
    python infer.py --image frame1.jpg frame2.jpg --question "Is this the same person in both images?"

    # Video (2 FPS, up to 32 frames)
    python infer.py --video clip.mp4 --question "What does the person do after picking up the cup?"

    # FP8 checkpoint
    python infer.py --model AntResearch/Human-Venus-FP8 --video clip.mp4 --question "..."
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parent
COMMON = ROOT / "evaluation/_common"
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))

from config import DEFAULT_MODEL_ID  # noqa: E402
from model_loader import generate, load_model  # noqa: E402
from video_sampling import Qwen2VLPlugin  # noqa: E402


def build_batch(
    processor,
    question: str,
    images: list[str] | None = None,
    video: str | None = None,
    fps: float = 2.0,
    max_frames: int = 32,
    max_pixels: int = 112896,
    min_pixels: int = 4096,
):
    """Prepare processor inputs for text, single/multi-image, or video queries."""
    if video:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
        from transformers.video_utils import VideoMetadata

        video_path = Path(video).expanduser().resolve()
        if not video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        helper = Qwen2VLPlugin()
        reg = helper._regularize_videos(
            [str(video_path)],
            video_fps=fps,
            video_maxlen=max_frames,
            image_max_pixels=max_pixels,
            image_min_pixels=min_pixels,
        )
        vp = processor.video_processor
        factor = int(vp.patch_size) * int(vp.merge_size)
        frames = []
        for frame in reg["videos"][0]:
            h, w = smart_resize(
                frame.height,
                frame.width,
                factor=factor,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )
            frames.append(frame.convert("RGB").resize((w, h), Image.Resampling.BICUBIC))
        indices = list(reg["frames_indices"][0])
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "input-video"},
                    {"type": "text", "text": question},
                ],
            }
        ]
        wire = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        prev_resize = vp.do_resize
        vp.do_resize = False
        try:
            batch = processor(
                text=[wire],
                images=None,
                videos=[frames],
                video_metadata=[
                    VideoMetadata(total_num_frames=len(frames), fps=fps, frames_indices=indices)
                ],
                do_sample_frames=False,
                padding=True,
                return_tensors="pt",
            )
        finally:
            vp.do_resize = prev_resize
        return batch, {"modality": "video", "frames": len(frames), "fps": fps}

    if images:
        pil_images = []
        content = []
        for img_path in images:
            p = Path(img_path).expanduser().resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Image file not found: {p}")
            pil_images.append(Image.open(p).convert("RGB"))
            content.append({"type": "image", "image": "input-image"})
        content.append({"type": "text", "text": question})
        wire = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        batch = processor(text=[wire], images=pil_images, padding=True, return_tensors="pt")
        return batch, {"modality": "image", "num_images": len(pil_images)}

    wire = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": question}]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    batch = processor(text=[wire], padding=True, return_tensors="pt")
    return batch, {"modality": "text"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with Human-Venus (BF16 / FP8).")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face repo ID or local checkpoint directory (default: {DEFAULT_MODEL_ID})",
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "bfloat16", "float16", "float32"],
        help="Weight dtype; 'auto' supports both BF16 and FP8 checkpoints (default: auto)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Target device such as 'cuda:0' or 'auto' (default: auto)",
    )
    media = parser.add_mutually_exclusive_group()
    media.add_argument("--image", nargs="+", help="One or more input image paths")
    media.add_argument("--video", help="Input video file path")
    parser.add_argument("--question", required=True, help="Question or instruction text")
    parser.add_argument("--fps", type=float, default=2.0, help="Video sampling FPS (default: 2.0)")
    parser.add_argument(
        "--max-frames", type=int, default=32, help="Maximum sampled video frames (default: 32)"
    )
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=112896,
        help="Max pixels per video frame (default: 112896; use 401408 for high-detail clips)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Max generated tokens")
    parser.add_argument("--seed", type=int, default=20260807, help="Random seed")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit a JSON object with output text, token count, and input metadata",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load model and processor strictly from local cache",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, processor = load_model(
        args.model,
        device=args.device,
        dtype=args.dtype,
        local_files_only=args.local_files_only,
    )
    batch, meta = build_batch(
        processor,
        args.question,
        images=args.image,
        video=args.video,
        fps=args.fps,
        max_frames=args.max_frames,
        max_pixels=args.max_pixels,
    )
    text, ids, _routes = generate(
        model, processor, batch, max_new_tokens=args.max_new_tokens, seed=args.seed
    )
    if args.json:
        print(
            json.dumps(
                {
                    "model": args.model,
                    "question": args.question,
                    "output": text,
                    "generated_token_count": len(ids),
                    **meta,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(text)


if __name__ == "__main__":
    main()
