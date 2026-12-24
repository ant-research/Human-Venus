"""Human-MME static image rendering, question-bracket prompting, and response parsing."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from config import get_humanmme_root

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
)


def load_panel_font(size: int = 60) -> tuple[ImageFont.ImageFont, str]:
    """Load DejaVuSans or a standard system TrueType font, falling back to Pillow default."""
    env_font = os.environ.get("HUMANMME_FONT_PATH", "").strip()
    candidates = ([env_font] if env_font else []) + list(_FONT_CANDIDATES)
    for candidate in candidates:
        p = Path(candidate)
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size), f"truetype:{p.name}"
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size), "pillow_default_sized"
    except TypeError:
        return ImageFont.load_default(), "pillow_default"


FORMAT_INSTRUCTIONS = {
    "bbox": "Your answer should follow this format strictly: \n\nAnalyze: <your analysis>\nAnswer: [x1,y1,x2,y2]",
    "choice": "Your answer should follow this format strictly: \n\nAnalyze: <your analysis>\nAnswer: A/B/C/D",
    "blank": "Your answer should follow this format strictly: \n\nAnalyze: <your analysis>\nAnswer: <your final answer in a short and concise expression>",
    "tf_bbox": "Your answer should follow this format strictly: \n\nAnalyze: <your analysis>\nAnswer: [x1,y1,x2,y2], if no match, answer [-1,-1,-1,-1]",
    "tf_blank": "Your answer should follow this format strictly: \n\nAnalyze: <your analysis>\nAnswer: <your final answer in a short and concise expression>, if no match, answer unknown",
    "open_hoi": "Your answer should follow this format strictly: \n\nAnalyze: <your analysis>\nName: <name of the object>\nBox: [x1,y1,x2,y2]",
    "sequence": "Your answer should follow this format strictly, the sequence must be uniquely determined: \n\nAnalyze: <your analysis>\nFirst: A/B/C/D\nSecond: A/B/C/D\nThird: A/B/C/D\nFourth: A/B/C/D",
    "double_choice": "Your answer should follow this format strictly: \n\nAnalyze: <your analysis>\nPast: A/B/C/D\nFuture: A/B/C/D",
}

REG_ANALYSIS = re.compile(
    r"Analyze:\s*(.*?)\s*(Answer:|Name:|Box:|First:|Second:|Third:|Fourth:|Past:|Future:)",
    re.I | re.S,
)
REG_BBOX = re.compile(
    r"Answer:\s*\[?\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]\]?",
    re.I,
)
REG_NEGATIVE_BBOX = re.compile(
    r"Answer:\s*\[?\[\s*-1\s*,\s*-1\s*,\s*-1\s*,\s*-1\s*\]\]?", re.I
)
REG_CHOICE = re.compile(r"Answer:\s*([A-D])", re.I)
REG_BLANK = re.compile(r"Answer:\s*(.+)", re.I)
REG_HOI_NAME = re.compile(r"Name:\s*(.*?)\s*Box:", re.I | re.S)
REG_HOI_BOX = re.compile(
    r"Box:\s*\[?\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]\]?",
    re.I,
)
REG_FIELDS = {
    name: re.compile(f"{name}:\\s*([A-D])", re.I)
    for name in ("First", "Second", "Third", "Fourth", "Past", "Future")
}
BBOX_COLORS = {
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
    "yellow": (255, 255, 0),
    "white": (255, 255, 255),
}


def image_to_1080p(image: Image.Image, upscale: float = 1.0) -> Image.Image:
    width, height = image.size
    scale = min(1080 / min(width, height), 1920 / max(width, height), 1.0) * upscale
    return image.resize((int(width * scale), int(height * scale)))


class HumanMMEQuestion:
    def __init__(self, qa_path: Path, extract_root: Path):
        self.qa_path = qa_path
        self.extract_root = extract_root
        self.qa_data = json.loads(qa_path.read_text(encoding="utf-8"))
        self.relative_path = qa_path.parent.relative_to(extract_root).as_posix()
        self.q_type = self.qa_data["type"]
        self.q_img_msg, self.q_text_msg = self.qa_data["question"]
        self.a_type = self.qa_data["answer"]["type"]
        if self.a_type not in FORMAT_INSTRUCTIONS:
            raise ValueError(f"unsupported answer type {self.a_type!r}: {qa_path}")
        self.a_obj = self.qa_data["answer"].get("data", self.qa_data["answer"].get("answer"))
        self.prompt = f"{self.q_text_msg['text']}\n\n{FORMAT_INSTRUCTIONS[self.a_type]}"

    def media_path(self, value: str) -> Path:
        value = value[2:] if value.startswith("./") else value
        return self.extract_root / value

    def media_paths(self) -> list[Path]:
        image_type = self.q_img_msg["type"]
        if image_type in {"image", "image_bbox"}:
            return [self.media_path(self.q_img_msg["image"])]
        if image_type == "multi_image":
            return [self.media_path(self.q_img_msg[f"image_{letter}"]) for letter in "ABCD"]
        raise ValueError(f"unsupported image type {image_type!r}: {self.qa_path}")

    def get_image(self) -> tuple[Image.Image, str]:
        image_type = self.q_img_msg["type"]
        if image_type == "image":
            image = Image.open(self.media_paths()[0]).convert("RGB")
            return (image_to_1080p(image), "no_font")
        if image_type == "image_bbox":
            image = image_to_1080p(Image.open(self.media_paths()[0]).convert("RGB"))
            width, height = image.size
            for color, box in self.q_img_msg["bboxes"]:
                ImageDraw.Draw(image).rectangle(
                    (box[0] * width, box[1] * height, box[2] * width, box[3] * height),
                    outline=BBOX_COLORS[color],
                    width=1,
                )
            return (image, "no_font")
        font_obj, font_route = load_panel_font(60)
        panels = []
        for letter, path in zip("ABCD", self.media_paths()):
            image = Image.open(path).convert("RGB")
            ratio = min(1024 / image.width, 1024 / image.height)
            resized = image.resize((int(image.width * ratio), int(image.height * ratio)))
            panel = Image.new("RGB", (1024, 1024), (0, 0, 0))
            panel.paste(resized, ((1024 - resized.width) // 2, (1024 - resized.height) // 2))
            draw = ImageDraw.Draw(panel)
            draw.text(
                (10, 10),
                letter,
                fill=(255, 255, 255),
                stroke_width=2,
                stroke_fill=(0, 0, 0),
                font=font_obj,
            )
            panels.append(panel)
        combined = Image.new("RGB", (4096, 1024), (255, 255, 255))
        for index, panel in enumerate(panels):
            combined.paste(panel, (1024 * index, 0))
        draw = ImageDraw.Draw(combined)
        for x in (1024, 2048, 3072):
            draw.line((x, 0, x, 1024), fill=(255, 255, 255), width=3)
        return (image_to_1080p(combined, upscale=2), font_route)

    def parse(self, result: str) -> dict[str, Any]:
        parsed: dict[str, Any] = {"raw": result, "parse_valid": False}
        analysis = REG_ANALYSIS.search(result)
        parsed["analysis"] = analysis.group(1).strip() if analysis else ""
        if self.a_type in {"bbox", "tf_bbox"}:
            pure = "\n".join(
                line for line in result.splitlines() if not line.strip().startswith("```")
            )
            match = REG_BBOX.search(pure)
            explicit_negative = REG_NEGATIVE_BBOX.search(pure)
            parsed["bbox"] = (
                [float(match.group(index)) for index in range(1, 5)]
                if match
                else [-1, -1, -1, -1]
            )
            parsed["parse_valid"] = bool(match or (self.a_type == "tf_bbox" and explicit_negative))
        elif self.a_type == "choice":
            match = REG_CHOICE.search(result)
            parsed["choice"] = match.group(1).upper() if match else None
            parsed["parse_valid"] = bool(match)
        elif self.a_type in {"blank", "tf_blank"}:
            start = result.lower().find("answer:")
            pure = result if start < 0 else result[start:]
            match = REG_BLANK.search(pure)
            parsed["answer"] = match.group(1).replace("*", "").strip() if match else None
            parsed["parse_valid"] = bool(match)
        elif self.a_type == "open_hoi":
            name_match = REG_HOI_NAME.search(result)
            box_match = REG_HOI_BOX.search(result)
            parsed["name"] = name_match.group(1).strip() if name_match else None
            parsed["box"] = (
                [float(box_match.group(index)) for index in range(1, 5)]
                if box_match
                else [-1, -1, -1, -1]
            )
            parsed["parse_valid"] = bool(name_match and box_match)
        elif self.a_type == "sequence":
            values = []
            for name in ("First", "Second", "Third", "Fourth"):
                match = REG_FIELDS[name].search(result)
                values.append(match.group(1).upper() if match else None)
            parsed["answer"] = values
            parsed["parse_valid"] = all(value in {"A", "B", "C", "D"} for value in values)
        elif self.a_type == "double_choice":
            past_match = REG_FIELDS["Past"].search(result)
            future_match = REG_FIELDS["Future"].search(result)
            parsed["past"] = past_match.group(1).upper() if past_match else None
            parsed["future"] = future_match.group(1).upper() if future_match else None
            parsed["answer"] = [parsed["past"], parsed["future"]]
            parsed["parse_valid"] = parsed["past"] is not None and parsed["future"] is not None
        return parsed


def prompt(b, v):
    return v["prompt"]


class QuestionBracketProcessor:
    def __init__(self, p, b, v):
        self.p = p
        self.system = ""
        self.last_wire = None
        self.original_question = prompt(b, v)

    def __getattr__(self, name):
        return getattr(self.p, name)

    def __call__(self, *a, **kw):
        return self.p(*a, **kw)

    def apply_chat_template(self, conversation, *a, **kw):
        messages = []
        for m in conversation:
            assert m["role"] == "user" and isinstance(m["content"], list)
            content = m["content"]
            text = [x for x in content if x["type"] == "text"]
            visual = [x for x in content if x["type"] in ["image", "video"]]
            assert len(text) == 1 and len(visual) == 1 and len(content) == 2
            messages.append(dict(m, content=text + visual + text))
        wire = self.p.apply_chat_template(messages, *a, **dict(kw, enable_thinking=False))
        self.last_wire = wire
        assert (
            self.original_question.strip() in wire
            and wire.index(self.original_question.strip()) < wire.index("<|vision_start|>")
            and wire.rindex(self.original_question.strip()) > wire.rindex("<|vision_end|>")
        )
        return wire


def hm_question(v):
    extract_root = get_humanmme_root()
    qa_file = extract_root / v["qa_path"] / "qa.json"
    if not qa_file.is_file():
        raise FileNotFoundError(
            f"Human-MME qa.json not found: {qa_file}. "
            f"Pass --humanmme-root or set HUMAN_VENUS_HUMANMME_ROOT to the extracted Human-MME directory."
        )
    q = HumanMMEQuestion(qa_file, extract_root)
    if "original_qa" in v:
        assert q.qa_data == v["original_qa"]
    if "original_prompt" in v:
        assert q.prompt == v["original_prompt"]
    return q


def prepare(p, b, v):
    from preprocessing import describe_batch, get_context_limit
    import torch

    assert b == "human_mme_project_8D"
    p = QuestionBracketProcessor(p, b, v)
    batch, info = prepare_image(p, v)
    for x in batch.values():
        if isinstance(x, torch.Tensor) and x.is_floating_point():
            assert torch.isfinite(x).all().item()
    budget = 1024
    limit = get_context_limit(p)
    assert batch.input_ids.shape[-1] + budget <= limit
    assert p.last_wire and prompt(b, v).strip() in p.last_wire
    info.update(
        full_question_suffix=True,
        full_question_before_media=True,
        original_question_occurrences_in_user_message=2,
        question_bytes_unchanged=True,
        message_content_order="original_question_then_original_visual_then_same_original_question",
        thinking=False,
        enable_thinking=False,
        system_prompt="",
        system_prompt_SHA256=hashlib.sha256(b"").hexdigest(),
        actual_wire_SHA256=hashlib.sha256(p.last_wire.encode()).hexdigest(),
        native_inputs=describe_batch(batch),
        context_limit=limit,
        context_tokens=int(batch.input_ids.shape[-1]),
        generation=dict(max_new_tokens=1024, do_sample=False, num_beams=1, use_cache=True),
    )
    return (batch, info)


def score(b, v, text):
    assert b == "human_mme_project_8D"
    return hm_question(v).parse(text)


def prepare_image(processor, v):
    q = hm_question(v)
    image, font = q.get_image()
    text = v["prompt"]
    wire = processor.apply_chat_template(
        [
            dict(
                role="user",
                content=[
                    dict(type="image", image="frozen-pil-image"),
                    dict(type="text", text=text),
                ],
            )
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    batch = processor(text=[wire], images=[image], padding=True, return_tensors="pt")
    return (batch, dict(image_size=list(image.size), font_route=font))
