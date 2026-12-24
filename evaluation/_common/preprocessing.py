"""Benchmark input preparation with the evaluated sampling and prompt behavior."""
from __future__ import annotations

import collections
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

from config import get_config, get_data_root
from io_utils import sha
from video import resize_image, sample_video
from video_sampling import Qwen2VLPlugin

PLAN = get_config("render")
COMMON_DIR = Path(__file__).resolve().parent
NATIVE_CACHE = collections.OrderedDict()
_SHA_CACHE = {}


def get_context_limit(processor, default: int = 262144) -> int:
    """Return the model's context length from the processor tokenizer when available."""
    tok = getattr(processor, "tokenizer", None)
    limit = getattr(tok, "model_max_length", None)
    if isinstance(limit, int) and 0 < limit < 10_000_000:
        return limit
    return default


def prompt(benchmark, item):
    return item["prompt"]


def _native_cache_dir() -> Path | None:
    env_dir = os.environ.get("HUMAN_VENUS_NATIVE_CACHE_DIR", "").strip()
    return Path(env_dir).expanduser().resolve() if env_dir else None


def native_observations(item):
    import av

    native_dir = _native_cache_dir()
    receipt = item.get("input_receipt")
    index_path = (native_dir / "RESTORED_VIEW_INDEX50.json") if native_dir else None
    if native_dir and receipt and index_path and index_path.is_file() and Path(receipt).is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))["entries"][receipt]
        assert sha(receipt) == item["input_receipt_sha256"] == idx["receipt_SHA256"]
        a = json.loads(Path(receipt).read_text(encoding="utf-8"))
        assert a["view_sha256"] == idx["view_SHA256"] and not a.get("native_instance_overlay")
        path = idx["actual_view"]
        key = receipt
        if key in NATIVE_CACHE:
            NATIVE_CACHE.move_to_end(key)
            return NATIVE_CACHE[key]
        data = Path(path).read_bytes()
        assert hashlib.sha256(data).hexdigest() == a["view_sha256"]
        with av.open(io.BytesIO(data)) as c:
            stream = c.streams.video[0]
            stream.codec_context.thread_count = 1
            fps = float(stream.average_rate)
            frames = [f.to_image().convert("RGB") for f in c.decode(video=0)]
        assert 0 < len(frames) == a["frame_count"] <= 32
        for im, r in zip(frames, a["observed"]):
            assert (
                hashlib.sha256(np.asarray(im).tobytes()).hexdigest() == r["RGB_sha256"]
                and im.width * im.height <= 112896
            )
        result = (frames, a, fps)
        NATIVE_CACHE[key] = result
        while len(NATIVE_CACHE) > 8:
            NATIVE_CACHE.popitem(last=False)
        return result

    video_path = item.get("video") or item.get("source_media")
    if not video_path:
        raise ValueError(
            "Manifest row requires 'video' or 'source_media' (or a local native view cache via "
            "HUMAN_VENUS_NATIVE_CACHE_DIR)."
        )
    key = str(video_path)
    if key in NATIVE_CACHE:
        NATIVE_CACHE.move_to_end(key)
        return NATIVE_CACHE[key]
    helper = Qwen2VLPlugin()
    reg = helper._regularize_videos(
        [key],
        video_fps=2.0,
        video_maxlen=32,
        image_max_pixels=112896,
        image_min_pixels=4096,
    )
    frames = [im.convert("RGB") for im in reg["videos"][0]]
    fps = float(reg["fps_per_video"][0]) if reg["fps_per_video"] else 2.0
    indices = reg["frames_indices"][0] if reg["frames_indices"] else list(range(len(frames)))
    observed = [
        {
            "RGB_sha256": hashlib.sha256(np.asarray(im).tobytes()).hexdigest(),
            "source_seconds": float(idx) / 2.0,
        }
        for im, idx in zip(frames, indices)
    ]
    a = {
        "frame_count": len(frames),
        "view_sha256": sha(key) if Path(key).is_file() else "",
        "observed": observed,
    }
    result = (frames, a, fps)
    NATIVE_CACHE[key] = result
    while len(NATIVE_CACHE) > 8:
        NATIVE_CACHE.popitem(last=False)
    return result


def describe_batch(batch):
    import torch

    out = {}
    for k, t in batch.items():
        if isinstance(t, torch.Tensor):
            t = t.detach().cpu().contiguous()
            out[k] = dict(
                shape=list(t.shape),
                dtype=str(t.dtype),
                SHA256=hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest(),
            )
            if t.is_floating_point():
                assert torch.isfinite(t).all().item()
    return out


def prepare_native_video(processor, item, observer=None):
    import torch
    from transformers.video_utils import VideoMetadata

    frames, a, fps = (observer or native_observations)(item)
    observed = len(frames)
    frames = list(frames)
    indices = list(range(observed))
    input_fps = fps
    if observed == 1:
        frames = [frames[0], frames[0].copy()]
        indices = [0, 0]
        input_fps = fps * 2
    wire = processor.apply_chat_template(
        [
            dict(
                role="user",
                content=[
                    dict(type="video", video="frozen-observations"),
                    dict(type="text", text=item["prompt"]),
                ],
            )
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    batch = processor(
        text=[wire],
        padding=True,
        return_tensors="pt",
        videos=[frames],
        video_metadata=[
            VideoMetadata(total_num_frames=len(frames), fps=input_fps, frames_indices=indices)
        ],
        do_sample_frames=False,
    )
    grid = batch.video_grid_thw[0].tolist()
    assert (
        grid[0] * processor.video_processor.temporal_patch_size
        == math.ceil(len(frames) / processor.video_processor.temporal_patch_size)
        * processor.video_processor.temporal_patch_size
    )
    raw_ids = processor.tokenizer(wire, add_special_tokens=False, return_tensors="pt").input_ids[0]
    token = processor.tokenizer.convert_tokens_to_ids(
        getattr(processor, "video_token", "<|video_pad|>")
    )
    loc = (raw_ids == token).nonzero().flatten()
    assert len(loc)
    suffix = raw_ids[int(loc[-1]) + 1 :]
    assert len(suffix) and torch.equal(batch.input_ids[0, -len(suffix) :], suffix)
    context = get_context_limit(processor)
    assert batch.input_ids.shape[1] + 2048 <= context
    return (
        batch,
        dict(
            original_lossless_RGB_SHA256=[r["RGB_sha256"] for r in a["observed"]],
            source_seconds=[r["source_seconds"] for r in a["observed"]],
            view_SHA256=a["view_sha256"],
            input_receipt_SHA256=item.get("input_receipt_sha256", ""),
            observed_frames=observed,
            native_frames=grid[0] * processor.video_processor.temporal_patch_size,
            native_temporal_padding=grid[0] * processor.video_processor.temporal_patch_size - observed,
            native_FPS=input_fps,
            source_max_pixels=112896,
            native_pixels_per_frame=grid[1] * grid[2] * processor.video_processor.patch_size**2,
            native_inputs=describe_batch(batch),
            full_question_suffix=True,
            context_input_tokens=int(batch.input_ids.shape[1]),
            context_limit=context,
            generation=dict(max_new_tokens=2048, do_sample=False, num_beams=1, use_cache=True),
            wire_prompt_SHA256=hashlib.sha256(wire.encode()).hexdigest(),
            audio_read=False,
            external_subtitles=False,
        ),
    )


def prepare_interpolated_video(processor, b, v):
    q = copy.deepcopy(v)
    q["prompt"] = v["prompt"]
    q["prompt_sha256"] = hashlib.sha256(q["prompt"].encode()).hexdigest()
    original = native_observations
    if b == "intentbench":
        return prepare_native_video(processor, q)
    transformed = {}
    cap = PLAN["interpolation_cap"]

    def observations(item):
        frames, a, fps = original(item)
        copies = []
        original_hashes = []
        for im in frames:
            h0 = hashlib.sha256(np.asarray(im).tobytes()).hexdigest()
            original_hashes.append(h0)
            h, w = resize_image(im.height * 4, im.width * 4, 32, 112896, cap)
            cp = im.resize((w, h), Image.Resampling.BICUBIC)
            copies.append(cp)
            assert hashlib.sha256(np.asarray(im).tobytes()).hexdigest() == h0
        transformed.update(
            original_observation_RGB_SHA256=original_hashes,
            interpolated_RGB_SHA256=[
                hashlib.sha256(np.asarray(im).tobytes()).hexdigest() for im in copies
            ],
            interpolated_frame_sizes=[[im.width, im.height] for im in copies],
        )
        return (copies, a, fps)

    class Pixels:
        def __init__(self, p):
            self.p = p

        def __getattr__(self, k):
            return getattr(self.p, k)

        def __call__(self, *a, **kw):
            assert "videos_kwargs" not in kw
            kw["videos_kwargs"] = {
                "size": {"shortest_edge": 4096, "longest_edge": cap * len(kw["videos"][0])}
            }
            return self.p(*a, **kw)

    batch, info = prepare_native_video(Pixels(processor), q, observer=observations)
    info.update(
        transformed,
        protocol="same_original_observations_bicubic_interpolation_no_new_visual_detail",
        interpolation=True,
        new_original_frames=0,
        new_source_detail=False,
        interpolation_cap=cap,
    )
    assert (
        112896 <= info["native_pixels_per_frame"] <= cap
        and info["original_lossless_RGB_SHA256"] == info["original_observation_RGB_SHA256"]
    )
    return (batch, info)


def assert_question_suffix(p, wire, batch, image=False):
    import torch

    raw = p.tokenizer(wire, add_special_tokens=False, return_tensors="pt").input_ids[0]
    tid = p.tokenizer.convert_tokens_to_ids("<|image_pad|>" if image else "<|video_pad|>")
    ix = (raw == tid).nonzero().flatten()
    assert len(ix)
    tail = raw[int(ix[-1]) + 1 :]
    assert len(tail) and torch.equal(batch.input_ids[0, -len(tail) :], tail)


def prepare_detailed_video(p, b, v):
    import torch
    from transformers.video_utils import VideoMetadata

    c = PLAN["contracts"][b]
    frames, a = sample_video(v, PLAN["model"], c)
    seed = int(hashlib.sha256(v["sample_key"].encode()).hexdigest()[:8], 16)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    wire = p.apply_chat_template(
        [
            dict(
                role="user",
                content=[
                    dict(type="video", video="original-media-preselected-RGB"),
                    dict(type="text", text=prompt(b, v)),
                ],
            )
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    indices = list(a.get("native_timestamp_frame_indices", a["source_frame_indices"]))
    if len(indices) < len(frames):
        indices.append(indices[-1])
    cap = a["effective_max_pixels"]
    batch = p(
        text=[wire],
        videos=[frames],
        video_metadata=[
            VideoMetadata(
                total_num_frames=a.get("native_timestamp_total_frames", a["source_num_frames"]),
                fps=a["source_fps"],
                frames_indices=indices,
            )
        ],
        do_sample_frames=False,
        videos_kwargs={"size": {"shortest_edge": 4096, "longest_edge": cap * len(frames)}},
        padding=True,
        return_tensors="pt",
    )
    patch = p.video_processor.patch_size
    grid = batch.video_grid_thw[0].tolist()
    area = grid[1] * patch * grid[2] * patch
    assert c["min_pixels"] <= area <= a["effective_max_pixels"]
    assert torch.isfinite(batch.pixel_values_videos).all().item()
    assert_question_suffix(p, wire, batch)
    assert prompt(b, v) in wire
    assert not a["audio_read"] and not a["subtitle_read"]
    return (batch, dict(a, native_inputs=describe_batch(batch), full_question_suffix=True))


def prepare_benchmark(p, b, v):
    import torch

    if b == "human_mme_project_8D":
        import humanmme_inputs as hmrender

        batch, info = hmrender.prepare(p, b, v)
    elif b in ["perception_test", "intentbench"]:
        batch, info = prepare_interpolated_video(p, b, v)
    elif b in ["video_holmes", "videomme", "mvbench"]:
        batch, info = prepare_detailed_video(p, b, v)
    else:
        batch, info = prepare_standard_video(p, b, v)
    for x in batch.values():
        if isinstance(x, torch.Tensor) and x.is_floating_point():
            assert torch.isfinite(x).all().item()
    budget = PLAN["benchmarks"][b]["max_new_tokens"]
    limit = get_context_limit(p)
    assert batch.input_ids.shape[-1] + budget <= limit
    info.update(
        native_inputs=describe_batch(batch),
        context_limit=limit,
        context_tokens=int(batch.input_ids.shape[-1]),
        generation=dict(max_new_tokens=budget, do_sample=False, num_beams=1, use_cache=True),
    )
    return (batch, info)


def cached_file_sha256(p):
    p = str(p)
    if p not in _SHA_CACHE:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for z in iter(lambda: f.read(8 << 20), b""):
                h.update(z)
        _SHA_CACHE[p] = h.hexdigest()
    return _SHA_CACHE[p]


def fingerprints(batch):
    import torch

    return {
        k: {
            "shape": list(v.shape),
            "dtype": str(v.dtype),
            "sha256": hashlib.sha256(v.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
        }
        for k, v in batch.items()
        if torch.is_tensor(v)
    }


def normalize_fingerprints(fp):
    return {
        k: {"shape": v["shape"], "dtype": v["dtype"], "sha256": v.get("sha256", v.get("SHA256"))}
        for k, v in fp.items()
    }


def haic_frames(row):
    helper = Qwen2VLPlugin()
    z = helper._regularize_videos(
        [row["video"]],
        video_fps=2.0,
        video_maxlen=32,
        image_max_pixels=401408,
        image_min_pixels=4096,
    )
    return (z["videos"][0], list(z["frames_indices"][0]))


def prepare_haic(processor, row):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    from transformers.video_utils import VideoMetadata

    frames, indices = haic_frames(row)
    vp = processor.video_processor
    factor = int(vp.patch_size) * int(vp.merge_size)
    fresh = []
    for f in frames:
        h, w = smart_resize(f.height, f.width, factor=factor, min_pixels=4096, max_pixels=401408)
        fresh.append(f.convert("RGB").resize((w, h), Image.Resampling.BICUBIC))
    wire = processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "frozen-pil-sequence"},
                    {"type": "text", "text": row["prompt"]},
                ],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    resize = vp.do_resize
    vp.do_resize = False
    try:
        batch = processor(
            text=[wire],
            images=None,
            videos=[fresh],
            video_metadata=[
                VideoMetadata(total_num_frames=len(fresh), fps=2.0, frames_indices=indices)
            ],
            do_sample_frames=False,
            padding=True,
            return_tensors="pt",
        )
    finally:
        vp.do_resize = resize
    return (batch, {"frames": len(fresh), "frame_indices": indices, "max_pixels": 401408})


def motion_frames(row):
    path = row["video"]
    a = row.get("media")
    if a is None:
        contract = {
            "sampler": "fixed_uniform_floor",
            "frames": 48,
            "fps": 2.0,
            "max_frames": 48,
            "min_pixels": 4096,
            "max_pixels": 151200,
        }
        frames, audit = sample_video(
            {"source_media": path, "benchmark": "motionbench"},
            PLAN["model"],
            contract,
        )
        return frames, audit

    ids = a["source_frame_indices"]
    cache_index_path = get_data_root() / "video_cache" / "index.json"
    index = json.loads(cache_index_path.read_text(encoding="utf-8")) if cache_index_path.is_file() else {}
    if path in index and Path(index[path]).is_file():
        arr = np.load(index[path], allow_pickle=False)
    else:
        payload = json.dumps(
            {
                "path": path,
                "indices": ids,
                "mode": "sequential" if row.get("sequential_decode") else "batch",
            }
        ).encode()
        try:
            z = subprocess.run(
                [sys.executable, str(COMMON_DIR / "video_decoder.py")],
                input=payload,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=90,
                check=True,
            )
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            z = subprocess.run(
                [sys.executable, str(COMMON_DIR / "video_decoder.py")],
                input=json.dumps({"path": path, "indices": ids, "mode": "sequential"}).encode(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=180,
                check=True,
            )
        arr = np.load(io.BytesIO(z.stdout), allow_pickle=False)
    frames = [
        Image.fromarray(v).convert("RGB").resize(tuple(size), Image.Resampling.BICUBIC)
        for v, size in zip(arr, a["prepared_frame_sizes"])
    ]
    return frames, a


def prepare_motionbench(processor, row):
    frames, a = motion_frames(row)
    ids = list(a.get("native_timestamp_frame_indices", a["source_frame_indices"]))
    if len(ids) < len(frames):
        ids.append(ids[-1])
    wire = processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "original-media-preselected-RGB"},
                    {"type": "text", "text": row["prompt"]},
                ],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    batch = processor(
        text=[wire],
        videos=[frames],
        video_metadata=[
            {
                "total_num_frames": a.get("native_timestamp_total_frames", a["source_num_frames"]),
                "fps": a["source_fps"],
                "frames_indices": ids,
            }
        ],
        do_sample_frames=False,
        videos_kwargs={"size": {"shortest_edge": 4096, "longest_edge": 151200 * len(frames)}},
        padding=True,
        return_tensors="pt",
    )
    return (
        batch,
        {
            "frames": len(frames),
            "max_pixels": 151200,
            "generation": dict(max_new_tokens=128, do_sample=False, num_beams=1, use_cache=True),
        },
    )


def prepare_fixed_video(processor, row):
    return prepare_haic(processor, row) if row["benchmark"] == "haic" else prepare_motionbench(processor, row)


def prepare_standard_video(processor, b, v):
    from transformers.video_utils import VideoMetadata

    frames, a = get_sampler()._frozen_frames(v["video"])
    text = v["prompt"]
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
        video_metadata=[
            VideoMetadata(
                total_num_frames=len(frames),
                fps=2.0,
                frames_indices=list(a["qwen_scaled_frame_indices"]),
            )
        ],
        do_sample_frames=False,
        padding=True,
        return_tensors="pt",
    )
    return (batch, a)


_SAMPLER = None


def get_sampler():
    global _SAMPLER
    if _SAMPLER is None:
        from video_sampling import build_sampler

        _SAMPLER = build_sampler()
    return _SAMPLER
