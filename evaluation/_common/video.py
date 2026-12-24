"""Video decoding, verified frame recovery, uniform sampling and resizing."""
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys

import decord
import numpy as np
from PIL import Image

from io_utils import sha as file_sha256

COMMON_DIR = Path(__file__).resolve().parent
DECODED_FRAMES_PATH = COMMON_DIR / "assets" / "decoded_frames.json"
DETAIL_FRAMES_PATH = COMMON_DIR / "assets" / "detail_frames.json"
DECORD_READER = decord.VideoReader
SEQUENTIAL_VIDEO_NAMES = {"7XAypDRNvseIvpA7.mp4", "CWBOtkJ7M6uDG75t.mp4"}


@lru_cache(maxsize=4)
def _load_asset_json(asset_path: str) -> dict:
    return json.loads(Path(asset_path).read_text(encoding="utf-8"))


def _lookup_video_fix(asset_path: Path, video_path: str | Path):
    data = _load_asset_json(str(asset_path))
    p = str(video_path)
    return data.get(Path(p).name) or data.get(p)


class FrameBatch:
    def __init__(self, data):
        self.data = data

    def asnumpy(self):
        return self.data


class BoundedVideoReader:
    def __init__(self, path, *a, **kw):
        self.path = str(path)
        self.real = DECORD_READER(path, *a, **kw)
        self.route = None
        self.fix = _lookup_video_fix(DECODED_FRAMES_PATH, self.path)

    def __len__(self):
        return self.fix["actual_complete_decoded_frames"] if self.fix else len(self.real)

    def get_avg_fps(self):
        return self.real.get_avg_fps()

    def get_batch(self, indices):
        mode = "sequential" if Path(self.path).name in SEQUENTIAL_VIDEO_NAMES else "batch"
        if mode == "sequential":
            assert (
                self.fix
                and self.fix["exact_two_decoder_parity"]
                and max(indices) < self.fix["actual_complete_decoded_frames"]
            ), "Source gate prevents invented EOF frames"
        payload = json.dumps(
            dict(path=self.path, indices=[int(x) for x in indices], mode=mode)
        ).encode()
        z = subprocess.run(
            [sys.executable, str(COMMON_DIR / "video_decoder.py")],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=90,
            check=True,
        )
        arr = np.load(io.BytesIO(z.stdout), allow_pickle=False)
        self.route = mode
        assert len(arr) == len(indices)
        return FrameBatch(arr)


ACTIVE_READER = BoundedVideoReader
FRAME_CACHE = {}


@lru_cache(maxsize=None)
def immutable_file_sha256(p):
    return file_sha256(p)


def resize_image(h, w, factor, minimum, maximum):
    hb = max(factor, round(h / factor) * factor)
    wb = max(factor, round(w / factor) * factor)
    if hb * wb > maximum:
        beta = math.sqrt(h * w / maximum)
        hb = max(factor, math.floor(h / beta / factor) * factor)
        wb = max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < minimum:
        beta = math.sqrt(minimum / (h * w))
        hb = math.ceil(h * beta / factor) * factor
        wb = math.ceil(w * beta / factor) * factor
    assert hb * wb <= maximum, (hb, wb, maximum)
    return (hb, wb)


def _read_resized_frames(v, cfg, c):
    path = Path(v["source_media"])
    cachekey = (str(path), str(c), v.get("start"), v.get("end"), v.get("full_frame_number"))
    if cachekey in FRAME_CACHE:
        return FRAME_CACHE[cachekey]
    isframes = path.is_dir()
    gif = path.suffix.lower() == ".gif"
    if isframes:
        files = sorted(path.glob("*.jpg"))
        total = len(files)
        fps = float(v.get("source_fps") or 3)
        first = 1
    elif gif:
        import imageio.v2 as imageio

        reader = imageio.get_reader(str(path))
        total = reader.get_length()
        fps = float(v.get("source_fps") or 25)
        first = 0
    else:
        from decord import VideoReader, cpu

        reader = VideoReader(str(path), ctx=cpu(0), num_threads=1)
        total = len(reader)
        fps = float(reader.get_avg_fps())
        first = 0
    assert total > 0 and fps > 0
    start = max(first, round(float(v["start"]) * fps)) if v.get("bounded") else first
    end = (
        min(total if isframes else total - 1, round(float(v["end"]) * fps))
        if v.get("bounded")
        else (total if isframes else total - 1)
    )
    assert end >= start, (path, start, end)
    duration = (end - start + 1) / fps
    sampler = c["sampler"]
    available = end - start + 1
    if sampler == "fixed_uniform_floor":
        n = min(c["frames"], available)
    else:
        n = min(c["max_frames"], available, max(1, int(math.floor(duration * c["fps"]))))
    n = max(1, int(n))
    indices = np.linspace(start, end, n).astype(int).tolist()
    assert len(set(indices)) == len(indices)
    if isframes:
        frames = [Image.open(path / ("%05d.jpg" % i)).convert("RGB") for i in indices]
    elif gif:
        frames = [Image.fromarray(reader.get_data(i)).convert("RGB") for i in indices]
        reader.close()
    else:
        frames = [Image.fromarray(a).convert("RGB") for a in reader.get_batch(indices).asnumpy()]
    source_hash = (
        file_sha256(path)
        if not isframes
        else hashlib.sha256(
            "".join(file_sha256(path / ("%05d.jpg" % i)) for i in indices).encode()
        ).hexdigest()
    )
    source_rgb = [hashlib.sha256(im.tobytes()).hexdigest() for im in frames]
    source_sizes = [list(im.size) for im in frames]
    cap = c.get("max_pixels")
    if cap:
        factor = 32 if cfg["adapter"] in ["qwen35", "qwen3vl"] else 28
        assert not c.get("total_pixels"), "No total-budget pixel reduction"
        minimum = c["min_pixels"]
        output = []
        for im in frames:
            h, w = resize_image(im.height, im.width, factor, minimum, cap)
            assert minimum <= h * w <= cap, (h, w, minimum, cap)
            output.append(im.resize((w, h), Image.Resampling.BICUBIC))
        frames = output
    padded = False
    if cfg["adapter"] in ["qwen35", "qwen3vl", "qwen25"] and len(frames) % 2:
        frames.append(frames[-1].copy())
        padded = True
    audit = dict(
        source_media=str(path),
        source_SHA256=source_hash,
        source_fps=fps,
        source_num_frames=total,
        source_frame_indices=indices,
        source_seconds=[(i - first) / fps for i in indices],
        duration=duration,
        original_frame_sizes=source_sizes,
        original_RGB_SHA256=source_rgb,
        observed_frames=len(indices),
        native_temporal_padding=padded,
        processor_input_frames=len(frames),
        RGB_SHA256=[hashlib.sha256(im.tobytes()).hexdigest() for im in frames],
        prepared_frame_sizes=[list(im.size) for im in frames],
        effective_max_pixels=cap,
        minimum_pixels=c["min_pixels"],
        original_source_used=True,
        audio_read=False,
        subtitle_read=False,
        contract=c,
    )
    if len(FRAME_CACHE) >= 2:
        FRAME_CACHE.pop(next(iter(FRAME_CACHE)))
    FRAME_CACHE[cachekey] = (frames, audit)
    return (frames, audit)


def _sample_media_frames(v, cfg, c):
    original_reader = decord.VideoReader
    original_run = subprocess.run

    def bounded(*args, **kwargs):
        cmd = args[0] if args else kwargs.get("args", [])
        if (
            v.get("benchmark") == "videomme"
            and len(cmd) > 1
            and str(cmd[1]) == str(COMMON_DIR / "video_decoder.py")
            and kwargs.get("timeout") == 90
        ):
            kwargs = dict(kwargs, timeout=600)
        return original_run(*args, **kwargs)

    decord.VideoReader = ACTIVE_READER
    subprocess.run = bounded
    try:
        frames, a = _read_resized_frames(v, cfg, c)
    finally:
        decord.VideoReader = original_reader
        subprocess.run = original_run
    a = dict(a)
    fix = _lookup_video_fix(DECODED_FRAMES_PATH, v["source_media"])
    if fix:
        a["source_seconds"] = [fix["all_original_PTS_seconds"][i] for i in a["source_frame_indices"]]
        a["duration"] = fix["all_original_PTS_seconds"][-1] + 1 / fix["source_fps"]
        a["native_timestamp_frame_indices"] = [t * a["source_fps"] for t in a["source_seconds"]]
        a["native_timestamp_total_frames"] = max(
            a["source_num_frames"], int(fix["all_original_PTS_seconds"][-1] * a["source_fps"]) + 1
        )
    assert all(c["min_pixels"] <= w * h <= c["max_pixels"] for w, h in a["prepared_frame_sizes"])
    return (frames, a)


class VerifiedVideoReader(BoundedVideoReader):
    def __init__(self, path, *args, **kwargs):
        super().__init__(path, *args, **kwargs)
        extra = _lookup_video_fix(DETAIL_FRAMES_PATH, self.path)
        if extra:
            self.fix = extra

    def get_batch(self, indices):
        f = _lookup_video_fix(DETAIL_FRAMES_PATH, self.path)
        if not f:
            return super().get_batch(indices)
        assert len(self) == f["actual_complete_decoded_frames"]
        assert max(indices) < len(self)
        payload = json.dumps(
            dict(path=self.path, indices=[int(i) for i in indices], mode="sequential")
        ).encode()
        z = subprocess.run(
            [sys.executable, str(COMMON_DIR / "video_decoder.py")],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=90,
            check=True,
        )
        arr = np.load(io.BytesIO(z.stdout), allow_pickle=False)
        return FrameBatch(arr)


def sample_video(v, cfg, c):
    global ACTIVE_READER
    old = ACTIVE_READER
    ACTIVE_READER = VerifiedVideoReader
    try:
        frames, a = _sample_media_frames(v, cfg, c)
    finally:
        ACTIVE_READER = old
    f = _lookup_video_fix(DETAIL_FRAMES_PATH, v["source_media"])
    a = dict(a)
    if f:
        assert a["source_num_frames"] == f["actual_complete_decoded_frames"]
        a["source_seconds"] = [f["all_original_PTS_seconds"][i] for i in a["source_frame_indices"]]
        a["duration"] = f["all_original_PTS_seconds"][-1] + 1 / f["source_fps"]
        a["native_timestamp_frame_indices"] = [t * a["source_fps"] for t in a["source_seconds"]]
        a["native_timestamp_total_frames"] = max(
            a["source_num_frames"], int(f["all_original_PTS_seconds"][-1] * a["source_fps"]) + 1
        )
        a["container_reported_source_num_frames"] = f["container_reported_frames"]
    a["decoder_route36"] = dict(
        two_source_valid_length_repair=bool(f),
        original_native_RGB_not_PyAV=True,
        source_valid36_SHA256=file_sha256(DETAIL_FRAMES_PATH),
        npy_transport_BytesIO=True,
    )
    return (frames, a)
