"""Pure-Python 2 FPS video frame sampler with corrupt-container fallback."""
from __future__ import annotations

import hashlib
import io
from io import BytesIO
import math
import os
import types
from typing import Any

import av
import numpy as np
from PIL import Image

ImageObject = Image.Image
BinaryIO = io.IOBase


def _get_video_frame_count_map():
    return {}


def _check_video_is_nested_images(video):
    return isinstance(video, (list, tuple))


def is_valid_image(x):
    return isinstance(x, Image.Image)


class MMPluginMixin:
    def _preprocess_image(
        self,
        image: ImageObject,
        image_max_pixels: int,
        image_min_pixels: int,
        **kwargs,
    ) -> ImageObject:
        """Pre-process a single image."""
        if image.width * image.height > image_max_pixels:
            resize_factor = math.sqrt(image_max_pixels / (image.width * image.height))
            width, height = int(image.width * resize_factor), int(image.height * resize_factor)
            image = image.resize((width, height))
        if image.width * image.height < image_min_pixels:
            resize_factor = math.sqrt(image_min_pixels / (image.width * image.height))
            width, height = int(image.width * resize_factor), int(image.height * resize_factor)
            image = image.resize((width, height))
        if image.mode != "RGB":
            image = image.convert("RGB")
        return image

    def _get_video_sample_indices(
        self,
        video_stream,
        video_fps: float,
        video_maxlen: int,
        **kwargs,
    ) -> list[int]:
        """Compute video sample indices according to fps."""
        stream_path = os.path.realpath(str(video_stream.container.name))
        total_frames = _get_video_frame_count_map().get(stream_path, video_stream.frames)
        if total_frames == 0:
            return np.linspace(0, video_maxlen - 1, video_maxlen).astype(np.int32)
        if video_stream.duration is None or video_stream.time_base is None:
            sample_frames = min(total_frames, video_maxlen)
        else:
            sample_frames = max(
                1, math.floor(float(video_stream.duration * video_stream.time_base) * video_fps)
            )
        sample_frames = min(total_frames, video_maxlen, sample_frames)
        return np.linspace(0, total_frames - 1, sample_frames).astype(np.int32)

    def _regularize_images(self, images: list[Any], **kwargs) -> dict[str, list[ImageObject]]:
        """Regularize images to avoid errors, including reading and pre-processing."""
        results = []
        for image in images:
            if isinstance(image, (str, BinaryIO)):
                image = Image.open(image)
            elif isinstance(image, bytes):
                image = Image.open(BytesIO(image))
            elif isinstance(image, dict):
                if image["bytes"] is not None:
                    image = Image.open(BytesIO(image["bytes"]))
                else:
                    image = Image.open(image["path"])
            if not isinstance(image, ImageObject):
                raise ValueError(f"Expect input is a list of images, but got {type(image)}.")
            results.append(self._preprocess_image(image, **kwargs))
        return {"images": results}


class Qwen2VLPlugin(MMPluginMixin):
    def _preprocess_image(self, image: ImageObject, **kwargs) -> ImageObject:
        image = super()._preprocess_image(image, **kwargs)
        if min(image.width, image.height) < 28:
            width, height = max(image.width, 28), max(image.height, 28)
            image = image.resize((width, height))
        if image.width / image.height > 200:
            width, height = image.height * 180, image.height
            image = image.resize((width, height))
        if image.height / image.width > 200:
            width, height = image.width, image.width * 180
            image = image.resize((width, height))
        return image

    def _regularize_videos(self, videos: list[Any], **kwargs) -> dict[str, Any]:
        results, fps_per_video, durations, frames_indices = [], [], [], []
        for video in videos:
            frames: list[ImageObject] = []
            if _check_video_is_nested_images(video):
                for frame in video:
                    if (
                        not is_valid_image(frame)
                        and not isinstance(frame, dict)
                        and not os.path.exists(frame)
                    ):
                        raise ValueError("Invalid image found in video frames.")
                frames = list(video)
                fps_per_video.append(kwargs.get("video_fps", 2.0))
                durations.append(len(frames) / kwargs.get("video_fps", 2.0))
                frames_indices.append(list(range(len(frames))))
            else:
                container = av.open(video, "r")
                try:
                    video_stream = next(
                        stream for stream in container.streams if stream.type == "video"
                    )
                    video_stream.codec_context.thread_count = 1
                    sample_indices = self._get_video_sample_indices(video_stream, **kwargs)
                    original_fps = (
                        float(video_stream.average_rate)
                        if video_stream.average_rate is not None
                        and float(video_stream.average_rate) > 0
                        else float(kwargs.get("video_fps", 2.0))
                    )
                    frames_indices.append(
                        [idx / original_fps * kwargs.get("video_fps", 2.0) for idx in sample_indices]
                    )
                    sample_index_set = {int(idx) for idx in sample_indices}
                    container.seek(0)
                    for frame_idx, frame in enumerate(container.decode(video_stream)):
                        if frame_idx in sample_index_set:
                            frames.append(frame.to_image())
                    if len(frames) != len(sample_index_set):
                        frames.clear()
                        retry_container = av.open(video, "r")
                        try:
                            retry_stream = next(
                                stream
                                for stream in retry_container.streams
                                if stream.type == "video"
                            )
                            retry_stream.codec_context.thread_count = 1
                            retry_container.seek(0)
                            for frame_idx, frame in enumerate(retry_container.decode(retry_stream)):
                                if frame_idx in sample_index_set:
                                    frames.append(frame.to_image())
                        finally:
                            retry_container.close()
                    if len(frames) != len(sample_index_set):
                        raise RuntimeError(
                            f"Incomplete video decode after retry: path={video!s}, "
                            f"expected={len(sample_index_set)}, decoded={len(frames)}"
                        )
                    if video_stream.duration is None:
                        fps_per_video.append(kwargs.get("video_fps", 2.0))
                        durations.append(len(frames) / kwargs.get("video_fps", 2.0))
                    else:
                        fps_per_video.append(
                            len(sample_indices)
                            / float(video_stream.duration * video_stream.time_base)
                        )
                        durations.append(float(video_stream.duration * video_stream.time_base))
                finally:
                    container.close()
            if len(frames) % 2 != 0:
                frames.append(frames[-1])
            frames = self._regularize_images(frames, **kwargs)["images"]
            results.append(frames)
        return {
            "videos": results,
            "fps_per_video": fps_per_video,
            "durations": durations,
            "frames_indices": frames_indices,
        }


class Qwen3VLPlugin(Qwen2VLPlugin):
    """Pure-Python multimodal video regularizer matching the evaluated Qwen3-VL sampler."""

    def __init__(
        self,
        image_token: str = "<|image_pad|>",
        video_token: str = "<|video_pad|>",
        audio_token: str | None = None,
    ):
        self.image_token = image_token
        self.video_token = video_token
        self.audio_token = audio_token

    def _get_video_sample_indices(
        self,
        video_stream,
        video_fps: float,
        video_maxlen: int,
        **kwargs,
    ) -> list[int]:
        """Compute video sample indices with container-duration fallback for WebM/MP4."""
        stream_path = os.path.realpath(str(video_stream.container.name))
        total_frames = _get_video_frame_count_map().get(stream_path, video_stream.frames)
        duration_seconds: float | None = None
        if video_stream.duration is not None and video_stream.time_base is not None:
            duration_seconds = float(video_stream.duration * video_stream.time_base)
        elif video_stream.container.duration is not None:
            duration_seconds = float(video_stream.container.duration / av.time_base)

        if total_frames == 0 and duration_seconds is not None and video_stream.average_rate is not None:
            average_rate = float(video_stream.average_rate)
            if average_rate > 0:
                total_frames = max(1, math.floor(duration_seconds * average_rate))

        if total_frames == 0:
            return np.linspace(0, video_maxlen - 1, video_maxlen).astype(np.int32)

        if duration_seconds is None:
            sample_frames = min(total_frames, video_maxlen)
        else:
            sample_frames = max(1, math.floor(duration_seconds * video_fps))
        sample_frames = min(total_frames, video_maxlen, sample_frames)
        return np.linspace(0, total_frames - 1, sample_frames).astype(np.int32)

    def _regularize_videos(self, videos: list[Any], **kwargs) -> dict[str, Any]:
        results, fps_per_video, durations, frames_indices = [], [], [], []
        for video in videos:
            frames: list[ImageObject] = []
            if _check_video_is_nested_images(video):
                for frame in video:
                    if (
                        not is_valid_image(frame)
                        and not isinstance(frame, dict)
                        and not os.path.exists(frame)
                    ):
                        raise ValueError("Invalid image found in video frames.")
                frames = list(video)
                fps_per_video.append(kwargs.get("video_fps", 2.0))
                durations.append(len(frames) / kwargs.get("video_fps", 2.0))
                frames_indices.append(list(range(len(frames))))
            else:
                container = av.open(video, "r")
                try:
                    video_stream = next(
                        stream for stream in container.streams if stream.type == "video"
                    )
                    video_stream.codec_context.thread_count = 1
                    sample_indices = self._get_video_sample_indices(video_stream, **kwargs)
                    original_fps = (
                        float(video_stream.average_rate)
                        if video_stream.average_rate is not None
                        and float(video_stream.average_rate) > 0
                        else float(kwargs.get("video_fps", 2.0))
                    )
                    frames_indices.append(
                        [idx / original_fps * kwargs.get("video_fps", 2.0) for idx in sample_indices]
                    )
                    sample_index_set = {int(idx) for idx in sample_indices}
                    container.seek(0)
                    first_decode_error = None
                    try:
                        for frame_idx, frame in enumerate(container.decode(video_stream)):
                            if frame_idx in sample_index_set:
                                frames.append(frame.to_image())
                                if len(frames) == len(sample_index_set):
                                    break
                    except av.error.InvalidDataError as exc:
                        first_decode_error = exc

                    if first_decode_error is not None or len(frames) != len(sample_index_set):
                        frames.clear()
                        retry_container = av.open(video, "r")
                        try:
                            retry_stream = next(
                                stream
                                for stream in retry_container.streams
                                if stream.type == "video"
                            )
                            retry_stream.codec_context.thread_count = 1
                            retry_container.seek(0)
                            retry_decoded_count = 0
                            retry_collected_indices: set[int] = set()
                            retry_tail_frame = None
                            try:
                                for frame_idx, frame in enumerate(
                                    retry_container.decode(retry_stream)
                                ):
                                    retry_decoded_count = frame_idx + 1
                                    retry_tail_frame = frame
                                    if frame_idx in sample_index_set:
                                        frames.append(frame.to_image())
                                        retry_collected_indices.add(frame_idx)
                                        if len(frames) == len(sample_index_set):
                                            break
                            except av.error.InvalidDataError as exc:
                                raise RuntimeError(
                                    f"Invalid video decode after retry: path={video!s}"
                                ) from exc

                            missing_indices = sorted(sample_index_set - retry_collected_indices)
                            if (
                                frames
                                and retry_tail_frame is not None
                                and missing_indices
                                and missing_indices[0] >= retry_decoded_count
                            ):
                                tail_image = retry_tail_frame.to_image()
                                frames.extend(tail_image.copy() for _ in missing_indices)
                        finally:
                            retry_container.close()

                    if len(frames) != len(sample_index_set):
                        raise RuntimeError(
                            f"Incomplete video decode after retry: path={video!s}, "
                            f"expected={len(sample_index_set)}, decoded={len(frames)}"
                        )
                    if video_stream.duration is None:
                        fps_per_video.append(kwargs.get("video_fps", 2.0))
                        durations.append(len(frames) / kwargs.get("video_fps", 2.0))
                    else:
                        fps_per_video.append(
                            len(sample_indices)
                            / float(video_stream.duration * video_stream.time_base)
                        )
                        durations.append(float(video_stream.duration * video_stream.time_base))
                finally:
                    container.close()
            if len(frames) % 2 != 0:
                frames.append(frames[-1])
            frames = self._regularize_images(frames, **kwargs)["images"]
            results.append(frames)
        return {
            "videos": results,
            "fps_per_video": fps_per_video,
            "durations": durations,
            "frames_indices": frames_indices,
        }


class _Regularizer:
    def _regularize_video(
        self,
        video_path: str,
        *,
        video_fps: float = 2.0,
        video_maxlen: int = 32,
        image_max_pixels: int = 12288,
    ) -> dict[str, Any]:
        """Decode video at 2 FPS with a deterministic corrupt-metadata fallback."""
        kwargs = dict(
            image_max_pixels=image_max_pixels,
            image_min_pixels=4096,
            video_fps=video_fps,
            video_maxlen=video_maxlen,
        )
        try:
            regularized = self.video_plugin._regularize_videos([video_path], **kwargs)
            regularized["decode_route"] = "standard_regularizer"
            return regularized
        except RuntimeError as exc:
            if "Incomplete video decode after retry" not in str(exc):
                raise
        container = av.open(video_path, "r")
        try:
            stream = next(candidate for candidate in container.streams if candidate.type == "video")
            stream.codec_context.thread_count = 1
            original_fps = (
                float(stream.average_rate)
                if stream.average_rate is not None and float(stream.average_rate) > 0
                else 2.0
            )
            decoded = [frame.to_image() for frame in container.decode(stream)]
        finally:
            container.close()
        if not decoded:
            raise RuntimeError(f"Video has zero decodable frames: {video_path}")
        actual_duration = len(decoded) / original_fps
        sample_count = min(
            len(decoded), video_maxlen, max(1, math.floor(actual_duration * video_fps))
        )
        sample_indices = np.linspace(0, len(decoded) - 1, sample_count).astype(np.int32).tolist()
        frames = [decoded[index] for index in sample_indices]
        if len(frames) % 2 != 0:
            frames.append(frames[-1])
        frames = self.video_plugin._regularize_images(frames, **kwargs)["images"]
        return {
            "videos": [frames],
            "fps_per_video": [
                sample_count / actual_duration if actual_duration > 0 else video_fps
            ],
            "durations": [actual_duration],
            "frames_indices": [[index / original_fps * video_fps for index in sample_indices]],
            "decode_route": "actual_decodable_frames_fallback",
        }


frozen = types.SimpleNamespace(EvaluatedModel=_Regularizer)


class _FrameBase:
    model_family = "Human-Venus"

    def _frozen_frames(self, video_path: str) -> tuple[list[Image.Image], dict]:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

        helper = object.__new__(frozen.EvaluatedModel)
        helper.video_plugin = self.video_plugin
        regularized = frozen.EvaluatedModel._regularize_video(
            helper,
            video_path,
            video_fps=2.0,
            video_maxlen=32,
            image_max_pixels=112896,
        )
        frames = regularized["videos"][0]
        resized: list[Image.Image] = []
        input_sizes = []
        for frame in frames:
            image = frame.convert("RGB")
            height, width = smart_resize(
                image.height, image.width, factor=28, min_pixels=4096, max_pixels=112896
            )
            image = image.resize((width, height), Image.Resampling.BICUBIC)
            resized.append(image)
            input_sizes.append([height, width])
        rgb_digest = hashlib.sha256()
        for image in resized:
            rgb_digest.update(image.width.to_bytes(4, "little"))
            rgb_digest.update(image.height.to_bytes(4, "little"))
            rgb_digest.update(image.tobytes())
        scaled_indices = regularized["frames_indices"][0]
        audit = {
            "protocol_version": "p112896-f32-v1",
            "decode_route": regularized["decode_route"],
            "configured_video_fps": 2.0,
            "configured_video_maxlen": 32,
            "configured_video_max_pixels": 112896,
            "frames_after_even_padding": len(resized),
            "distinct_decoded_frames": len(
                {hashlib.sha256(x.tobytes()).hexdigest() for x in resized}
            ),
            "qwen_scaled_frame_indices": list(scaled_indices),
            "frame_timestamps_seconds": [float(value) / 2.0 for value in scaled_indices],
            "standardized_input_hxw": input_sizes,
            "standardized_rgb_sequence_sha256": rgb_digest.hexdigest(),
            "native_processor": "Human-Venus predecoded PIL frames",
            "template_audit": self.template_audit,
        }
        return (resized, audit)


class VideoSampler(_FrameBase):
    model_family = "Human-Venus"


def build_sampler():
    obj = object.__new__(VideoSampler)
    obj.video_plugin = Qwen3VLPlugin(
        image_token="<|image_pad|>", video_token="<|video_pad|>", audio_token=None
    )
    obj.template_audit = {"thinking": False, "source": "Human-Venus"}
    return obj
