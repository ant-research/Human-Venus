"""Standard Hugging Face model loader and deterministic generator for Human-Venus."""
from __future__ import annotations

from contextlib import nullcontext
import importlib
from pathlib import Path

from config import DEFAULT_MODEL_ID


def resolve_dtype(dtype: str = "auto"):
    """Map CLI dtype strings to torch dtypes or 'auto' (required for FP8)."""
    import torch

    key = str(dtype or "auto").strip().lower()
    mapping = {
        "auto": "auto",
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from auto, bfloat16, float16, float32")
    return mapping[key]


def load_model(
    model_path: str | Path = DEFAULT_MODEL_ID,
    device: str = "cuda:0",
    dtype: str = "auto",
    attn_implementation: str = "sdpa",
    local_files_only: bool = False,
):
    """Load a Human-Venus (BF16 or FP8) or compatible VLM checkpoint and processor."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_id = str(model_path)
    device_map = "auto" if str(device).strip().lower() == "auto" else {"": device}
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=resolve_dtype(dtype),
        attn_implementation=attn_implementation,
        device_map=device_map,
        local_files_only=local_files_only,
    ).eval()
    processor = AutoProcessor.from_pretrained(
        model_id,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    return model, processor


def _input_device(model):
    embed = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if embed is not None and hasattr(embed, "weight"):
        return embed.weight.device
    return next(model.parameters()).device


def _load_routed_runtime(model):
    if not hasattr(model.config, "ic_routing"):
        return None
    pkg = model.__class__.__module__.rsplit(".", 1)[0]
    try:
        return importlib.import_module(f"{pkg}.routed_runtime")
    except Exception:
        return None


def generate(
    model,
    processor,
    batch,
    max_new_tokens: int = 128,
    seed: int = 20260807,
):
    """Run deterministic greedy generation and capture sparse routing stats when available."""
    import torch

    dev = _input_device(model)
    batch = batch.to(dev)
    cut = batch.input_ids.shape[-1]

    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    autocast_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else nullcontext()
    )
    runtime_mod = _load_routed_runtime(model)

    if runtime_mod is not None:
        state = runtime_mod.Route(
            torch.tensor([[0, 1]], device=dev),
            torch.tensor([[0.5, 0.5]], device=dev),
            torch.full((1, 4), 0.25, device=dev),
        )
        state.capture_stats = True
        state.capture_aux = False
        state.stats = []
        state.aux_losses = []
        state.delta_enabled = True
        calls = [0]

        def prehook(_mod, _args):
            state.capture_stats = calls[0] == 0
            calls[0] += 1

        handle = model.register_forward_pre_hook(prehook)
        try:
            with torch.inference_mode(), autocast_ctx, runtime_mod.routing_context(state):
                out = model.generate(
                    **batch,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    use_cache=True,
                )
        finally:
            handle.remove()

        routes = [
            {
                "name": s["name"],
                "tokens": s["tokens"],
                "selected": s["selected"].cpu().tolist(),
                "weights_sum": s["weights_sum"].cpu().tolist(),
            }
            for s in state.stats
        ]
    else:
        with torch.inference_mode(), autocast_ctx:
            out = model.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                use_cache=True,
            )
        routes = []

    ids = out[0, cut:].detach().cpu().tolist()
    text = processor.tokenizer.decode(
        ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return text, ids, routes
