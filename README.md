<div align="center">

# Human-Venus

**A Vision-Language Model for Human-Centric Image and Video Understanding**

<p align="center">Ant Group</p>

<p align="center"><strong>English</strong> | <a href="README_ZH.md">简体中文</a></p>

<p align="center">
<a href="https://arxiv.org/abs/2612.32047"><img src="https://img.shields.io/badge/arXiv-2612.32047-b31b1b.svg?logo=arxiv&logoColor=white" alt="arXiv 2612.32047"></a>
<a href="https://huggingface.co/AntResearch/Human-Venus"><img src="https://img.shields.io/badge/Hugging_Face-Human--Venus-FFD21E.svg?logo=huggingface&logoColor=000" alt="Human-Venus on Hugging Face"></a>
<a href="https://www.modelscope.cn/models/AntResearch/Human-Venus"><img src="https://img.shields.io/badge/ModelScope-Human--Venus-624AFF.svg?logo=modelscope&logoColor=white" alt="Human-Venus on ModelScope"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2EA44F.svg" alt="Apache License 2.0"></a>
</p>

[Overview](#overview) · [Architecture](#architecture) · [Results](#results) · [Quick Start](#quick-start) · [Individua](#individua-benchmark) · [Evaluation](#12-benchmark-evaluation-suite) · [Code Map](#code-map) · [Citation](#citation)

</div>

## Overview

**Human-Venus** is a 27B vision-language model built on `Qwen3.5-27B` under the **Identity-Aware Human Understanding** framework. Taking the individual as the unit of analysis, it connects a person's enduring identity across observations with their instantaneous states, temporal behaviors, human–object/interpersonal interactions, and intentions in context across single-image, multi-image, and video inputs.

- **Persistent Identity Binding (PIB)**: Track and re-identify the same individual across viewpoints, frames, and camera cuts.
- **Instantaneous State Perception (ISP)**: Capture fine-grained appearance, posture, gaze, expression, and spatial grounding at a moment.
- **Temporal Behavior Modeling (TBM)**: Follow action phases, ordering, and temporal boundaries as a person's state evolves.
- **Human Interaction Modeling (HIM)**: Distinguish initiator/recipient roles and directed human–human or human–object interactions.
- **Intent and Contextual Reasoning (ICR)**: Infer goals, enabling conditions, and consequences from surrounding social and physical context.

<p align="center">
  <img src="assets/paper-overview.png" width="100%" alt="Human understanding at the individual level: evaluation gaps and the five dimensions of Identity-Aware Human Understanding" /><br />
  <sub>Figure 1-1. Human understanding at the individual level: (a) common failure modes in existing evaluations, and (b) the five interrelated dimensions of Identity-Aware Human Understanding evaluated in Individua.</sub>
</p>

### Model Checkpoints

| Model | Precision | Size | 12-Bench Mean | Download |
|---|---|---:|---:|---|
| **Human-Venus** | BF16 | ~51.4 GiB | **71.37** | [Hugging Face](https://huggingface.co/AntResearch/Human-Venus) · [ModelScope](https://www.modelscope.cn/models/AntResearch/Human-Venus) |
| **Human-Venus-FP8** | FineGrainedFP8 (`e4m3`, block `[128, 128]`) | ~28.7 GiB | **71.35** | [Hugging Face](https://huggingface.co/AntResearch/Human-Venus-FP8) · [ModelScope](https://www.modelscope.cn/models/AntResearch/Human-Venus-FP8) |

## Architecture

Human-Venus links annotations from diverse sources into person-specific evidence chains (over 620,000 training examples at multiple levels of detail) and performs multitask supervised fine-tuning on `Qwen3.5-27B` with:

- **Merged shared low-rank adaptation** learning unified human-centric representations across all five dimensions.
- **Multimodally conditioned sparse expert routing** across 54 routed feed-forward layers (layers 10–63), each equipped with 4 rank-8 experts and dynamic token-level Top-2 routing (`ICQwen3_5ForConditionalGeneration`).

<p align="center">
  <img src="assets/paper-architecture.png" width="100%" alt="Human-Venus architecture and shared plus sparse low-rank expert routing" /><br />
  <sub>Figure 3-1. Human-Venus architecture and multitask supervised fine-tuning with shared low-rank adapters and token-level Top-2 sparse expert routing across layers 10–63.</sub>
</p>

## Results

Human-Venus ranks first overall on **Individua** and on seven of eight public human-centric benchmarks—ahead of leading open-source and closed-source models—while outperforming its `Qwen3.5-27B` base model on all three general video benchmarks:

<p align="center">
  <a href="https://paperswithcode.co/api/v1/papers/2612.32047/leaderboard-badge-link?eval=55102"><img src="https://paperswithcode.co/api/v1/papers/2612.32047/leaderboard-badge.svg?eval=55102&live=1" alt="Papers with Code: SOTA on FAVOR-Bench" /></a>
  <a href="https://paperswithcode.co/api/v1/papers/2612.32047/leaderboard-badge-link?eval=55101"><img src="https://paperswithcode.co/api/v1/papers/2612.32047/leaderboard-badge.svg?eval=55101&live=1" alt="Papers with Code: SOTA on MotionBench" /></a>
  <a href="https://paperswithcode.co/api/v1/papers/2612.32047/leaderboard-badge-link?eval=55103"><img src="https://paperswithcode.co/api/v1/papers/2612.32047/leaderboard-badge.svg?eval=55103&live=1" alt="Papers with Code: SOTA on NExT-QA" /></a>
</p>

<p align="center">
  <img src="assets/paper-results.png" width="96%" alt="Human-Venus benchmark radar plots across eight public human-centric benchmarks and five Individua dimensions" /><br />
  <sub>Figure 1. Performance across eight public human-centric benchmarks (left) and the five dimensions of Individua (right).</sub>
</p>

| Benchmark | Questions | Human-Venus (BF16) |
|---|---:|---:|
| **Individua** | 5,000 | **66.51** |
| HumanVBench | 1,923 | 66.51 |
| HumanSense | 3,291 | 68.64 |
| MotionBench | 4,018 | 69.11 |
| FAVOR | 8,184 | 66.20 |
| HAICBench | 2,000 | 73.50 |
| NExT-QA | 8,564 | 87.21 |
| IntentBench | 2,689 | 66.60 |
| MVBench | 4,000 | 76.88 |
| Perception Test | 19,140 | 83.78 |
| Video-Holmes | 1,837 | 52.75 |
| Human-MME | 19,945 | 78.69 |
| **12-Bench Mean** | — | **71.37** |

> Across all 12 benchmarks (80,591 questions in total), `Human-Venus-FP8` preserves virtually identical accuracy (**71.35** vs. **71.37** macro mean; see [AntResearch/Human-Venus-FP8](https://huggingface.co/AntResearch/Human-Venus-FP8) for quantization details).

## Quick Start

### 1. Installation

Requires Python 3.10+ and a `transformers` release supporting `Qwen3.5` (and `FineGrainedFP8` for the FP8 checkpoint):

```bash
git clone https://github.com/ant-research/Human-Venus.git
cd Human-Venus
pip install -r requirements.txt
```

### 2. Download Checkpoints

Checkpoints can be loaded directly by repo ID or downloaded locally from Hugging Face or ModelScope:

```bash
# Option A: Hugging Face
pip install -U huggingface_hub
huggingface-cli download AntResearch/Human-Venus --local-dir ./checkpoints/Human-Venus
# Or the FP8 checkpoint:
huggingface-cli download AntResearch/Human-Venus-FP8 --local-dir ./checkpoints/Human-Venus-FP8

# Option B: ModelScope (recommended in mainland China)
pip install -U modelscope
modelscope download --model AntResearch/Human-Venus --local_dir ./checkpoints/Human-Venus
# Or the FP8 checkpoint:
modelscope download --model AntResearch/Human-Venus-FP8 --local_dir ./checkpoints/Human-Venus-FP8
```

### 3. CLI Inference (`infer.py`)

```bash
# Single image
python infer.py \
  --model AntResearch/Human-Venus \
  --image /path/to/image.jpg \
  --question "Describe the posture and action of the main person in the image."

# Multiple images
python infer.py \
  --model AntResearch/Human-Venus \
  --image /path/to/frame1.jpg /path/to/frame2.jpg \
  --question "Is this the same person across both images?"

# Video (2 FPS, up to 32 frames)
python infer.py \
  --model AntResearch/Human-Venus \
  --video /path/to/clip.mp4 \
  --question "What does the person do after picking up the cup?"

# FP8 checkpoint (pass --dtype auto)
python infer.py \
  --model AntResearch/Human-Venus-FP8 \
  --dtype auto \
  --video /path/to/clip.mp4 \
  --question "Describe the interaction between the two people."
```

### 4. Python API (`transformers`)

Human-Venus ships custom modeling files (`configuration_ic.py`, `modeling_ic.py`, `ffn_layers.py`, `routed_runtime.py`) inside the checkpoint repository, so pass `trust_remote_code=True`:

```python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "AntResearch/Human-Venus"  # or "AntResearch/Human-Venus-FP8" with torch_dtype="auto"

model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,  # use "auto" for Human-Venus-FP8
    attn_implementation="sdpa",
    device_map="auto",
).eval()
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

image = Image.open("example.jpg").convert("RGB")
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Describe the posture and action of the main person in the image."},
        ],
    }
]

prompt = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(model.device)

with torch.inference_mode():
    output_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)

generated = output_ids[:, inputs.input_ids.shape[1]:]
print(processor.batch_decode(generated, skip_special_tokens=True)[0])
```

## Individua Benchmark

[`Individua/`](Individua/README.md) provides the complete **5,000-question** benchmark across the five dimensions of **Identity-Aware Human Understanding** and **18 subtasks**:

| Code | Dimension | Questions |
|---|---|---:|
| PIB | Persistent Identity Binding | 1,000 |
| ISP | Instantaneous State Perception | 1,000 |
| TBM | Temporal Behavior Modeling | 1,000 |
| HIM | Human Interaction Modeling | 1,000 |
| ICR | Intent and Contextual Reasoning | 1,000 |

To respect upstream dataset licenses, `Individua/` distributes **annotations, source mappings, reconstruction recipes, and evaluation scripts only** (`~6.1 MB` total) and does **not** host or redistribute any raw images or videos. Download the source media directly from Charades, Action Genome, VidOR, Ego4D, and MEVID, then reconstruct and verify all 3,811 inputs locally with `Individua/prepare.py`:

```bash
# 1. Reconstruct and verify the 3,811 local benchmark inputs
cd Individua
pip install -r requirements.txt
# Edit datasets.json to point to your locally downloaded upstream datasets
python prepare.py --source-roots datasets.json --output-root /path/to/Individua-data
cd ..

# 2. Evaluate Human-Venus via the built-in adapter
PYTHONPATH=. HUMAN_VENUS_MODEL=AntResearch/Human-Venus \
  python Individua/inference.py \
  --media-root /path/to/Individua-data \
  --adapter individua_adapter:predict \
  --output outputs/individua_predictions.jsonl

# 3. Compute five-dimension macro and per-subtask scores
python Individua/evaluate.py \
  --predictions outputs/individua_predictions.jsonl \
  --output outputs/individua_scores.json
```

See [`Individua/README.md`](Individua/README.md) for the full 18-subtask breakdown, upstream dataset links, adapter contract, and scoring specification.

## 12-Benchmark Evaluation Suite

[`evaluation/`](evaluation/README.md) provides the standalone evaluation scripts (`Individua.py`, `HumanVBench.py`, `HumanSense.py`, `MotionBench.py`, `FAVOR.py`, `HAIC.py`, `NExT-QA.py`, `IntentBench.py`, `MVBench.py`, `PerceptionTest.py`, `Video-Holmes.py`, `Human-MME.py`) with multi-GPU sharding and deterministic scoring across all 12 benchmarks.

See [`evaluation/README.md`](evaluation/README.md) for manifest JSONL schemas, sharded multi-GPU commands, and optional Human-MME semantic scoring dependencies.

## Code Map

```text
Human-Venus/
├── assets/                 # Paper overview, architecture, and benchmark result figures
├── Individua/              # Individua benchmark (5,000 QAs, answers, recipes, evaluator)
├── evaluation/             # Reproducible evaluation suite for Individua + 11 public benchmarks
├── infer.py                # Standalone CLI inference (image / multi-image / video, BF16 & FP8)
├── individua_adapter.py    # Human-Venus adapter for Individua/inference.py
├── requirements.txt        # Core Python dependencies
├── README.md / README_ZH.md
├── CONTRIBUTING.md         # Contribution guidelines
├── CODE_OF_CONDUCT.md      # Community code of conduct
├── SECURITY.md             # Security vulnerability reporting policy
├── LICENSE                 # Apache License 2.0
├── NOTICE                  # Attribution and third-party dataset notice
└── CITATION.cff            # Citation metadata (GitHub "Cite this repository")
```

## Citation

If you find **Human-Venus** or **Individua** useful in your research, please cite our technical report ([arXiv:2612.32047](https://arxiv.org/abs/2612.32047) | [PDF](https://arxiv.org/pdf/2612.32047)):

```bibtex
@article{yi2026humanvenus,
  title={Human-Venus: A Vision-Language Model for Human-Centric Image and Video Understanding},
  author={Yi, Xiaoyang and Zhang, Wei and Guo, Qi and Zeng, Xiang and Niu, Tong and Huang, Yuge and Liu, Jian and Wang, Weiqiang},
  journal={arXiv preprint arXiv:2612.32047},
  year={2026}
}
```

## License

The code, model weights, and original Individua annotations in this repository are licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attribution and upstream dataset terms, and [`assets/README.md`](assets/README.md) for figure attribution.

This repository does **not** distribute any raw visual media from Charades, Action Genome, VidOR, Ego4D, MEVID, or any external public benchmark. Users must obtain the original visual media from their official providers and comply with all applicable provider license terms.

---

<p align="center">
© 2026 Human-Venus Authors (Ant Group).<br />
Released for research and open-source community use under the Apache License 2.0.
</p>
