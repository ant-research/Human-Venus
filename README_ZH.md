<div align="center">

# Human-Venus

**面向以人为中心的图像与视频理解多模态大模型**

<p align="center">Ant Group</p>

<p align="center"><a href="README.md">English</a> | <strong>简体中文</strong></p>

<p align="center">
<a href="https://arxiv.org/abs/2612.32047"><img src="https://img.shields.io/badge/arXiv-2612.32047-b31b1b.svg?logo=arxiv&logoColor=white" alt="arXiv 2612.32047"></a>
<a href="https://huggingface.co/AntResearch/Human-Venus"><img src="https://img.shields.io/badge/Hugging_Face-Human--Venus-FFD21E.svg?logo=huggingface&logoColor=000" alt="Human-Venus on Hugging Face"></a>
<a href="https://www.modelscope.cn/models/AntResearch/Human-Venus"><img src="https://img.shields.io/badge/ModelScope-Human--Venus-624AFF.svg?logo=modelscope&logoColor=white" alt="Human-Venus on ModelScope"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2EA44F.svg" alt="Apache License 2.0"></a>
</p>

[项目介绍](#项目介绍) · [模型架构](#模型架构) · [评测结果](#评测结果) · [快速开始](#快速开始) · [Individua 基准](#individua-基准) · [全量评测](#12-项全量评测套件) · [仓库结构](#仓库结构) · [引用](#引用)

</div>

## 项目介绍

**Human-Venus** 是基于 `Qwen3.5-27B` 构建的 27B 以人为中心多模态视觉语言大模型，围绕 **身份认知（Identity-Aware Human Understanding）** 五维框架设计。模型以“个体”作为基本分析单元，在单图、多图与视频输入中将人物持续不变的身份与随时间变化的外貌、状态、动作、人际/人-物交互及情境意图统一起来。

框架包含五个相互关联的能力维度：

- **持续身份绑定（PIB）**：跨视角、跨帧与跨镜头持续匹配并锁定同一人物。
- **瞬时状态感知（ISP）**：刻画特定时刻人物的外貌、姿态、视线、表情与空间定位。
- **时序行为建模（TBM）**：追踪动作演进阶段、先后顺序及精确时间边界。
- **人类交互建模（HIM）**：区分交互中的发起者与接受者角色，理解人-人与人-物定向交互。
- **意图与情境推理（ICR）**：结合前后文与社会/物理情境推断人物意图、前提条件与事件后果。

<p align="center">
  <img src="assets/paper-overview.png" width="100%" alt="个体层面的人本理解：现有评测缺口与 Identity-Aware Human Understanding 五维框架" /><br />
  <sub>图 1-1. 个体层面的人本理解：(a) 现有模型常见错误模式；(b) Individua 基准所涵盖的五个核心维度。</sub>
</p>

### 模型版本

| 模型 | 精度 | 权重体积 | 12 项均分 | 下载地址 |
|---|---|---:|---:|---|
| **Human-Venus** | BF16 | ~51.4 GiB | **71.37** | [Hugging Face](https://huggingface.co/AntResearch/Human-Venus) · [ModelScope](https://www.modelscope.cn/models/AntResearch/Human-Venus) |
| **Human-Venus-FP8** | FineGrainedFP8（`e4m3`，块 `[128, 128]`） | ~28.7 GiB | **71.35** | [Hugging Face](https://huggingface.co/AntResearch/Human-Venus-FP8) · [ModelScope](https://www.modelscope.cn/models/AntResearch/Human-Venus-FP8) |

## 模型架构

Human-Venus 将多源标注串联为以个体为中心的证据链（构建超过 62 万条多粒度训练样本），并在 `Qwen3.5-27B` 基座上进行多任务有监督微调：

- **融合共享低秩适配（Shared LoRA）**：在全部五个维度上联合学习通用的人本表征。
- **多模态条件稀疏专家路由**：在语言模型后 54 个 FFN 层（第 10–63 层）引入每层 4 个 rank-8 专家与动态 token 级 Top-2 路由（`ICQwen3_5ForConditionalGeneration`）。

<p align="center">
  <img src="assets/paper-architecture.png" width="100%" alt="Human-Venus 架构与共享+稀疏低秩专家路由示意" /><br />
  <sub>图 3-1. Human-Venus 架构与多任务微调示意：共享低秩适配器结合第 10–63 层 token 级 Top-2 稀疏专家路由。</sub>
</p>

## 评测结果

Human-Venus 在 **Individua** 总榜及 8 个公开以人为中心基准中的 7 个排名第一（领先主流开源与闭源模型），同时在 3 个通用视频理解基准上全部超越 `Qwen3.5-27B` 基座：

<p align="center">
  <a href="https://paperswithcode.co/api/v1/papers/2612.32047/leaderboard-badge-link?eval=55102"><img src="https://paperswithcode.co/api/v1/papers/2612.32047/leaderboard-badge.svg?eval=55102&live=1" alt="Papers with Code: SOTA on FAVOR-Bench" /></a>
  <a href="https://paperswithcode.co/api/v1/papers/2612.32047/leaderboard-badge-link?eval=55101"><img src="https://paperswithcode.co/api/v1/papers/2612.32047/leaderboard-badge.svg?eval=55101&live=1" alt="Papers with Code: SOTA on MotionBench" /></a>
  <a href="https://paperswithcode.co/api/v1/papers/2612.32047/leaderboard-badge-link?eval=55103"><img src="https://paperswithcode.co/api/v1/papers/2612.32047/leaderboard-badge.svg?eval=55103&live=1" alt="Papers with Code: SOTA on NExT-QA" /></a>
</p>

<p align="center">
  <img src="assets/paper-results.png" width="96%" alt="Human-Venus 在 8 个公开人本基准与 Individua 五维上的雷达对比图" /><br />
  <sub>图 1. 8 个公开以人为中心基准（左）与 Individua 五大维度（右）成绩对比。</sub>
</p>

| 评测基准 | 题目数 | Human-Venus (BF16) |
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
| **12 项宏平均** | — | **71.37** |

> 在全部 12 项基准（共 80,591 题）上，`Human-Venus-FP8` 几乎无精度损失（12 项宏平均 **71.35** vs. BF16 **71.37**，量化配置详见 [AntResearch/Human-Venus-FP8](https://huggingface.co/AntResearch/Human-Venus-FP8)）。

## 快速开始

### 1. 安装依赖

需要 Python 3.10+ 及支持 `Qwen3.5`（FP8 版本需支持 `FineGrainedFP8`）的 `transformers` 版本：

```bash
git clone https://github.com/ant-research/Human-Venus.git
cd Human-Venus
pip install -r requirements.txt
```

### 2. 下载模型权重

支持代码内直接按仓库 ID 加载，也可提前通过 Hugging Face 或 ModelScope 下载至本地：

```bash
# 方式一：ModelScope（国内推荐）
pip install -U modelscope
modelscope download --model AntResearch/Human-Venus --local_dir ./checkpoints/Human-Venus
# 下载 FP8 量化权重：
modelscope download --model AntResearch/Human-Venus-FP8 --local_dir ./checkpoints/Human-Venus-FP8

# 方式二：Hugging Face
pip install -U huggingface_hub
huggingface-cli download AntResearch/Human-Venus --local-dir ./checkpoints/Human-Venus
# 下载 FP8 量化权重：
huggingface-cli download AntResearch/Human-Venus-FP8 --local-dir ./checkpoints/Human-Venus-FP8
```

### 3. 命令行推理（`infer.py`）

```bash
# 单图推理
python infer.py \
  --model AntResearch/Human-Venus \
  --image /path/to/image.jpg \
  --question "Describe the posture and action of the main person in the image."

# 多图推理
python infer.py \
  --model AntResearch/Human-Venus \
  --image /path/to/frame1.jpg /path/to/frame2.jpg \
  --question "Is this the same person across both images?"

# 视频推理（2 FPS，最多采样 32 帧）
python infer.py \
  --model AntResearch/Human-Venus \
  --video /path/to/clip.mp4 \
  --question "What does the person do after picking up the cup?"

# 使用 FP8 权重推理（指定 --dtype auto）
python infer.py \
  --model AntResearch/Human-Venus-FP8 \
  --dtype auto \
  --video /path/to/clip.mp4 \
  --question "Describe the interaction between the two people."
```

### 4. Python API（`transformers`）

Human-Venus 在模型仓库中包含自定义模型代码（`configuration_ic.py`、`modeling_ic.py`、`ffn_layers.py`、`routed_runtime.py`），加载时请传入 `trust_remote_code=True`：

```python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "AntResearch/Human-Venus"  # FP8 版本填 "AntResearch/Human-Venus-FP8" 并将 torch_dtype 设为 "auto"

model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,  # FP8 版本请使用 "auto"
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

## Individua 基准

[`Individua/`](Individua/README.md) 包含完整的 **5,000 道题目**，覆盖 **Identity-Aware Human Understanding** 的 5 个维度与 **18 个子任务**：

| 维度代码 | 维度名称 | 题目数 |
|---|---|---:|
| PIB | 持续身份绑定（Persistent Identity Binding） | 1,000 |
| ISP | 瞬时状态感知（Instantaneous State Perception） | 1,000 |
| TBM | 时序行为建模（Temporal Behavior Modeling） | 1,000 |
| HIM | 人类交互建模（Human Interaction Modeling） | 1,000 |
| ICR | 意图与情境推理（Intent and Contextual Reasoning） | 1,000 |

为遵循上游公开数据集协议，`Individua/` **仅开源问答标注、素材索引、重建配方与评测脚本**（共约 `6.1 MB`），**不托管、不分发**任何原始图片或视频。用户按原协议从 Charades、Action Genome、VidOR、Ego4D、MEVID 官方渠道下载原始素材后，可通过 `Individua/prepare.py` 在本地重建并校验全部 3,811 份视觉输入：

```bash
# 1. 本地重建并校验 3,811 份视觉输入
cd Individua
pip install -r requirements.txt
# 编辑 datasets.json 填写本地上游数据集路径
python prepare.py --source-roots datasets.json --output-root /path/to/Individua-data
cd ..

# 2. 使用内置适配器评测 Human-Venus
PYTHONPATH=. HUMAN_VENUS_MODEL=AntResearch/Human-Venus \
  python Individua/inference.py \
  --media-root /path/to/Individua-data \
  --adapter individua_adapter:predict \
  --output outputs/individua_predictions.jsonl

# 3. 计算五维宏平均与 18 个子任务成绩
python Individua/evaluate.py \
  --predictions outputs/individua_predictions.jsonl \
  --output outputs/individua_scores.json
```

完整的 18 子任务说明、上游数据集下载链接、自定义模型适配器接口与打分规范请见 [`Individua/README.md`](Individua/README.md)。

## 12 项全量评测套件

[`evaluation/`](evaluation/README.md) 提供覆盖全部 12 项基准的独立评测脚本（`Individua.py`、`HumanVBench.py`、`HumanSense.py`、`MotionBench.py`、`FAVOR.py`、`HAIC.py`、`NExT-QA.py`、`IntentBench.py`、`MVBench.py`、`PerceptionTest.py`、`Video-Holmes.py`、`Human-MME.py`），支持多卡分片推理与确定性打分。

各基准 Manifest JSONL 格式、多卡分片命令及 Human-MME 可选语义打分依赖请见 [`evaluation/README.md`](evaluation/README.md)。

## 仓库结构

```text
Human-Venus/
├── assets/                 # 论文框架图、模型架构图与评测雷达图
├── Individua/              # Individua 基准包（5,000 题标注、参考答案、重建与打分脚本）
├── evaluation/             # Individua + 11 个公开基准的完整可复现评测套件
├── infer.py                # 独立推理 CLI（支持单图 / 多图 / 视频，兼容 BF16 & FP8）
├── individua_adapter.py    # 对接 Individua/inference.py 的 Human-Venus 适配器
├── requirements.txt        # 核心 Python 依赖
├── README.md / README_ZH.md
├── CONTRIBUTING.md         # 社区贡献指南
├── CODE_OF_CONDUCT.md      # 行为准则
├── SECURITY.md             # 安全漏洞报告政策
├── LICENSE                 # Apache License 2.0
├── NOTICE                  # 第三方声明与上游数据集许可提示
└── CITATION.cff            # 引用元数据（支持 GitHub 一键引用）
```

## 引用

如果 **Human-Venus** 或 **Individua** 对您的研究有所帮助，欢迎引用我们的技术报告（[arXiv:2612.32047](https://arxiv.org/abs/2612.32047) | [PDF](https://arxiv.org/pdf/2612.32047)）：

```bibtex
@article{yi2026humanvenus,
  title={Human-Venus: A Vision-Language Model for Human-Centric Image and Video Understanding},
  author={Yi, Xiaoyang and Zhang, Wei and Guo, Qi and Zeng, Xiang and Niu, Tong and Huang, Yuge and Liu, Jian and Wang, Weiqiang},
  journal={arXiv preprint arXiv:2612.32047},
  year={2026}
}
```

## 开源协议

本仓库的代码、模型权重及原创 Individua 问答标注采用 [Apache License 2.0](LICENSE) 协议开源。第三方署名与上游数据集使用条款请见 [NOTICE](NOTICE)，论文配图说明请见 [`assets/README.md`](assets/README.md)。

本仓库**不分发** Charades、Action Genome、VidOR、Ego4D、MEVID 或其他外部公开基准的任何原始图像与视频文件，使用者需自行从官方渠道获取原始视觉素材并遵守相应协议。

---

<p align="center">
© 2026 Human-Venus Authors (Ant Group).<br />
本项目基于 Apache License 2.0 协议开源，供学术研究与开源社区使用。
</p>
