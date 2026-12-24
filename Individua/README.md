# Individua

Individua evaluates **Identity-Aware Human Understanding** with **5,000 questions**,
five dimensions and 18 subtasks (introduced in [Human-Venus, arXiv:2612.32047](https://arxiv.org/abs/2612.32047)).

| Code | Dimension | Questions |
|---|---|---:|
| PIB | Persistent Identity Binding | 1,000 |
| ISP | Instantaneous State Perception | 1,000 |
| TBM | Temporal Behavior Modeling | 1,000 |
| HIM | Human Interaction Modeling | 1,000 |
| ICR | Intent and Contextual Reasoning | 1,000 |

The package includes questions, answers, source mappings, reconstruction
metadata and evaluation code. Download the original images and videos from
their providers.

## Contents

```text
Individua/
├── README.md
├── requirements.txt
├── datasets.json
├── prepare.py
├── inference.py
├── evaluate.py
└── data/
    ├── questions.jsonl
    ├── answers.jsonl
    ├── media.json
    └── info.json
```

| Script | Purpose |
|---|---|
| `prepare.py` | Locate and check original files, rebuild benchmark inputs, verify prepared data |
| `inference.py` | Run a model adapter with resumable prediction output |
| `evaluate.py` | Validate predictions and calculate task, dimension and overall scores |

`questions.jsonl` contains the questions, options, task labels and media
references. `answers.jsonl` contains choice labels, caption atoms or
temporal intervals. `media.json` contains the required original file locations,
content identifiers for 3,046 source files and 3,811 reconstruction recipes. `info.json` summarizes
the benchmark counts.

## Subtasks

| Code | Subtask | Multiple choice | Focused description | Temporal localization | Total |
|---|---|---:|---:|---:|---:|
| PIB-1 | Matching across observations | 500 | -- | -- | 500 |
| PIB-2 | Pairwise identity judgments | 400 | -- | -- | 400 |
| PIB-3 | Identity continuity over time | 100 | -- | -- | 100 |
| ISP-1 | Holding and contact | 200 | 100 | -- | 300 |
| ISP-2 | Posture and local state | 200 | 50 | -- | 250 |
| ISP-3 | Attention and spatial relations | 150 | 100 | -- | 250 |
| ISP-4 | Appearance and scene context | 150 | 50 | -- | 200 |
| TBM-1 | Actions within an interval | 250 | 50 | -- | 300 |
| TBM-2 | Order of actions | 150 | 100 | -- | 250 |
| TBM-3 | Temporal localization | -- | -- | 300 | 300 |
| TBM-4 | Repetition and state changes | 150 | -- | -- | 150 |
| HIM-1 | Directed person–object relations | 200 | 100 | -- | 300 |
| HIM-2 | Changes in person–object relations | 150 | 50 | -- | 200 |
| HIM-3 | Direction of interpersonal actions | 200 | 100 | -- | 300 |
| HIM-4 | Participant roles and responses | 150 | 50 | -- | 200 |
| ICR-1 | Immediate goals | 320 | 80 | -- | 400 |
| ICR-2 | Enabling conditions and action dependencies | 280 | 70 | -- | 350 |
| ICR-3 | Outcomes and counterfactuals | 200 | 50 | -- | 250 |

The five dimension names and all 18 subtask names are also provided in
`data/info.json`, together with their question counts and response formats.

## Download the original data

| Dataset | Questions | Required files | Provider |
|---|---:|---:|---|
| Charades + Action Genome | 1,983 | 1,657 videos | [480p archive](https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades_v1_480.zip), [Action Genome](https://github.com/JingweiJ/ActionGenome) |
| Ego4D clips | 745 | 162 videos | [Ego4D access and downloads](https://ego4d-data.org/docs/start-here/) |
| VidOR | 1,272 | 666 videos | [VidOR downloads](https://xdshang.github.io/docs/vidor.html) |
| MEVID person crops | 1,000 | 561 images | [MEVID downloads](https://github.com/Kitware/MEVID) |

Use the source releases identified in the metadata: Charades 480p videos,
Ego4D v2 clips, official VidOR videos, and MEVID's released `bbox_train` JPEGs.
The selected Action Genome boxes and MEVID detail-crop coordinates are already
included; preparation does not require the full annotation pickle files or a
face detector. Source data follow their providers' access terms.

## Prepare the inputs

Use Python 3.10 or newer. Install dependencies and edit `datasets.json` to point
to the downloaded dataset directories:

```bash
python -m pip install -r requirements.txt
python prepare.py --source-roots datasets.json --output-root /path/to/Individua-data
```

Set the roots to the Charades directory containing `VIDEO_ID.mp4`, the Ego4D
`clips` directory, the merged/extracted VidOR video directory, and the MEVID
directory containing `bbox_train` (or `bbox_train` itself).

The script reconstructs Charades contact sheets and MEVID observation sheets,
and copies the original Ego4D/VidOR videos. It resumes verified outputs and
writes prepared media and its preparation report to the output directory.
A complete prepared set occupies approximately 11.8 GB.

```bash
# Check source files without rendering.
python prepare.py --source-roots datasets.json --output-root /path/to/Individua-data --check-only

# Verify an existing prepared set.
python prepare.py --output-root /path/to/Individua-data --verify
```

Image layouts, markers, crop coordinates, timestamps and ordering are recorded
in `media.json`. Reference rendering used Pillow 10.4.0's default font and FFmpeg 7.0.2
from imageio-ffmpeg 0.6.0 on Linux x86_64. Preparation checks exact file sizes for
copied videos and validates dimensions and decoding for rendered images (pass
`--strict-bytes` with `Pillow==10.4.0` to also enforce exact compressed byte sizes
on rendered images).

## Run a model

Create a Python adapter exposing `predict(item, media_paths)`. It receives one
public question and its ordered local media paths and returns one of:

```python
{"choice": "A"}
{"caption": "A brief description.", "atoms": ["canonical fact"]}
{"start": 1.5, "end": 4.2}
```

Disable audio in the adapter. Question IDs are added by the inference runner.
The runner reads questions and prepared media; it does not read answers or
source preparation metadata.

```bash
python inference.py --media-root /path/to/Individua-data --adapter my_adapter:predict \
  --output ../predictions.jsonl
python evaluate.py --predictions ../predictions.jsonl --output ../scores.json
```

## Metrics

Choice tasks use exact label accuracy. Focused descriptions use F1 over normalized
canonical atoms (Unicode NFKC, lowercase and punctuation/whitespace
normalization). When `atoms` is absent or is not a list, the runner and scorer
split `caption` at sentence boundaries, semicolons and line breaks, then trim
whitespace and hyphen bullets. An explicit atoms list takes precedence,
including an empty list. Temporal tasks
use interval IoU in seconds, with recall at 0.3/0.5/0.7 also reported.

The overall score averages subtasks within each dimension, then averages the
five dimensions. Missing predictions receive zero. Unknown or duplicate IDs
and malformed predictions are rejected. All 18 subtasks are required; use
`--allow-partial` only for diagnostic subsets.

## Citation

If you use **Individua** in your research, please cite our technical report ([arXiv:2612.32047](https://arxiv.org/abs/2612.32047) | [PDF](https://arxiv.org/pdf/2612.32047)):

```bibtex
@article{yi2026humanvenus,
  title={Human-Venus: A Vision-Language Model for Human-Centric Image and Video Understanding},
  author={Yi, Xiaoyang and Zhang, Wei and Guo, Qi and Zeng, Xiang and Niu, Tong and Huang, Yuge and Liu, Jian and Wang, Weiqiang},
  journal={arXiv preprint arXiv:2612.32047},
  year={2026}
}
```

## License

The benchmark scripts and original Individua annotations in this package are
released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for
third-party attribution and upstream dataset terms.

This package does **not** host or distribute any raw images or videos. Users
must download the original Charades, Action Genome, VidOR, Ego4D, and MEVID
files directly from their official providers and comply with each provider's
license and access terms (including non-commercial / academic-research
restrictions where applicable).
