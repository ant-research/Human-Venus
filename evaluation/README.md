# Human-Venus Evaluation Suite

This directory provides the reproducible evaluation scripts, video/image sampling pipelines, response parsers, and scoring code used to evaluate **Human-Venus** (BF16 and FP8) across **Individua** and **11 public benchmarks** (80,591 questions in total).

All evaluations use deterministic greedy decoding (`do_sample=False`, `num_beams=1`, `enable_thinking=False`) with visual inputs only (no audio or external subtitles).

## Supported Benchmarks

| Script | Benchmark | Questions | Sampling / Input Protocol | Max New Tokens | Human-Venus (BF16) |
|---|---|---:|---|---:|---:|
| [`Individua.py`](Individua.py) | **Individua** | 5,000 | Native image / 2 FPS, max 32f, 112,896 px | 16 / 256 / 64 | **66.51** |
| [`HumanVBench.py`](HumanVBench.py) | HumanVBench | 1,923 | 2 FPS, max 32f, 112,896 px | 8 | 66.51 |
| [`HumanSense.py`](HumanSense.py) | HumanSense | 3,291 | 2 FPS, max 32f, 112,896 px | 128 | 68.64 |
| [`MotionBench.py`](MotionBench.py) | MotionBench | 4,018 | 48 uniform frames, 151,200 px | 128 | 69.11 |
| [`FAVOR.py`](FAVOR.py) | FAVOR | 8,184 | 2 FPS, max 32f, 112,896 px | 8 | 66.20 |
| [`HAIC.py`](HAIC.py) | HAICBench | 2,000 | 2 FPS, max 32f, 401,408 px | 128 | 73.50 |
| [`NExT-QA.py`](NExT-QA.py) | NExT-QA | 8,564 | 2 FPS, max 32f, 112,896 px | 8 | 87.21 |
| [`IntentBench.py`](IntentBench.py) | IntentBench | 2,689 | 2 FPS, max 32f, 112,896 px | 2,048 | 66.60 |
| [`MVBench.py`](MVBench.py) | MVBench | 4,000 | 32 uniform frames, 200,704 px | 128 | 76.88 |
| [`PerceptionTest.py`](PerceptionTest.py) | Perception Test | 19,140 | 2 FPS, max 32f, bicubic up to 401,408 px | 2,048 | 83.78 |
| [`Video-Holmes.py`](Video-Holmes.py) | Video-Holmes | 1,837 | 64 uniform frames, 401,408 px | 128 | 52.75 |
| [`Human-MME.py`](Human-MME.py) | Human-MME | 19,945 | 1080p static / 4-panel + question-bracket | 1,024 | 78.69 |
| — | **12-Bench Mean** | — | — | — | **71.37** |

## Evaluating on Individua (Ready Out of the Box)

`Individua/` in this repository already includes the 5,000 public questions, answers, and reconstruction recipes. After reconstructing the visual inputs locally with [`Individua/prepare.py`](../Individua/prepare.py):

```bash
# Single-GPU inference (supports both AntResearch/Human-Venus and AntResearch/Human-Venus-FP8)
python evaluation/Individua.py \
  --model AntResearch/Human-Venus \
  --media-root /path/to/Individua-data \
  --output outputs/individua/shard0.jsonl

# Multi-GPU sharded inference (e.g., 8 GPUs)
for i in $(seq 0 7); do
  python evaluation/Individua.py \
    --model AntResearch/Human-Venus \
    --media-root /path/to/Individua-data \
    --device cuda:$i \
    --shard-index $i --num-shards 8 \
    --output outputs/individua/shard${i}.jsonl &
done
wait

# Parse and score all shards
python evaluation/Individua.py \
  --score \
  --predictions outputs/individua/shard*.jsonl \
  --output outputs/individua/eval
```

You can also evaluate Human-Venus via the model-agnostic [`Individua/inference.py`](../Individua/inference.py) runner using the provided [`individua_adapter.py`](../individua_adapter.py):

```bash
HUMAN_VENUS_MODEL=AntResearch/Human-Venus python Individua/inference.py \
  --media-root /path/to/Individua-data \
  --adapter individua_adapter:predict \
  --output outputs/individua_predictions.jsonl
python Individua/evaluate.py \
  --predictions outputs/individua_predictions.jsonl \
  --output outputs/individua_scores.json
```

## Evaluating on Public Benchmarks

To respect third-party dataset licenses, this repository does not redistribute external benchmark media or manifests. Download each public benchmark from its official release, prepare a JSONL manifest named `<benchmark_key>.jsonl` inside `--data-root` (or `HUMAN_VENUS_EVAL_DATA_ROOT`), and run the corresponding script:

```bash
# Example: 8-GPU evaluation on HAICBench
for i in $(seq 0 7); do
  python evaluation/HAIC.py \
    --model AntResearch/Human-Venus \
    --data-root /path/to/manifests \
    --media-root /path/to/videos \
    --device cuda:$i \
    --shard-index $i --num-shards 8 \
    --output outputs/haic/shard${i}.jsonl &
done
wait

python evaluation/HAIC.py \
  --score \
  --data-root /path/to/manifests \
  --predictions outputs/haic/shard*.jsonl \
  --output outputs/haic/score.json
```

To evaluate the FP8 checkpoint, pass `--model AntResearch/Human-Venus-FP8 --dtype auto`. To validate manifests and preprocessing on CPU without loading model weights, pass `--check-inputs --limit 4`.

### Manifest JSONL Schemas

Each line in `<data-root>/<benchmark_key>.jsonl` is a JSON object. Relative `video` / `source_media` paths are resolved against `--media-root` (or the manifest directory if `--media-root` is omitted).

1. **Fixed-video benchmarks (`haic.jsonl`, `motionbench.jsonl`)**:
   ```json
   {"sample_key": "haic:0001", "benchmark": "haic", "task": "Interaction", "video": "videos/clip.mp4", "prompt": "...", "option_num": 4, "answer": "A"}
   ```
2. **Standard 2 FPS video benchmarks (`humanvbench.jsonl`, `favor.jsonl`, `humansense.jsonl`, `nextqa.jsonl`)**:
   - `humanvbench`, `favor`: `sample_key`, `task`, `video`, `prompt`, `option_num`, `answer`
   - `nextqa`: `sample_key`, `task`, `video`, `prompt`, `answer`
   - `humansense`: `sample_key`, `task`, `video`, `prompt`, `question_pattern`, `options`, `answer`
3. **Detailed-contract video benchmarks (`video_holmes.jsonl`, `mvbench.jsonl`)**:
   ```json
   {"sample_key": "holmes:1", "benchmark": "video_holmes", "task": "SR", "source_media": "videos/clip.mp4", "prompt": "...", "choices": ["...", "..."], "answer_letter": "A"}
   ```
   Optional temporal bounds for clip-level benchmarks (e.g., MVBench): `"bounded": true, "start": 1.5, "end": 8.0`.
4. **Native / interpolated video benchmarks (`perception_test.jsonl`, `intentbench.jsonl`)**:
   ```json
   {"sample_key": "pt:0001", "task": "mc_question", "video": "videos/clip.mp4", "prompt": "...", "native": {"kind": "choice", "choices": ["A", "B", "C"], "answer": "A"}}
   ```
5. **Human-MME (`human_mme_project_8D.jsonl`)**:
   Pass `--humanmme-root /path/to/Human-MME` (the extracted official Human-MME directory containing per-sample `qa.json` files and images). Each row provides `sample_key`, `task`, `qa_path` (relative directory containing `qa.json`), `prompt`, and `_extra` metadata (`row_index`, `qa_path`, `q_type`, `a_type`, `ground_truth`, `ground_truth_width`, `ground_truth_height`).

### Optional Dependencies for Human-MME Scoring

Running `evaluation/Human-MME.py --score` computes BERTScore (`FacebookAI/roberta-large`), Sentence-BERT cosine similarity (`sentence-transformers/all-MiniLM-L6-v2`), NLTK word tokenization, and SciPy rank correlation:

```bash
pip install scipy nltk bert-score sentence-transformers
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

You can point to local offline copies of the scoring models via `HUMANMME_ROBERTA_MODEL`, `HUMANMME_SBERT_MODEL`, or `HUMANMME_MODEL_DIR` (with `HUMANMME_LOCAL_FILES_ONLY=1`).
