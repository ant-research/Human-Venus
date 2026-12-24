"""Formal, fail-closed scorer for Human-MME (19,945 questions, 8 dimensions)."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

EXPECTED = 19945
FORMAL_NAME = "Human-MME-public19945-project-defined-8D-v1"
ROOT = Path(__file__).resolve().parent
SPEC = ROOT / "assets/humanmme_scoring.json"
SPEC_SHA = "49bc0c8ed04a6cd024caf12cbd81e19fecd158b3c05323e6a8dbe47a9242f70e"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def bounding_box_iou(box1: list[float], box2: list[float]) -> float:
    x1, y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    x2, y2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    if x1 >= x2 or y1 >= y2:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def max_guess_format_iou(guess: Any, gt: list[float], width: float, height: float) -> float:
    if not isinstance(guess, list) or len(guess) != 4 or any(x is None for x in guess):
        return 0.0
    try:
        guess = [float(x) for x in guess]
    except Exception:
        return 0.0
    if all(0 <= x <= 1 for x in guess):
        return bounding_box_iou(guess, gt)
    candidates = [
        bounding_box_iou([guess[0] / width, guess[1] / height, guess[2] / width, guess[3] / height], gt)
    ]
    if max(width, height) > 1920 or min(width, height) > 1080:
        scale = min(1920 / max(width, height), 1080 / min(width, height))
        candidates.append(
            bounding_box_iou(
                [
                    guess[0] / (width * scale),
                    guess[1] / (height * scale),
                    guess[2] / (width * scale),
                    guess[3] / (height * scale),
                ],
                gt,
            )
        )
    if all(0 <= x <= 1000 for x in guess):
        candidates.append(bounding_box_iou([x / 1000 for x in guess], gt))
    return max(candidates)


def ranking_metrics(pred: Any, gt: list[str]) -> tuple[float, float, float]:
    from scipy.stats import kendalltau, spearmanr

    if not isinstance(pred, list) or len(pred) != 4 or set(pred) != {"A", "B", "C", "D"}:
        return (0.0, 0.0, 0.0)
    gt_pos = {item: i for i, item in enumerate(gt)}
    pred_pos = {item: i for i, item in enumerate(pred)}
    try:
        gt_ranks = [gt_pos[item] for item in gt]
        pred_ranks = [pred_pos[item] for item in gt]
    except KeyError:
        return (0.0, 0.0, 0.0)
    tau = float(kendalltau(gt_ranks, pred_ranks).statistic)
    rho = float(spearmanr(gt_ranks, pred_ranks).statistic)
    rel = {item: len(gt) - i for i, item in enumerate(gt)}

    def dcg(order: list[str]) -> float:
        return sum(rel[item] / math.log2(i + 2) for i, item in enumerate(order))

    return ((tau + 1) / 2, (rho + 1) / 2, dcg(pred) / dcg(gt))


def binary_f1(truth: list[bool], pred: list[bool]) -> tuple[float, dict[str, int]]:
    tp = sum(t and p for t, p in zip(truth, pred))
    fp = sum(not t and p for t, p in zip(truth, pred))
    fn = sum(t and not p for t, p in zip(truth, pred))
    tn = sum(not t and not p for t, p in zip(truth, pred))
    denom = 2 * tp + fp + fn
    return (2 * tp / denom if denom else 0.0, {"tp": tp, "fp": fp, "fn": fn, "tn": tn})


def load_rows(input_dir: Path, variant: str, raw_variant: dict) -> list[dict]:
    rows = []
    expected_files = {Path(x["path"]): x for x in raw_variant["files"]}
    for path, metadata in expected_files.items():
        if not path.is_file() or path.parent != input_dir or sha(path) != metadata["sha256"]:
            raise RuntimeError(f"raw shard seal mismatch: {path}")
        with path.open(encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    keys = [x.get("sample_key") for x in rows]
    if (
        len(rows) != EXPECTED
        or len(set(keys)) != EXPECTED
        or any(x.get("variant") != variant for x in rows)
    ):
        raise RuntimeError(
            f"formal rows invalid for {variant}: rows={len(rows)}, unique={len(set(keys))}"
        )
    return sorted(rows, key=lambda x: x["row_index"])


def _resolve_semantic_models() -> tuple[str, str, bool]:
    """Resolve RoBERTa and Sentence-BERT model identifiers or local paths."""
    local_only = os.environ.get("HUMANMME_LOCAL_FILES_ONLY", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    roberta = os.environ.get("HUMANMME_ROBERTA_MODEL", "").strip()
    sbert = os.environ.get("HUMANMME_SBERT_MODEL", "").strip()
    runtime_dir = os.environ.get("HUMANMME_MODEL_DIR", "").strip()
    if runtime_dir:
        base = Path(runtime_dir).expanduser().resolve()
        if not roberta and (base / "FacebookAI_roberta-large").is_dir():
            roberta = str(base / "FacebookAI_roberta-large")
        if not sbert and (base / "sentence-transformers_all-MiniLM-L6-v2").is_dir():
            sbert = str(base / "sentence-transformers_all-MiniLM-L6-v2")
    roberta = roberta or "FacebookAI/roberta-large"
    sbert = sbert or "sentence-transformers/all-MiniLM-L6-v2"
    return roberta, sbert, local_only


def semantic_components(
    rows_by_variant: dict[str, list[dict]],
) -> dict[tuple[str, str], tuple[float, float, float, float]]:
    import nltk
    import torch
    from bert_score import score as bert_score_fn
    from sentence_transformers import SentenceTransformer

    jobs: list[tuple[str, str, str, str]] = []
    for variant, rows in rows_by_variant.items():
        for row in rows:
            if row.get("error"):
                continue
            response = row.get("response") or {}
            a_type = row["a_type"]
            pred = gt = None
            if a_type == "blank":
                pred, gt = response.get("answer"), row["ground_truth"]
            elif a_type == "tf_blank" and row["ground_truth"] != "unknown":
                pred, gt = response.get("answer"), row["ground_truth"]
            elif a_type == "open_hoi":
                pred, gt = response.get("name"), row["ground_truth"]["name"]
            if isinstance(pred, str) and pred.strip() and isinstance(gt, str) and gt.strip():
                jobs.append((variant, row["sample_key"], pred, gt))
    if not jobs:
        return {}
    candidates = [x[2] for x in jobs]
    references = [x[3] for x in jobs]
    roberta, sbert_id, local_only = _resolve_semantic_models()
    device = os.environ.get("HUMANMME_SCORER_DEVICE", "cpu")
    _, _, f1 = bert_score_fn(
        candidates,
        references,
        model_type=roberta,
        num_layers=24,
        device=device,
        batch_size=4,
        verbose=True,
        rescale_with_baseline=False,
    )
    sbert = SentenceTransformer(sbert_id, device=device, local_files_only=local_only)
    cand_emb = sbert.encode(
        candidates,
        batch_size=64,
        normalize_embeddings=True,
        convert_to_tensor=True,
        show_progress_bar=True,
    )
    ref_emb = sbert.encode(
        references,
        batch_size=64,
        normalize_embeddings=True,
        convert_to_tensor=True,
        show_progress_bar=True,
    )
    cosine = torch.sum(cand_emb * ref_emb, dim=1).cpu().numpy()
    result = {}
    for index, (variant, key, candidate, reference) in enumerate(jobs):
        gt_tokens = nltk.word_tokenize(reference.lower(), language="english")
        cand_tokens = nltk.word_tokenize(candidate.lower(), language="english")
        coverage = (
            sum(token in cand_tokens for token in gt_tokens) / len(gt_tokens)
            if gt_tokens
            else 0.0
        )
        bf = float(f1[index].item())
        cs = float(cosine[index])
        result[variant, key] = (bf, cs, coverage, 0.5 * bf + 0.3 * cs + 0.2 * coverage)
    return result


def score_variant(variant: str, rows: list[dict], semantics: dict) -> tuple[list[dict], dict]:
    per_example = []
    qrows: dict[str, list[dict]] = defaultdict(list)
    parse_invalid = runtime_errors = length_caps = 0
    answer_distributions: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        response = row.get("response") or {}
        a_type, q_type = row["a_type"], row["q_type"]
        runtime = bool(row.get("error"))
        parse = bool(row.get("parse_valid")) and not runtime
        parse_invalid += not parse
        runtime_errors += runtime
        length_caps += bool(row.get("length_cap_hit"))
        comp: dict[str, float] = {}
        gt = row["ground_truth"]
        if a_type == "choice":
            pred = response.get("choice") if parse else None
            comp["choice_accuracy"] = float(pred == gt[0])
            answer_distributions[a_type][str(pred)] += 1
        elif a_type == "bbox":
            box = response.get("bbox") if parse else None
            iou = max_guess_format_iou(box, gt, row["ground_truth_width"], row["ground_truth_height"])
            comp.update(bbox_mean_iou=iou, bbox_acc_at_05=float(iou >= 0.5))
        elif a_type == "blank":
            bf, cs, kw, composite = (
                semantics.get((variant, row["sample_key"]), (0.0, 0.0, 0.0, 0.0))
                if parse
                else (0.0, 0.0, 0.0, 0.0)
            )
            comp.update(bert_f1=bf, cosine=cs, keyword_coverage=kw, short_answer_composite=composite)
        elif a_type == "sequence":
            pred = response.get("answer") if parse else None
            tau, rho, ndcg = ranking_metrics(pred, gt)
            comp.update(
                normalized_kendall_tau=tau,
                normalized_spearman_rho=rho,
                ndcg=ndcg,
                exact_sequence_accuracy=float(pred == gt),
            )
            answer_distributions[a_type][str(pred)] += 1
        elif a_type == "double_choice":
            past = response.get("past") if parse else None
            future = response.get("future") if parse else None
            comp.update(
                past_choice_accuracy=float(past == gt["past"]),
                future_choice_accuracy=float(future == gt["future"]),
                joint_choice_accuracy=float(past == gt["past"] and future == gt["future"]),
            )
            answer_distributions[a_type][f"{past}/{future}"] += 1
        elif a_type == "open_hoi":
            name_present = (
                isinstance(response.get("name"), str)
                and bool(response["name"].strip())
                and not runtime
            )
            bf, cs, kw, composite = (
                semantics.get((variant, row["sample_key"]), (0.0, 0.0, 0.0, 0.0))
                if name_present
                else (0.0, 0.0, 0.0, 0.0)
            )
            box = response.get("box") if not runtime else None
            iou = max_guess_format_iou(
                box, gt["bbox"], row["ground_truth_width"], row["ground_truth_height"]
            )
            comp.update(
                object_bert_f1=bf,
                object_cosine=cs,
                object_keyword_coverage=kw,
                object_short_answer_composite=composite,
                bbox_mean_iou=iou,
                bbox_acc_at_05=float(iou >= 0.5),
            )
        elif a_type == "tf_bbox":
            gt_present = gt[0] != -1
            pred_box = response.get("bbox") if parse else None
            pred_present = bool(
                parse and isinstance(pred_box, list) and len(pred_box) == 4 and pred_box[0] != -1
            )
            iou = (
                max_guess_format_iou(
                    pred_box, gt, row["ground_truth_width"], row["ground_truth_height"]
                )
                if gt_present
                else 0.0
            )
            comp.update(
                gt_present=float(gt_present),
                pred_present=float(pred_present),
                positive_bbox_mean_iou=iou if gt_present else 0.0,
                positive_bbox_acc_at_05=float(gt_present and iou >= 0.5),
            )
        elif a_type == "tf_blank":
            gt_present = gt != "unknown"
            answer = response.get("answer") if parse else None
            pred_present = bool(
                parse and isinstance(answer, str) and answer.lower() != "unknown"
            )
            bf, cs, kw, composite = (
                semantics.get((variant, row["sample_key"]), (0.0, 0.0, 0.0, 0.0))
                if gt_present and pred_present
                else (0.0, 0.0, 0.0, 0.0)
            )
            comp.update(
                gt_present=float(gt_present),
                pred_present=float(pred_present),
                positive_bert_f1=bf if gt_present else 0.0,
                positive_cosine=cs if gt_present else 0.0,
                positive_keyword_coverage=kw if gt_present else 0.0,
                positive_short_answer_composite=composite if gt_present else 0.0,
            )
        else:
            raise RuntimeError(f"unsupported answer type: {a_type}")
        item = {
            "sample_key": row["sample_key"],
            "row_index": row["row_index"],
            "qa_path": row["qa_path"],
            "q_type": q_type,
            "a_type": a_type,
            "parse_valid": parse,
            "runtime_error": runtime,
            "length_cap_hit": bool(row.get("length_cap_hit")),
            "components_0to1": comp,
        }
        per_example.append(item)
        qrows[q_type].append(item)
    qmetrics = {}
    scalars = {}
    for q_type, items in sorted(qrows.items()):
        a_type = items[0]["a_type"]
        components: dict[str, Any] = {"denominator": len(items), "answer_type": a_type}
        if a_type == "choice":
            components["choice_accuracy"] = mean(
                [x["components_0to1"]["choice_accuracy"] for x in items]
            )
            scalars[q_type] = components["choice_accuracy"]
        elif a_type == "bbox":
            components["bbox_mean_iou"] = mean(
                [x["components_0to1"]["bbox_mean_iou"] for x in items]
            )
            components["bbox_acc_at_05"] = mean(
                [x["components_0to1"]["bbox_acc_at_05"] for x in items]
            )
            scalars[q_type] = components["bbox_mean_iou"]
        elif a_type == "blank":
            for name in ("bert_f1", "cosine", "keyword_coverage", "short_answer_composite"):
                components[name] = mean([x["components_0to1"][name] for x in items])
            scalars[q_type] = components["short_answer_composite"]
        elif a_type == "sequence":
            for name in (
                "normalized_kendall_tau",
                "normalized_spearman_rho",
                "ndcg",
                "exact_sequence_accuracy",
            ):
                components[name] = mean([x["components_0to1"][name] for x in items])
            scalars[q_type] = components["normalized_kendall_tau"]
        elif a_type == "double_choice":
            for name in ("past_choice_accuracy", "future_choice_accuracy", "joint_choice_accuracy"):
                components[name] = mean([x["components_0to1"][name] for x in items])
            scalars["causal::past"] = components["past_choice_accuracy"]
            scalars["causal::future"] = components["future_choice_accuracy"]
        elif a_type == "open_hoi":
            for name in (
                "object_bert_f1",
                "object_cosine",
                "object_keyword_coverage",
                "object_short_answer_composite",
                "bbox_mean_iou",
                "bbox_acc_at_05",
            ):
                components[name] = mean([x["components_0to1"][name] for x in items])
            scalars[q_type] = mean(
                [components["object_short_answer_composite"], components["bbox_mean_iou"]]
            )
        elif a_type in {"tf_bbox", "tf_blank"}:
            truth = [bool(x["components_0to1"]["gt_present"]) for x in items]
            pred = [bool(x["components_0to1"]["pred_present"]) for x in items]
            f1, confusion = binary_f1(truth, pred)
            components["judgement_f1"] = f1
            components["judgement_confusion"] = confusion
            positive = [x for x, flag in zip(items, truth) if flag]
            components["positive_denominator"] = len(positive)
            name = (
                "positive_bbox_mean_iou"
                if a_type == "tf_bbox"
                else "positive_short_answer_composite"
            )
            components[name] = mean([x["components_0to1"][name] for x in positive])
            if a_type == "tf_bbox":
                components["positive_bbox_acc_at_05"] = mean(
                    [x["components_0to1"]["positive_bbox_acc_at_05"] for x in positive]
                )
            else:
                for extra in ("positive_bert_f1", "positive_cosine", "positive_keyword_coverage"):
                    components[extra] = mean([x["components_0to1"][extra] for x in positive])
            scalars[q_type] = mean([f1, components[name]])
        qmetrics[q_type] = components
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    expected_counts = {
        key: value["n"] for key, value in spec["question_type_scalars"].items() if "::" not in key
    }
    if (
        any(len(qrows[key]) != n for key, n in expected_counts.items())
        or len(qrows.get("causal", [])) != 478
        or len(qrows) != 21
        or set(scalars) != set(spec["question_type_scalars"])
    ):
        raise RuntimeError("question-type/scalar denominator conformance failed")
    dimensions = {}
    for code, definition in spec["dimensions"].items():
        values = [scalars[name] for name in definition["members"]]
        dimensions[code] = {
            "name": definition["name"],
            "member_scalars_0to100": {name: 100 * scalars[name] for name in definition["members"]},
            "score_0to100": 100 * mean(values),
        }
    project_avg = mean([x["score_0to100"] for x in dimensions.values()])
    report = {
        "schema": "human-mme-public19945-project-defined-8d-result-v1",
        "status": "passed",
        "formal_result_name": FORMAL_NAME,
        "variant": variant,
        "denominator": len(rows),
        "official_8d_status": "fail_closed_not_claimed",
        "question_type_metrics_0to1": qmetrics,
        "project_scalars_0to100": {k: 100 * v for k, v in sorted(scalars.items())},
        "dimensions": dimensions,
        "project_avg_0to100": project_avg,
        "parse_invalid": parse_invalid,
        "runtime_errors": runtime_errors,
        "length_cap_hits": length_caps,
        "answer_distributions": {k: dict(v) for k, v in sorted(answer_distributions.items())},
    }
    return (per_example, report)
