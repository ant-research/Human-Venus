"""Validated scoring wrapper for Individua's original 5,000-item release."""
import argparse
import collections
import json
import math
from pathlib import Path

import re
import unicodedata

def norm_atom(x):
    x = unicodedata.normalize("NFKC", str(x)).lower().strip()
    x = re.sub(r"[^\w]+", " ", x, flags=re.UNICODE)
    return " ".join(x.split())

def choice_truth(row):
    gt = row.get("ground_truth") or {}
    if gt.get("choice") is not None: return str(gt["choice"]).upper()
    if gt.get("answer_letter") is not None: return str(gt["answer_letter"]).upper()
    if gt.get("person_id") is not None:
        target = str(gt["person_id"])
        for i, opt in enumerate(row.get("options") or []):
            text = str(opt.get("text")) if isinstance(opt, dict) else str(opt)
            label = str(opt.get("label", chr(65+i))) if isinstance(opt, dict) else chr(65+i)
            if text == target: return label.upper()
        # Some PIB-1 manifests use P-label as the response rather than a letter.
        return target.upper()
    raise ValueError("missing single-choice truth")

def temporal_truth(row):
    gt = row.get("ground_truth") or {}
    if "interval_seconds" in gt: return float(gt["interval_seconds"][0]), float(gt["interval_seconds"][1])
    if "start_sec" in gt: return float(gt["start_sec"]), float(gt["end_sec"])
    if "start" in gt: return float(gt["start"]), float(gt["end"])
    if "start_frame" in gt:
        fps = (row.get("evidence") or {}).get("average_fps_annotation")
        if not fps: raise ValueError("frame truth lacks frozen FPS")
        return float(gt["start_frame"])/float(fps), float(gt["end_frame"])/float(fps)
    raise ValueError("missing temporal truth")

def tiou(a,b):
    inter=max(0.0,min(a[1],b[1])-max(a[0],b[0])); union=max(a[1],b[1])-min(a[0],b[0])
    return inter/union if union>0 else 0.0

def atom_f1(pred, gold):
    p={norm_atom(x) for x in pred if norm_atom(x)}; g={norm_atom(x) for x in gold if norm_atom(x)}
    if not p and not g:return 1.0
    if not p or not g:return 0.0
    hit=len(p&g); return 2*hit/(len(p)+len(g))

PACKAGE = Path(__file__).resolve().parent
BENCHMARK_INFO = json.loads((PACKAGE / "data/info.json").read_text(encoding="utf-8"))
DIMENSIONS = {"PIB": 3, "ISP": 4, "TBM": 4, "HIM": 4, "ICR": 3}
TASK_ORDER = [f"{d}-{i}" for d, n in DIMENSIONS.items() for i in range(1, n + 1)]
TASKS = set(TASK_ORDER)
DIMENSION_NAMES = BENCHMARK_INFO["dimension_names"]
SUBTASK_NAMES = BENCHMARK_INFO["subtask_names"]
if list(DIMENSION_NAMES) != list(DIMENSIONS) or set(SUBTASK_NAMES) != TASKS:
    raise ValueError("Dimension/subtask names do not match the benchmark grouping")


def read_rows(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def unique_map(rows, private=False):
    result = {}
    for row in rows:
        key = row.get("candidate_id") or row.get("item_id") if private else row.get("id")
        if not isinstance(key, str) or not key or key in result:
            raise ValueError("Missing, non-string or duplicate item ID")
        result[key] = row
    return result


def interval(start, end):
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
           for x in (start, end)) or not 0 <= start < end:
        raise ValueError("Interval must have finite seconds with 0 <= start < end")
    return float(start), float(end)


def description_atoms(prediction):
    atoms = prediction.get("atoms")
    if not isinstance(atoms, list):
        caption = prediction.get("caption")
        if not isinstance(caption, str):
            raise ValueError("Focused descriptions require caption text or an atoms list")
        atoms = [part.strip(" -\t") for part in re.split(r"[\n;]+|(?<=[.!?])\s+", caption)
                 if part.strip(" -\t")]
    return [str(atom).strip() for atom in atoms if str(atom).strip()]


def with_answers(public_rows, answer_rows):
    public = unique_map(public_rows)
    answers = unique_map(answer_rows)
    if public.keys() != answers.keys():
        raise ValueError("Question and answer IDs must match exactly")
    rows = []
    for key, item in public.items():
        a = answers[key]
        kind = item["task_type"]
        if kind == "single_choice":
            labels = {str(o["label"]).upper() for o in item["options"]}
            if a.get("choice") not in labels or set(a) != {"id", "choice"}:
                raise ValueError("Invalid answer choice: " + key)
            truth = {"choice": a["choice"]}
        elif kind == "focused_caption":
            if (set(a) != {"id", "atoms"} or not isinstance(a["atoms"], list)
                    or any(not isinstance(v, str) for v in a["atoms"])):
                raise ValueError("Invalid answer atoms: " + key)
            truth = {"gold_atoms": a["atoms"]}
        elif kind == "temporal_localization":
            if set(a) != {"id", "start", "end"}:
                raise ValueError("Invalid answer interval: " + key)
            truth = {"interval_seconds": list(interval(a["start"], a["end"]))}
        else:
            raise ValueError("Unknown task type")
        rows.append({"candidate_id": key, "dimension": item["dimension"],
                     "subtask": item["subtask"], "task_type": kind,
                     "options": item.get("options", []), "ground_truth": truth})
    return rows


def evaluate(manifest, predictions, allow_partial=False):
    gold = unique_map(manifest, private=True)
    pred = unique_map(predictions)
    if not gold:
        raise ValueError("Empty evaluation manifest")
    if pred.keys() - gold.keys():
        raise ValueError("Unknown prediction IDs")
    groups = collections.defaultdict(list)
    types = collections.defaultdict(list)
    recalls = collections.defaultdict(list)
    pib2 = collections.defaultdict(list)
    items = []
    for key, row in gold.items():
        task = row.get("subtask")
        dim = row.get("dimension") or "PIB"
        kind = row.get("task_type") or "single_choice"
        if task not in TASKS or task.split("-")[0] != dim:
            raise ValueError("Invalid subtask/dimension")
        supplied = key in pred
        p = pred.get(key, {})
        if kind == "single_choice":
            truth = choice_truth(row)
            if supplied and (not isinstance(p.get("choice"), str) or not p["choice"].strip()):
                raise ValueError("Choice prediction must be a nonempty string")
            choice = p.get("choice", "").strip().upper()
            labels = {str(o.get("label", chr(65+i))).upper() if isinstance(o, dict)
                      else chr(65+i) for i, o in enumerate(row.get("options") or [])}
            if supplied and choice not in labels | {truth}:
                raise ValueError("Invalid choice label")
            score = float(supplied and choice == truth)
            if task == "PIB-2":
                pib2[truth].append(score)
        elif kind == "focused_caption":
            atoms = description_atoms(p) if supplied else []
            truth = (row.get("ground_truth") or {}).get("gold_atoms") or row.get("gold_atoms") or []
            score = atom_f1(atoms, truth) if supplied else 0.0
        elif kind == "temporal_localization":
            truth = interval(*temporal_truth(row))
            score = tiou(interval(p.get("start"), p.get("end")), truth) if supplied else 0.0
            for threshold in (0.3, 0.5, 0.7):
                recalls[str(threshold)].append(float(score >= threshold))
        else:
            raise ValueError("Unknown task type")
        groups[task].append(score)
        types[kind].append(score)
        items.append({"id": key, "subtask": task, "score": score, "submitted": supplied})
    missing = sorted(TASKS - groups.keys())
    if missing and not allow_partial:
        raise ValueError("Missing original subtasks; use --allow-partial for diagnostics")
    mean = lambda values: math.fsum(values)/len(values)
    subtasks = {task: {"n": len(groups[task]), "score": mean(groups[task])}
                for task in TASK_ORDER if task in groups}
    dimensions = {dim: mean([s["score"] for task, s in subtasks.items() if task.startswith(dim+"-")])
                  for dim in DIMENSIONS if any(t.startswith(dim+"-") for t in subtasks)}
    return {
        "benchmark": "Individua", "framework": BENCHMARK_INFO["framework"],
        "dimension_names": DIMENSION_NAMES, "subtask_names": SUBTASK_NAMES,
        "task_type_names": BENCHMARK_INFO["task_type_names"],
        "partial": bool(missing), "missing_subtasks": missing,
        "rows": len(gold), "submitted": len(pred), "coverage": len(pred)/len(gold),
        "overall_five_dimension_macro": mean(list(dimensions.values())),
        "dimension_scores": dimensions, "subtask_scores": subtasks,
        "equal_weight_18_subtask_macro": mean([s["score"] for s in subtasks.values()]),
        "sample_weighted_mean_reference_only": mean([x["score"] for x in items]),
        "task_type_scores": {k: mean(v) for k, v in types.items()},
        "temporal_recall": {k: mean(v) for k, v in recalls.items()},
        "PIB2_balanced_accuracy": mean([mean(v) for v in pib2.values()]) if pib2 else None,
        "item_scores": items,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=PACKAGE / "data/questions.jsonl")
    parser.add_argument("--answers", type=Path, default=PACKAGE / "data/answers.jsonl")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    manifest = with_answers(read_rows(args.questions), read_rows(args.answers))
    result = evaluate(manifest, read_rows(args.predictions), args.allow_partial)
    with Path(args.output).open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "item_scores"}, indent=2))


if __name__ == "__main__":
    main()
