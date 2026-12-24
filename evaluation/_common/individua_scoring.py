"""Model-agnostic Individua response parser and scorer."""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import unicodedata

PARSER_VERSION = "icb_explicit_answer_parser_v1"
VERSION = "icb-scorer-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_source_rows(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def json_object(text: str):
    value = str(text or "").strip()
    candidates = [value]
    match = re.search(r"\{.*\}", value, re.S)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


def parse_choice(text: str, allowed: str):
    value = str(text or "").strip()
    leading = re.match(f"^\\s*\\(?([{re.escape(allowed)}])\\)?(?:\\s|[\\.:,;]|$)", value, re.I)
    if leading:
        return ({"choice": leading.group(1).upper()}, True, PARSER_VERSION + ":leading")
    patterns = [
        f"(?:final\\s+)?(?:correct\\s+)?(?:answer|choice|option)\\s*(?:is|:|=)\\s*\\(?([{re.escape(allowed)}])\\)?",
        f"(?:my\\s+)?(?:final\\s+)?answer\\s+(?:would\\s+be|is)\\s*\\(?([{re.escape(allowed)}])\\)?",
    ]
    matches = []
    for pattern in patterns:
        matches.extend(match.group(1).upper() for match in re.finditer(pattern, value, re.I))
    unique = set(matches)
    if len(unique) == 1:
        return ({"choice": next(iter(unique))}, True, PARSER_VERSION + ":explicit_field")
    route = ":conflicting_explicit_fields" if len(unique) > 1 else ":no_explicit_answer"
    return ({"choice": ""}, False, PARSER_VERSION + route)


def parse_nonchoice(item, text: str):
    value = str(text or "").strip()
    if item["task_type"] == "focused_caption":
        obj = json_object(value)
        caption = str(obj.get("caption") or value).strip()
        atoms = obj.get("atoms")
        if not isinstance(atoms, list):
            atoms = [
                part.strip(" -\t")
                for part in re.split(r"[\n;]+|(?<=[.!?])\s+", caption)
                if part.strip(" -\t")
            ]
        atoms = [str(atom).strip() for atom in atoms if str(atom).strip()]
        return (
            {"caption": caption, "atoms": atoms},
            bool(caption and atoms),
            "json_or_deterministic_clause_atoms_v1",
        )
    obj = json_object(value)
    try:
        start, end = float(obj["start"]), float(obj["end"])
    except Exception:
        numbers = re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?", value)
        if len(numbers) < 2:
            return ({"start": None, "end": None}, False, "json_then_first_two_numbers_v1")
        start, end = map(float, numbers[:2])
    valid = math.isfinite(start) and math.isfinite(end) and (0 <= start <= end)
    return ({"start": start, "end": end}, bool(valid), "json_then_first_two_numbers_v1")


def parse_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--public-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest_rows = read_source_rows(args.public_manifest)
    source_rows = read_source_rows(args.source)
    manifest = {str(row["id"]): row for row in manifest_rows}
    source = {str(row["id"]): row for row in source_rows}
    if len(manifest_rows) != 5000 or len(manifest) != 5000:
        raise SystemExit("manifest denominator/key gate failed")
    if len(source_rows) != 5000 or len(source) != 5000 or set(source) != set(manifest):
        raise SystemExit("source denominator/key gate failed")
    counts = {"valid": 0, "parse_invalid": 0, "runtime_failure": 0}
    routes = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for item_id in (str(row["id"]) for row in manifest_rows):
            item, row = manifest[item_id], dict(source[item_id])
            runtime = str(row.get("runtime_error") or "").strip()
            if runtime:
                prediction, valid, route = {}, False, "runtime_terminal_no_parse"
                counts["runtime_failure"] += 1
            elif item["task_type"] == "single_choice":
                allowed = "".join(str(option["label"]).upper() for option in item["options"])
                prediction, valid, route = parse_choice(row.get("output", ""), allowed)
            else:
                prediction, valid, route = parse_nonchoice(item, row.get("output", ""))
            if not runtime:
                counts["valid" if valid else "parse_invalid"] += 1
            routes[route] = routes.get(route, 0) + 1
            row.update(
                prediction=prediction,
                parse_valid=bool(valid),
                parse_route=route,
                posthoc_parser_version=PARSER_VERSION,
            )
            for key in ("choice", "caption", "atoms", "start", "end"):
                if key in prediction:
                    row[key] = prediction[key]
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    gate = {
        "schema": "icb-explicit-answer-reparse-gate-v1",
        "status": "pass",
        "parser_version": PARSER_VERSION,
        "source_sha256": sha256(args.source),
        "public_manifest_sha256": sha256(args.public_manifest),
        "output_sha256": sha256(args.output),
        "rows": 5000,
        "unique_ids": 5000,
        "counts": counts,
        "routes": dict(sorted(routes.items())),
    }
    gate_path = args.output.with_suffix(".reparse_gate.json")
    gate_path.write_text(
        json.dumps(gate, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(gate, ensure_ascii=False, sort_keys=True))


def read_scoring_rows(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(x) for x in handle if x.strip()]


def norm_atom(x):
    x = unicodedata.normalize("NFKC", str(x)).lower().strip()
    x = re.sub(r"[^\w]+", " ", x, flags=re.UNICODE)
    return " ".join(x.split())


def choice_truth(row):
    gt = row.get("ground_truth") or {}
    if gt.get("choice") is not None:
        return str(gt["choice"]).upper()
    if gt.get("answer_letter") is not None:
        return str(gt["answer_letter"]).upper()
    if gt.get("person_id") is not None:
        target = str(gt["person_id"])
        for i, opt in enumerate(row.get("options") or []):
            text = str(opt.get("text")) if isinstance(opt, dict) else str(opt)
            label = str(opt.get("label", chr(65 + i))) if isinstance(opt, dict) else chr(65 + i)
            if text == target:
                return label.upper()
        return target.upper()
    raise ValueError("missing single-choice truth")


def temporal_truth(row):
    gt = row.get("ground_truth") or {}
    if "interval_seconds" in gt:
        return (float(gt["interval_seconds"][0]), float(gt["interval_seconds"][1]))
    if "start_sec" in gt:
        return (float(gt["start_sec"]), float(gt["end_sec"]))
    if "start" in gt:
        return (float(gt["start"]), float(gt["end"]))
    if "start_frame" in gt:
        fps = (row.get("evidence") or {}).get("average_fps_annotation")
        if not fps:
            raise ValueError("frame truth lacks frozen FPS")
        return (float(gt["start_frame"]) / float(fps), float(gt["end_frame"]) / float(fps))
    raise ValueError("missing temporal truth")


def tiou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def atom_f1(pred, gold):
    p = {norm_atom(x) for x in pred if norm_atom(x)}
    g = {norm_atom(x) for x in gold if norm_atom(x)}
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    hit = len(p & g)
    return 2 * hit / (len(p) + len(g))


def score_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-manifest")
    ap.add_argument("--questions")
    ap.add_argument("--answers")
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    if a.private_manifest:
        if a.questions or a.answers:
            ap.error("Choose --private-manifest or --questions with --answers")
        private = read_scoring_rows(a.private_manifest)
    else:
        if not a.questions or not a.answers:
            ap.error("--questions and --answers are required")
        source = Path(__file__).resolve().parents[2] / "Individua/evaluate.py"
        spec = importlib.util.spec_from_file_location("individua_public_evaluate", source)
        public = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(public)
        private = public.with_answers(public.read_rows(a.questions), public.read_rows(a.answers))
    preds = read_scoring_rows(a.predictions)
    pmap = {str(x["id"]): x for x in preds}
    rows = []
    for x in private:
        iid = str(x.get("candidate_id") or x.get("item_id"))
        pred = pmap.get(iid, {})
        dim = x.get("dimension") or "PIB"
        sub = x.get("subtask")
        tt = x.get("task_type") or "single_choice"
        if tt == "single_choice":
            score = float(str(pred.get("choice", "")).upper() == choice_truth(x))
            aux = {}
        elif tt == "focused_caption":
            score = atom_f1(
                pred.get("atoms") or [],
                (x.get("ground_truth") or {}).get("gold_atoms") or x.get("gold_atoms") or [],
            )
            aux = {}
        elif tt == "temporal_localization":
            try:
                score = tiou((float(pred["start"]), float(pred["end"])), temporal_truth(x))
            except Exception:
                score = 0.0
            aux = {f"r@{t}": float(score >= t) for t in (0.3, 0.5, 0.7)}
        else:
            raise ValueError(f"unknown task_type {tt}")
        rows.append({"id": iid, "dimension": dim, "subtask": sub, "task_type": tt, "score": score, **aux})

    def mean(v):
        return sum(v) / len(v) if v else 0.0

    by_sub = collections.defaultdict(list)
    by_dim = collections.defaultdict(list)
    by_type = collections.defaultdict(list)
    for r in rows:
        by_sub[r["subtask"]].append(r["score"])
        by_type[r["task_type"]].append(r["score"])
    sub_scores = {k: mean(v) for k, v in sorted(by_sub.items())}
    for sub, val in sub_scores.items():
        by_dim[sub.split("-")[0]].append(val)
    dim_scores = {k: mean(v) for k, v in sorted(by_dim.items())}
    out = {
        "scorer_version": VERSION,
        "rows": len(rows),
        "coverage": len(pmap),
        "overall_five_dimension_macro": mean(list(dim_scores.values())),
        "dimension_scores": dim_scores,
        "subtask_scores": sub_scores,
        "task_type_scores": {k: mean(v) for k, v in sorted(by_type.items())},
    }
    with open(a.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    if mode == "parse":
        parse_main()
    elif mode == "score":
        score_main()
    else:
        raise SystemExit("expected parse or score")
