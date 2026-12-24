"""Answer parsing and per-item scoring functions for all supported benchmarks."""
from __future__ import annotations

import re
from typing import Any


def parse_native_response(row, text):
    t = text.strip()
    kind = row["kind"]
    if kind == "open":
        return (t, bool(t), "open_answer_pending_semantic_judge")
    if kind == "multiselect":
        m = re.fullmatch(
            r"(?:<answer>\s*)?([A-Z](?:\s*,\s*[A-Z])*)(?:\s*</answer>)?\s*[.]?", t
        )
        if not m:
            return ("", False, "strict_option_set")
        letters = m[1].replace(" ", "").split(",")
        valid = len(set(letters)) == len(letters) and all(
            0 <= ord(x) - 65 < len(row["choices"]) for x in letters
        )
        return (",".join(sorted(letters)), valid, "strict_option_set")
    if kind == "yesno":
        m = re.match(r"^\s*(yes|no)\b", t, re.I)
        return (m[1].lower(), True, "strict_yes_no") if m else ("", False, "strict_yes_no")
    if kind == "caption_matching":
        m = re.match(r"^\s*((?:Option|Sentence|Caption)\s+[A-Z0-9]+)\s*:", t, re.I)
        if m:
            for c in row["choices"]:
                if c.split(":")[0].lower() == m[1].lower():
                    return (c, True, "native_option_prefix")
        for c in row["choices"]:
            if t.rstrip(".").lower() == c.rstrip(".").lower():
                return (c, True, "native_exact_text")
        return ("", False, "native_option_prefix")
    m = re.search(r"<answer>\s*([A-Z])\s*</answer>", t, re.I) or re.match(
        r"^\s*\(?([A-Z])\)?(?:[\s.,:;]|$)", t, re.I
    )
    if m and ord(m[1].upper()) - 65 in range(len(row["choices"])):
        return (m[1].upper(), True, "strict_option_letter_or_native_answer_tag")
    return ("", False, "strict_option_letter_or_native_answer_tag")


def normalize_agqa(text: Any) -> str:
    value = str(text or "").strip().lower()
    value = re.sub(r"^(answer\s*:\s*)", "", value)
    value = value.splitlines()[0] if value else ""
    value = re.sub(r"[^a-z0-9\s-]", "", value)
    return re.sub(r"\s+", " ", value).strip()


def strict_letters(text: Any, max_letter: str = "E") -> list[str]:
    return re.findall(f"(?<![A-Z])([A-{max_letter}])(?![A-Z])", str(text or "").upper())


def score_response(benchmark: str, item: dict[str, Any], response: str) -> dict[str, Any]:
    if benchmark == "agqa":
        prediction = normalize_agqa(response)
        target = normalize_agqa(item["answer"])
        return {
            "prediction": prediction,
            "parse_valid": bool(prediction),
            "correct": prediction == target,
            "official_score": int(prediction == target),
            "strict_score": int(prediction == target),
            "parse_route": "normalized_short_answer_exact_match",
        }
    if benchmark == "nextqa":
        letters = strict_letters(response, "E")
        prediction = letters[0] if letters else ""
        correct = prediction == item["answer"]
        return {
            "prediction": prediction,
            "parse_valid": bool(prediction),
            "correct": correct,
            "official_score": int(correct),
            "strict_score": int(correct),
            "parse_route": "first_independent_legal_letter",
        }
    pattern = item["question_pattern"]
    raw = str(response or "")
    if pattern == "Question and answer (Arabic numerals)":
        official_prediction = raw[:1]
        try:
            official_score = int(int(item["answer"]) == int(official_prediction))
        except Exception:
            official_score = 0
        match = re.search(r"(?<!\d)(10|[0-9])(?!\d)", raw)
        strict_prediction = match.group(1) if match else ""
        strict_score = int(strict_prediction == str(item["answer"]))
        return {
            "prediction": strict_prediction,
            "official_prediction": official_prediction,
            "parse_valid": bool(strict_prediction),
            "correct": bool(strict_score),
            "official_score": official_score,
            "strict_score": strict_score,
            "parse_route": "official_first_character_and_strict_standalone_0_to_10",
        }
    if pattern == "Multiple-choice question (select one answer choice)":
        official_prediction = raw[:1]
        official_score = (
            int(official_prediction.lower() == str(item["answer"])[0].lower())
            if official_prediction
            else 0
        )
        letters = strict_letters(raw, chr(64 + len(item["options"])))
        strict_prediction = letters[0] if letters else ""
        strict_score = int(strict_prediction == str(item["answer"])[0].upper())
        return {
            "prediction": strict_prediction,
            "official_prediction": official_prediction,
            "parse_valid": bool(strict_prediction),
            "correct": bool(strict_score),
            "official_score": official_score,
            "strict_score": strict_score,
            "parse_route": "official_first_character_and_strict_first_independent_letter",
        }
    correct_text = str(item["answer"]).lower()
    official_prediction = raw.replace(".", "").replace(",", "").lower()
    if official_prediction:
        invalid = any(char not in correct_text for char in official_prediction)
        all_present = all(char in official_prediction for char in correct_text)
        official_score = 0 if invalid else 1 if all_present else 0.5
    else:
        official_score = 0
    legal = set(chr(65 + i) for i in range(len(item["options"])))
    predicted_set = set(strict_letters(raw, chr(64 + len(item["options"]))))
    target_set = {letter for letter in str(item["answer"]).upper() if letter in legal}
    strict_score = int(bool(predicted_set) and predicted_set == target_set)
    return {
        "prediction": "".join(sorted(predicted_set)),
        "official_prediction": official_prediction,
        "parse_valid": bool(predicted_set),
        "correct": bool(strict_score),
        "official_score": official_score,
        "strict_score": strict_score,
        "parse_route": "official_multiselect_character_semantics_and_strict_letter_set",
    }


def score_with_compact_multiselect(frozen_score, benchmark, item, response):
    result = frozen_score(benchmark, item, response)
    if (
        benchmark != "humansense"
        or item["question_pattern"] != "Multiple-choice question (select one or more answer choices)"
        or result["parse_valid"]
    ):
        return result
    raw = str(response or "").strip().upper()
    legal = {chr(65 + i) for i in range(len(item["options"]))}
    if len(raw) < 2 or not re.fullmatch("[A-" + max(legal) + "]+", raw):
        return result
    predicted = "".join(sorted(set(raw)))
    target = "".join(sorted(set(str(item["answer"]).upper()) & legal))
    correct = predicted == target
    return dict(
        result,
        prediction=predicted,
        parse_valid=True,
        correct=correct,
        strict_score=int(correct),
        parse_route="compact_multiselect_full_string_letter_set_v2",
    )


def normalize_option(s):
    return re.sub(r"\s+", " ", str(s)).strip().strip(" .!").casefold()


def parse_option_response(v, raw):
    allowed = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(v["choices"])]
    s = str(raw).strip()
    tags = re.findall(r"<answer>\s*(.*?)\s*</answer>", s, re.I | re.S)
    s = tags[-1].strip() if tags else s
    s = s.strip("`").strip()
    s = re.sub(r"^\*\*|\*\*$", "", s).strip()
    hits = [
        chr(65 + i)
        for i, o in enumerate(v["choices"])
        if normalize_option(s) == normalize_option(o)
    ]
    if len(hits) == 1:
        return (hits[0], "exact_unique_option_text")
    if len(hits) > 1:
        return ("", "ambiguous_identical_option_text")
    lm = re.match(r"^([A-Z])\s+(.+)$", s, re.I | re.S)
    if (
        lm
        and lm[1].upper() in allowed
        and normalize_option(lm[2]) == normalize_option(v["choices"][ord(lm[1].upper()) - 65])
    ):
        return (lm[1].upper(), "letter_plus_exact_option_text")
    prefix = r"(?:(?:the\s+)?(?:final\s+|correct\s+)?(?:answer|option|choice)(?:\s+is)?\s*[:：]?\s*)?"
    label = r"(?:\(([A-Z])\)|\[([A-Z])\]|([A-Z]))"
    pattern = prefix + label + r"(?=$|[.:,;\-]|\s+(?:is\s+(?:the\s+)?correct|because)\b)"
    structured = prefix + r"(?:\(([A-Z])\)|\[([A-Z])\])"
    sm = re.match(structured, s, re.I)
    if sm:
        pred = next(g for g in sm.groups() if g).upper()
        return (pred, "structured_option_label") if pred in allowed else ("", "out_of_range_option")
    m = re.match(pattern, s, re.I)
    if not m:
        final_lines = re.findall(
            r"(?:^|\n)\s*(?:Final\s+answer|Answer)\s*[:：]\s*(.+)", s, re.I
        )
        m = re.match(pattern, final_lines[-1].strip(), re.I) if final_lines else None
    if not m:
        return ("", "no_unambiguous_final_option")
    pred = next(g for g in m.groups() if g).upper()
    return (pred, "explicit_final_option") if pred in allowed else ("", "out_of_range_option")


def score_video_choice(v, raw):
    pred, route = parse_option_response(v, raw)
    gold = v.get("answer_letter", v.get("answer"))
    valid = bool(pred)
    correct = valid and pred == gold
    tags = re.findall(r"<answer>\s*(.*?)\s*</answer>", str(raw), re.I | re.S)
    final = tags[-1].strip() if tags else str(raw).strip()
    m = re.fullmatch(r"\(?([A-Z])\)?[.]?", final, re.I)
    strict = m[1].upper() if m else ""
    return dict(
        prediction=pred,
        parse_valid=valid,
        correct=correct,
        primary_score=int(correct),
        official_score=int(correct),
        strict_score=int(strict == gold),
        strict_prediction=strict,
        parse_route=route,
        metric_label="project_unambiguous_choice_accuracy",
        legacy_field_official_score_is_schema_alias_only=True,
    )


def score_standard(b, v, text):
    if b in ["humanvbench", "favor", "haic"]:
        match = re.search(
            "(?<![A-Z])([A-" + chr(65 + v["option_num"] - 1) + "])(?![A-Z])",
            str(text).upper(),
        )
        pred = match.group(1) if match else ""
        ok = bool(pred)
        value = int(ok and pred == v["answer"])
        return dict(
            prediction=pred,
            parse_valid=ok,
            selected_score=value,
            correct=bool(value),
            answer=v["answer"],
            parse_route="original_frozen_first_independent_legal_letter",
        )
    z = (
        score_with_compact_multiselect(score_response, b, v, text)
        if b == "humansense"
        else score_response(b, v, text)
    )
    return dict(z, selected_score=z["strict_score"])


def score_fixed_video(row, text):
    if row["benchmark"] == "haic":
        m = re.search(
            "(?<![A-Z])([A-" + chr(65 + row.get("option_num", 4) - 1) + "])(?![A-Z])",
            str(text).upper(),
        )
        pred = m.group(1) if m else ""
    else:
        s = str(text).strip()
        z = s.split(")")[0].strip()
        z = z.split("(")[1].strip() if "(" in z else z
        pred = z.split(" ")[0][:1]
    valid = bool(pred) and pred in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: row.get("option_num", 4)]
    return {
        "prediction": pred,
        "answer": row["answer"],
        "parse_valid": valid,
        "correct": bool(valid and pred == row["answer"]),
    }


def score_native(benchmark, item, text):
    if benchmark in ["video_holmes", "mvbench"]:
        result = score_video_choice(item, text)
        result["selected_score"] = (
            result["strict_score"] if benchmark == "mvbench" else result["primary_score"]
        )
        return result
    native = item["native"]
    prediction, valid, route = parse_native_response(native, text)
    correct = bool(valid and prediction == native["answer"])
    return dict(
        prediction=prediction,
        parse_valid=valid,
        parse_route=route,
        correct=correct,
        selected_score=int(correct),
        answer=native["answer"],
    )


def score_benchmark(b, v, text):
    if b in ["perception_test", "intentbench"]:
        return score_native(b, v, text)
    if b in ["video_holmes", "videomme", "mvbench"]:
        return score_native(b, v, text)
    if b == "human_mme_project_8D":
        import humanmme_inputs as hmrender

        return hmrender.score(b, v, text)
    if b == "motionbench":
        m = re.search(
            "(?<![A-Z])([A-" + chr(65 + v["option_num"] - 1) + "])(?![A-Z])",
            str(text).upper(),
        )
        pred = m.group(1) if m else ""
        ok = bool(pred)
        val = int(ok and pred == v["answer"])
        return dict(
            prediction=pred,
            parse_valid=ok,
            selected_score=val,
            correct=bool(val),
            answer=v["answer"],
            parse_route="original_frozen_first_independent_legal_letter",
        )
    return score_standard(b, v, text)
