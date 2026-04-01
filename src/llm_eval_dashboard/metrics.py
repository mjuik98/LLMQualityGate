from __future__ import annotations

import json
import re
import string
from collections import Counter
from typing import Iterable

from .schemas import EvalCase, GenerationResult

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "here",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "with", "will", "you",
}

def normalize_text(text: str) -> str:
    table = str.maketrans("", "", string.punctuation)
    return " ".join(text.lower().translate(table).split())

def tokenize(text: str) -> list[str]:
    return normalize_text(text).split()

def exact_match(reference: str, prediction: str) -> float:
    return 1.0 if normalize_text(reference) == normalize_text(prediction) else 0.0

def token_f1(reference: str, prediction: str) -> float:
    ref_tokens = tokenize(reference)
    pred_tokens = tokenize(prediction)
    if not ref_tokens and not pred_tokens:
        return 1.0
    if not ref_tokens or not pred_tokens:
        return 0.0
    common = Counter(ref_tokens) & Counter(pred_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)

def required_term_recall(required_terms: Iterable[str], prediction: str) -> float | None:
    required_terms = list(required_terms)
    if not required_terms:
        return None
    normalized_prediction = normalize_text(prediction)
    hits = 0
    for term in required_terms:
        if normalize_text(term) in normalized_prediction:
            hits += 1
    return hits / len(required_terms)

def groundedness_overlap(reference_context: str | None, prediction: str) -> float | None:
    if not reference_context:
        return None
    context_tokens = {tok for tok in tokenize(reference_context) if tok not in STOPWORDS}
    prediction_tokens = [tok for tok in tokenize(prediction) if tok not in STOPWORDS]
    if not prediction_tokens:
        return 0.0
    supported = sum(1 for tok in prediction_tokens if tok in context_tokens)
    return supported / len(prediction_tokens)

def json_validity(expected_keys: list[str], prediction: str) -> float | None:
    if not expected_keys:
        return None
    try:
        parsed = json.loads(prediction)
    except json.JSONDecodeError:
        return 0.0
    if not isinstance(parsed, dict):
        return 0.0
    return 1.0 if all(key in parsed for key in expected_keys) else 0.0

def numeric_accuracy(expected_numbers: list[float], prediction: str, tolerance: float = 1e-6) -> float | None:
    if not expected_numbers:
        return None
    found = re.findall(r"-?\d+(?:\.\d+)?", prediction.replace(",", ""))
    if len(found) < len(expected_numbers):
        return 0.0
    preds = [float(x) for x in found[: len(expected_numbers)]]
    for exp, pred in zip(expected_numbers, preds):
        if abs(exp - pred) > tolerance:
            return 0.0
    return 1.0

def score_case(case: EvalCase, result: GenerationResult) -> tuple[dict[str, float | None], bool]:
    metrics: dict[str, float | None] = {
        "exact_match": exact_match(case.reference_answer, result.output_text),
        "token_f1": token_f1(case.reference_answer, result.output_text),
        "required_term_recall": required_term_recall(case.required_terms, result.output_text),
        "groundedness_overlap": groundedness_overlap(case.reference_context, result.output_text),
        "json_validity": json_validity(case.expected_json_keys, result.output_text),
        "numeric_accuracy": numeric_accuracy(case.metadata.get("expected_numbers", []), result.output_text),
    }
    metrics["latency_ms"] = result.latency_ms
    metrics["cost_usd"] = result.cost_usd

    passed = True
    if case.pass_thresholds:
        for metric_name, threshold in case.pass_thresholds.items():
            value = metrics.get(metric_name)
            if value is None or value < threshold:
                passed = False
                break
    else:
        baseline_score = metrics["token_f1"] or 0.0
        passed = baseline_score >= 0.8

    return metrics, passed
