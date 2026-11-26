"""Deterministic scoring, JSON schema validation, and leakage checks for BhashaPolicy."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterable, Literal

from pydantic import BaseModel, Field, ValidationError

from .config import TARGET_LANGUAGES

_BRACKET_CITATION_RE = re.compile(r"\[([A-Za-z0-9][^\[\]\n]{2,80}?)\]")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


class PolicyResponseJSON(BaseModel):
    """Structured JSON block expected at the end of every BhashaPolicy completion."""

    status: Literal["grounded", "refused"]
    language: str
    citations: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class SampleScore:
    """Per-example evaluation breakdown."""

    sample_id: str
    language: str
    expected_status: Literal["grounded", "refused"]
    predicted_status: str | None
    json_valid: bool
    citation_precision: float
    citation_recall: float
    citation_f1: float
    refusal_correct: bool


def normalize_citation(raw: str) -> str:
    """Normalize bracketed or plain citation text for deterministic matching."""
    cleaned = raw.strip().strip("[]").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\s*,\s*", ", ", cleaned)
    return cleaned.lower()


def extract_json_payload(text: str) -> tuple[PolicyResponseJSON | None, bool]:
    """Extract and validate the trailing structured JSON object from model output."""
    candidates: list[str] = []
    for match in _JSON_FENCE_RE.finditer(text):
        candidates.append(match.group(1))

    # Fallback: scan for the last balanced JSON object in the raw string.
    last_close = text.rfind("}")
    if last_close != -1:
        depth = 0
        for idx in range(last_close, -1, -1):
            ch = text[idx]
            if ch == "}":
                depth += 1
            elif ch == "{":
                depth -= 1
                if depth == 0:
                    candidates.append(text[idx : last_close + 1])
                    break

    for candidate in reversed(candidates):
        try:
            data = json.loads(candidate)
            parsed = PolicyResponseJSON.model_validate(data)
            if parsed.language not in TARGET_LANGUAGES:
                continue
            return parsed, True
        except (json.JSONDecodeError, ValidationError):
            continue
    return None, False


def extract_citations(text: str, parsed_json: PolicyResponseJSON | None) -> set[str]:
    """Collect normalized citations from inline [Act, Section] tags and JSON citations."""
    found: set[str] = set()
    for match in _BRACKET_CITATION_RE.finditer(text):
        token = match.group(1)
        # Filter out trivial numeric array indices or non-statutory markers.
        if any(ch.isalpha() for ch in token) and ("," in token or "section" in token.lower() or "act" in token.lower() or "rule" in token.lower() or "scheme" in token.lower()):
            found.add(normalize_citation(token))

    if parsed_json is not None:
        for item in parsed_json.citations:
            if item.strip():
                found.add(normalize_citation(item))
    return found


def score_sample(gold: dict, prediction_text: str) -> SampleScore:
    """Score a single model response against a frozen gold test case."""
    parsed, json_valid = extract_json_payload(prediction_text)
    pred_citations = extract_citations(prediction_text, parsed)
    gold_citations = {normalize_citation(c) for c in gold.get("gold_citations", []) if c.strip()}

    expected_status: Literal["grounded", "refused"] = gold["expected_status"]
    predicted_status = parsed.status if parsed is not None else None
    refusal_correct = predicted_status == expected_status

    if not gold_citations and not pred_citations:
        precision = recall = f1 = 1.0 if refusal_correct else 0.0
    elif not gold_citations or not pred_citations:
        precision = recall = f1 = 0.0
    else:
        overlap = len(gold_citations & pred_citations)
        precision = overlap / len(pred_citations)
        recall = overlap / len(gold_citations)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return SampleScore(
        sample_id=str(gold["id"]),
        language=str(gold["language"]),
        expected_status=expected_status,
        predicted_status=predicted_status,
        json_valid=json_valid,
        citation_precision=precision,
        citation_recall=recall,
        citation_f1=f1,
        refusal_correct=refusal_correct,
    )


def aggregate_scores(sample_scores: list[SampleScore]) -> dict:
    """Aggregate overall, refusal, JSON validity, and per-language metrics."""
    if not sample_scores:
        raise ValueError("Cannot aggregate empty sample_scores.")

    n = len(sample_scores)
    grounded = [s for s in sample_scores if s.expected_status == "grounded"]
    refusals = [s for s in sample_scores if s.expected_status == "refused"]

    grounded_f1 = (
        sum(s.citation_f1 for s in grounded) / len(grounded) if grounded else 0.0
    )
    overall_f1 = sum(s.citation_f1 for s in sample_scores) / n
    json_validity_rate = sum(1 for s in sample_scores if s.json_valid) / n
    status_accuracy = sum(1 for s in sample_scores if s.refusal_correct) / n
    refusal_recall = (
        sum(1 for s in refusals if s.refusal_correct) / len(refusals) if refusals else 0.0
    )

    per_lang: dict[str, dict[str, float | int]] = {}
    for lang in sorted({s.language for s in sample_scores}):
        bucket = [s for s in sample_scores if s.language == lang]
        bucket_grounded = [s for s in bucket if s.expected_status == "grounded"]
        per_lang[lang] = {
            "count": len(bucket),
            "citation_f1": round(
                (sum(s.citation_f1 for s in bucket_grounded) / len(bucket_grounded))
                if bucket_grounded
                else (sum(s.citation_f1 for s in bucket) / len(bucket)),
                4,
            ),
            "status_accuracy": round(
                sum(1 for s in bucket if s.refusal_correct) / len(bucket), 4
            ),
            "json_validity_rate": round(
                sum(1 for s in bucket if s.json_valid) / len(bucket), 4
            ),
        }

    en_f1 = float(per_lang.get("en", {}).get("citation_f1", 0.0))
    non_en_f1s = [
        float(metrics["citation_f1"])
        for lang, metrics in per_lang.items()
        if lang != "en"
    ]
    multilingual_parity = (
        round(min(non_en_f1s) / en_f1, 4) if (en_f1 > 0 and non_en_f1s) else 0.0
    )

    return {
        "total_samples": n,
        "grounded_citation_f1": round(grounded_f1, 4),
        "overall_citation_f1": round(overall_f1, 4),
        "status_accuracy": round(status_accuracy, 4),
        "refusal_recall": round(refusal_recall, 4),
        "json_validity_rate": round(json_validity_rate, 4),
        "multilingual_parity": multilingual_parity,
        "per_language": per_lang,
    }


def detect_data_leakage(
    train_prompts: Iterable[str], eval_samples: Iterable[dict]
) -> list[str]:
    """Return any eval sample IDs whose normalized prompt matches a training prompt."""
    normalized_train = {re.sub(r"\s+", " ", p.strip().lower()) for p in train_prompts if p}
    leaked_ids: list[str] = []
    for sample in eval_samples:
        norm_eval = re.sub(r"\s+", " ", str(sample.get("prompt", "")).strip().lower())
        if norm_eval and norm_eval in normalized_train:
            leaked_ids.append(str(sample.get("id", "<unknown>")))
    return leaked_ids
