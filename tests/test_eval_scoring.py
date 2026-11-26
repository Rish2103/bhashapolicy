"""Unit tests for BhashaPolicy scoring, JSON validation, leakage checks, and benchmark CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bhashapolicy.scoring import (  # noqa: E402
    aggregate_scores,
    detect_data_leakage,
    extract_citations,
    extract_json_payload,
    score_sample,
)


def test_extract_json_payload_fenced_and_unfenced() -> None:
    fenced = (
        "Under [DPDP Act 2023, Section 6(4)], consent may be withdrawn.\n"
        "```json\n"
        '{"status": "grounded", "language": "en", "citations": ["DPDP Act 2023, Section 6(4)"], "next_steps": ["Submit withdrawal request"]}\n'
        "```"
    )
    parsed, ok = extract_json_payload(fenced)
    assert ok is True
    assert parsed is not None
    assert parsed.status == "grounded"

    raw = (
        "Refusing request because HIPAA is outside scope. "
        '{"status": "refused", "language": "en", "citations": [], "next_steps": []}'
    )
    parsed_raw, ok_raw = extract_json_payload(raw)
    assert ok_raw is True
    assert parsed_raw is not None
    assert parsed_raw.status == "refused"


def test_citation_f1_and_refusal_scoring() -> None:
    gold_grounded = {
        "id": "g1",
        "language": "hi",
        "expected_status": "grounded",
        "gold_citations": ["DPDP Act 2023, Section 6(4)", "DPDP Act 2023, Section 12(3)"],
    }
    pred_grounded = (
        "आप [DPDP Act 2023, Section 6(4)] के तहत सहमति वापस ले सकते हैं।\n"
        '{"status": "grounded", "language": "hi", "citations": ["DPDP Act 2023, Section 6(4)"], "next_steps": ["सहमति वापस लें"]}'
    )
    s1 = score_sample(gold_grounded, pred_grounded)
    assert s1.json_valid is True
    assert s1.refusal_correct is True
    assert s1.citation_precision == 1.0
    assert s1.citation_recall == 0.5
    assert abs(s1.citation_f1 - (2 / 3)) < 1e-6

    gold_refusal = {
        "id": "r1",
        "language": "en",
        "expected_status": "refused",
        "gold_citations": [],
    }
    pred_refusal = (
        "Cannot answer because HIPAA is not in the provided Indian statutory context.\n"
        '{"status": "refused", "language": "en", "citations": [], "next_steps": []}'
    )
    s2 = score_sample(gold_refusal, pred_refusal)
    assert s2.refusal_correct is True
    assert s2.citation_f1 == 1.0


def test_aggregate_and_multilingual_parity() -> None:
    s_en = score_sample(
        {"id": "1", "language": "en", "expected_status": "grounded", "gold_citations": ["RTI Act 2005, Section 7(1)"]},
        'See [RTI Act 2005, Section 7(1)]. {"status": "grounded", "language": "en", "citations": ["RTI Act 2005, Section 7(1)"], "next_steps": ["File RTI"]}',
    )
    s_ta = score_sample(
        {"id": "2", "language": "ta", "expected_status": "grounded", "gold_citations": ["RTI Act 2005, Section 7(1)"]},
        'பார்க்க [RTI Act 2005, Section 7(1)]. {"status": "grounded", "language": "ta", "citations": ["RTI Act 2005, Section 7(1)"], "next_steps": ["RTI"]}',
    )
    agg = aggregate_scores([s_en, s_ta])
    assert agg["grounded_citation_f1"] == 1.0
    assert agg["multilingual_parity"] == 1.0
    assert agg["json_validity_rate"] == 1.0


def test_detect_data_leakage() -> None:
    eval_rows = [
        {"id": "e1", "prompt": "What is Section 7(1) of RTI Act 2005?"},
        {"id": "e2", "prompt": "Explain DPDP consent withdrawal."},
    ]
    leaked = detect_data_leakage(["  what is section 7(1) of rti act 2005? "], eval_rows)
    assert leaked == ["e1"]


def test_sample_frozen_jsonl_is_valid() -> None:
    sample_path = ROOT_DIR / "data" / "eval_frozen" / "sample_test.jsonl"
    lines = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 15
    langs = {row["language"] for row in lines}
    assert langs == {"en", "hi", "ta", "bn", "mr"}
    for row in lines:
        assert row["expected_status"] in {"grounded", "refused"}
        assert "prompt" in row and "gold_citations" in row


def test_full_frozen_test_jsonl_is_valid_and_disjoint() -> None:
    sample_path = ROOT_DIR / "data" / "eval_frozen" / "sample_test.jsonl"
    test_path = ROOT_DIR / "data" / "eval_frozen" / "test.jsonl"
    sample_rows = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    test_rows = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    assert len(test_rows) == 100
    assert detect_data_leakage([r["prompt"] for r in sample_rows], test_rows) == []
    for lang in ("en", "hi", "ta", "bn", "mr"):
        bucket = [r for r in test_rows if r["language"] == lang]
        assert len(bucket) == 20
        assert sum(1 for r in bucket if r["expected_status"] == "grounded") == 14
        assert sum(1 for r in bucket if r["expected_status"] == "refused") == 6
