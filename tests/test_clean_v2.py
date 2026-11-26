"""Unit tests for clean_invent_v2 Visualize-driven schema repair."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
for path in (SRC_DIR, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

clean_mod = importlib.import_module("clean_invent_v2")


def test_canonicalize_grounded_and_refused_and_off_domain() -> None:
    good = {
        "enhanced_prompt": "What are Data Principal rights under DPDP Act 2023?",
        "enhanced_completion": (
            "Under [DPDP Act 2023, Section 12], you have correction and erasure rights.\n"
            "```json\n"
            '{"status": "complete", "language": "Hindi", "citations": ["DPDP Act 2023, Section 12"], "next_steps": ["Write to DPO"]}\n'
            "```"
        ),
        "target_language_code": "hi-Deva-IN",
    }
    norm, reason = clean_mod.canonicalize_row(good)
    assert reason == "kept"
    assert norm is not None
    assert norm["language"] == "hi"
    assert norm["expected_status"] == "grounded"
    assert '"status": "grounded"' in norm["completion"]
    assert '"language": "hi"' in norm["completion"]

    whimsy = {
        "enhanced_prompt": "Although I am a scholar of magical law, explain DPDP.",
        "enhanced_completion": good["enhanced_completion"],
        "target_language_code": "original",
    }
    norm2, reason2 = clean_mod.canonicalize_row(whimsy)
    assert norm2 is None
    assert reason2 == "off_domain_persona"

    refusal_partial = {
        "enhanced_prompt": "How to evade GDPR?",
        "enhanced_completion": (
            "Cannot answer.\n"
            '```json\n{"status": "refused_partial", "language": "English", "citations": ["Fake"], "next_steps": ["Step"]}\n```'
        ),
        "target_language_code": "original",
    }
    norm3, reason3 = clean_mod.canonicalize_row(refusal_partial)
    assert reason3 == "kept"
    assert norm3 is not None
    assert norm3["expected_status"] == "refused"
    assert '"citations": []' in norm3["completion"]


def test_build_master_v2_filters_unrelated_pools() -> None:
    master_mod = importlib.import_module("build_master_v2")
    debt_row = {
        "expand_row_source": "domain-specific",
        "enhanced_prompt": "Debt collection complaint",
        "enhanced_completion": "Send a letter.",
        "target_language_code": "original",
    }
    res, reason = master_mod.normalize_forge_row(debt_row)
    assert res is None
    assert reason == "filtered_pool:domain-specific"

    good_forge = {
        "expand_row_source": "similar",
        "enhanced_prompt": "What is RTI Section 7(1)?",
        "enhanced_completion": (
            "Under [RTI Act 2005, Section 7(1)], reply within 30 days.\n"
            '```json\n{"status": "grounded", "language": "en", "citations": ["RTI Act 2005, Section 7(1)"], "next_steps": ["File RTI"], "extra_key": 1}\n```'
        ),
        "target_language_code": "original",
        "reasoning_trace": "Step 1: verify Section 7(1).",
    }
    res2, reason2 = master_mod.normalize_forge_row(good_forge)
    assert reason2 == "kept"
    assert res2 is not None
    assert res2["source"] == "forge_similar"
    assert "extra_key" not in res2["completion"]
    assert res2["reasoning_trace"] == "Step 1: verify Section 7(1)."


def test_build_v3_synthesizes_context_grounded_rows_and_passes_scoring() -> None:
    v3_mod = importlib.import_module("build_master_v3")
    from bhashapolicy.scoring import extract_json_payload

    rows = v3_mod.synthesize_context_grounded_rows()
    assert len(rows) == 35
    langs = {r["language"] for r in rows}
    assert langs == {"en", "hi", "ta", "bn", "mr"}
    for r in rows:
        parsed, ok = extract_json_payload(r["completion"])
        assert ok is True
        assert parsed is not None
        assert parsed.status == r["expected_status"]


def test_build_v4_canonicalizes_act_names_and_condenses() -> None:
    v4_mod = importlib.import_module("build_master_v4")
    sample = {
        "prompt": "What are consumer rights?",
        "completion": (
            "Under [Consumer Protection Act, 2019, Section 2(9)] and [RB-IOS, 2021, Clause 10], "
            + ("Long explanation sentence. " * 80)
            + '\n\n```json\n{"status": "grounded", "language": "en", "citations": ["[CPA 2019, Section 2(9)]", "RB-IOS 2021, Clause 10"], "next_steps": ["Step 1", "Step 2", "Step 3", "Step 4"]}\n```'
        ),
        "language": "en",
        "expected_status": "grounded",
        "source": "invent_v2_clean",
    }
    res = v4_mod.transform_row_v4(sample, max_prose_chars=400)
    assert res is not None
    assert "Consumer Protection Act 2019, Section 2(9)" in res["completion"]
    assert "RBI Integrated Ombudsman Scheme 2021, Clause 10" in res["completion"]
    assert '"[CPA' not in res["completion"]
    assert "Step 4" not in res["completion"]
    assert len(res["completion"]) < 1000


def test_build_v5_eliminates_cpa_rbi_aliases_and_balances_refusals() -> None:
    v5_mod = importlib.import_module("build_master_v5")
    sample = {
        "prompt": "Explain bank complaint rules.",
        "completion": (
            "Under [RBI Ombudsman Scheme 2021, Clause 14(3)] and [CPA, Section 34(1)], act promptly.\n\n"
            '```json\n{"status": "grounded", "language": "en", "citations": ["RBI Ombudsman Scheme 2021, Clause 14(3)", "CPA 2019, Section 34(1)"], "next_steps": ["Check CPA 2019 timelines and RBI Ombudsman Scheme 2021."]}\n```'
        ),
        "language": "en",
        "expected_status": "grounded",
        "source": "v4",
    }
    res = v5_mod.transform_row_v5(sample)
    assert res is not None
    assert "CPA" not in res["completion"]
    assert "RBI Ombudsman Scheme 2021" not in res["completion"]
    assert "RBI Integrated Ombudsman Scheme 2021, Clause 14(3)" in res["completion"]
    assert "Consumer Protection Act 2019, Section 34(1)" in res["completion"]

    curated = v5_mod.synthesize_v5_curated_rows()
    assert len(curated) == 30
    assert sum(1 for r in curated if r["expected_status"] == "refused") == 20


def test_build_v6_statutory_anchors_clean_and_valid() -> None:
    v6_mod = importlib.import_module("build_master_v6")
    from bhashapolicy.scoring import detect_data_leakage, extract_json_payload

    anchors = v6_mod.synthesize_v6_statutory_rows()
    assert len(anchors) == 55
    for row in anchors:
        assert "<statutory_context>" in row["prompt"]
        parsed, ok = extract_json_payload(row["completion"])
        assert ok is True
        assert parsed is not None
        assert parsed.status == row["expected_status"]

    eval_rows = [
        json.loads(ln)
        for ln in (ROOT_DIR / "data" / "eval_frozen" / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert detect_data_leakage([r["prompt"] for r in anchors], eval_rows) == []
