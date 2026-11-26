"""Tests for credit-budget guardrails, leakage checks, and AutoScientist parameter validation."""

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

prep_mod = importlib.import_module("01_prepare_data")
as_mod = importlib.import_module("02_run_autoscientist")


def test_credit_budget_guardrail() -> None:
    prep_mod.validate_credit_budget(250.0, 300.0)
    try:
        prep_mod.validate_credit_budget(350.0, 300.0)
        raised = False
    except RuntimeError:
        raised = True
    assert raised is True


def test_local_file_leakage_blocks_matching_eval_prompt(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval_frozen"
    eval_dir.mkdir()
    (eval_dir / "test.jsonl").write_text(
        json.dumps({"id": "eval-1", "prompt": "What is Section 7(1) of RTI Act 2005?"}) + "\n",
        encoding="utf-8",
    )
    train_file = tmp_path / "train.jsonl"
    train_file.write_text(
        json.dumps({"prompt": "What is Section 7(1) of RTI Act 2005?", "context": "..."}) + "\n",
        encoding="utf-8",
    )
    leaked = prep_mod.check_local_file_leakage(train_file, eval_dir=eval_dir)
    assert leaked == ["eval-1"]


def test_validate_autoscientist_inputs() -> None:
    assert as_mod.validate_autoscientist_inputs(1000, 0, 0, 3, 0.75) == 1000
    assert as_mod.validate_autoscientist_inputs(600, 200, 200, 3, 0.75) == 1000
    try:
        as_mod.validate_autoscientist_inputs(500, 100, 100, 3, 0.75)
        raised = False
    except ValueError:
        raised = True
    assert raised is True


def test_bundle_raw_pdfs_to_zip(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "a.pdf").write_bytes(b"%PDF-1.4\n")
    (raw_dir / "b.pdf").write_bytes(b"%PDF-1.4\n")
    (raw_dir / "README.md").write_text("ignore", encoding="utf-8")
    out_zip = tmp_path / "interim" / "corpus.zip"
    zip_path = prep_mod.bundle_raw_pdfs_to_zip(raw_dir=raw_dir, out_zip=out_zip)
    assert zip_path.exists()
    import zipfile

    with zipfile.ZipFile(zip_path, "r") as zf:
        assert sorted(zf.namelist()) == ["a.pdf", "b.pdf"]


def test_build_column_mapping() -> None:
    m1 = prep_mod.build_column_mapping(completion_col="page_text")
    assert m1 == {"completion": "page_text"}
    m2 = prep_mod.build_column_mapping(context_cols=["text"], universal_prompt="Answer concisely.")
    assert m2 == {"context": ["text"], "universal_prompt": "Answer concisely."}
    try:
        prep_mod.build_column_mapping()
        raised = False
    except ValueError:
        raised = True
    assert raised is True
