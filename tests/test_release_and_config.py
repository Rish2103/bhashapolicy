"""Tests for Model Card rendering, safe archive extraction, and config constants."""

from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
for path in (SRC_DIR, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import importlib  # noqa: E402
from bhashapolicy.config import CREDIT_BUDGET_LIMITS, TARGET_LANGUAGES  # noqa: E402

release_mod = importlib.import_module("03_release_hf_kaggle")


def test_config_languages_and_budget() -> None:
    assert TARGET_LANGUAGES == ("en", "hi", "ta", "bn", "mr")
    assert CREDIT_BUDGET_LIMITS["reserve_floor"] >= 100


def test_render_model_card_with_metrics(tmp_path: Path) -> None:
    metrics_file = tmp_path / "metrics.json"
    metrics_file.write_text(
        json.dumps(
            {
                "base": {
                    "grounded_citation_f1": 0.42,
                    "status_accuracy": 0.65,
                    "refusal_recall": 0.40,
                    "json_validity_rate": 0.78,
                    "multilingual_parity": 0.55,
                },
                "bhashapolicy": {
                    "grounded_citation_f1": 0.86,
                    "status_accuracy": 0.94,
                    "refusal_recall": 0.92,
                    "json_validity_rate": 0.99,
                    "multilingual_parity": 0.88,
                },
            }
        ),
        encoding="utf-8",
    )
    card = release_mod.render_model_card("bhashapolicy-qwen3.5-4b", "Qwen/Qwen3.5-4B", metrics_file)
    assert "86.00%" in card
    assert "Qwen/Qwen3.5-4B" in card
    assert "bhashapolicy-qwen3.5-4b" in card


def test_safe_unpack_tgz_blocks_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "bad.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo(name="../evil.txt")
        payload = b"bad"
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))

    try:
        release_mod.safe_unpack_tgz(archive, tmp_path / "out")
        raised = False
    except ValueError:
        raised = True
    assert raised is True


def test_prepare_dataset_bundle_and_kaggle_metadata(tmp_path: Path) -> None:
    train_src = tmp_path / "train.jsonl"
    eval_src = tmp_path / "test.jsonl"
    train_src.write_text('{"prompt":"p","completion":"c"}\n', encoding="utf-8")
    eval_src.write_text('{"id":"1","prompt":"q"}\n', encoding="utf-8")

    bundle = release_mod.prepare_dataset_bundle(
        train_src,
        eval_src,
        tmp_path / "ds_out",
        "bhashapolicy-multilingual-civic-qa",
    )
    assert (bundle / "train.jsonl").exists()
    assert (bundle / "eval_test.jsonl").exists()
    readme = (bundle / "README.md").read_text(encoding="utf-8")
    assert "(1 rows)" in readme

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "README.md").write_text("---\nlicense: apache-2.0\n---\n\n# Model\n\n`<10B` open model", encoding="utf-8")
    model_meta, instance_meta = release_mod.build_kaggle_model_metadata(
        model_dir, "rishabh", "bhashapolicy-qwen3.5-4b", "Qwen/Qwen3.5-4B"
    )
    assert model_meta["slug"] == "bhashapolicy-qwen3-5-4b"
    assert "license: apache-2.0" not in model_meta["description"]
    assert "<10B" not in model_meta["description"]
    assert "sub-10B" in model_meta["description"]
    assert instance_meta["framework"] == "Transformers"
    assert instance_meta["instanceSlug"] == "qwen3-5-4b-lora"
