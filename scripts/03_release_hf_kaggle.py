"""Unpack Adaption best-checkpoint.tgz, generate Model Cards, and publish to Hugging Face & Kaggle."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional when running without python-dotenv
    def load_dotenv() -> bool:
        return False


def safe_unpack_tgz(archive_path: Path, target_dir: Path) -> Path:
    """Safely extract a .tgz/.tar.zst checkpoint archive preventing path traversal."""
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_target = target_dir.resolve()
    magic = archive_path.read_bytes()[:4]

    # Adaption AutoScientist downloads may use Zstandard (.tar.zst magic 28 b5 2f fd) with .tgz suffix.
    if magic == b"\x28\xb5\x2f\xfd":
        listing = subprocess.run(
            ["tar", "-tf", str(archive_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        for raw_member in listing.stdout.splitlines():
            member_name = raw_member.strip()
            if not member_name:
                continue
            member_path = (resolved_target / member_name).resolve()
            if member_path != resolved_target and not str(member_path).startswith(str(resolved_target) + os.sep):
                raise ValueError(f"Blocked unsafe tar path: {member_name}")
        subprocess.run(
            ["tar", "-xf", str(archive_path), "-C", str(resolved_target)],
            check=True,
        )
        return resolved_target

    with tarfile.open(archive_path, "r:*") as tar:
        for member in tar.getmembers():
            member_path = (resolved_target / member.name).resolve()
            if member_path != resolved_target and not str(member_path).startswith(str(resolved_target) + os.sep):
                raise ValueError(f"Blocked unsafe tar path: {member.name}")
        tar.extractall(path=resolved_target)
    return resolved_target


def render_model_card(
    repo_name: str,
    base_model: str,
    metrics_path: Path | None = None,
) -> str:
    """Render a complete Hugging Face & Kaggle compatible Model Card (README.md)."""
    metrics_section = "_Pending final benchmark run (`eval/benchmark.py`)._"
    if metrics_path and metrics_path.exists():
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        rows = [
            "| Model | Grounded Citation F1 | Status/Refusal Acc | Refusal Recall | JSON Validity | Multilingual Parity |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for label, m in data.items():
            rows.append(
                f"| {label} | {m['grounded_citation_f1']:.2%} | {m['status_accuracy']:.2%} | "
                f"{m['refusal_recall']:.2%} | {m['json_validity_rate']:.2%} | {m['multilingual_parity']:.2f} |"
            )
        metrics_section = "\n".join(rows)

    return f"""---
language:
- en
- hi
- ta
- bn
- mr
license: apache-2.0
base_model: {base_model}
tags:
- adaption
- autoscientist
- adaptive-data
- multilingual
- legal-civic
- open-weights
---

# {repo_name}

**BhashaPolicy** is a specialized `<10B` open-weight multilingual regulatory and civic information model trained end-to-end on **Adaption** (`Adaptive Data` + `AutoScientist` + `Visualize`) for the **Adaptive Intelligence Challenge**.

## Key Capabilities
- **Grounded Statutory Citations:** Inline `[Act Short Name, Section X]` citations verified against public Indian statutory texts (DPDP Act 2023, Consumer Protection Act 2019, RBI Integrated Ombudsman Scheme 2021, RTI Act 2005).
- **Deterministic Refusal:** Emits `"status": "refused"` on out-of-scope or unsupported queries instead of fabricating legal sections.
- **5-Language Support:** English (`en`), Hindi (`hi`), Tamil (`ta`), Bengali (`bn`), and Marathi (`mr`).
- **Structured Output:** Human-readable guidance followed by a validated JSON object (`status`, `language`, `citations`, `next_steps`).

## Benchmark Results (Frozen Contamination-Free Test Set)

{metrics_section}

## Adaption Training Pipeline
1. **Adaptive Data (`Forge` + `Invent`):** Extracted primary statutory PDFs (`per_page` / `per_document`) and synthesized adversarial refusal scenarios.
2. **Recipes & Blueprint:** Applied deduplication, reasoning traces, hallucination mitigation, and global citation/refusal Blueprint rules.
3. **Expand & Localize:** Localized across `en`, `hi`, `ta`, `bn`, `mr` with general diversity mixing.
4. **Visualize Audit:** Inspected slice-level length, citation integrity, and refusal distribution in Adaption Visualize to refine `v2`–`v6` data (`0` JSON schema drift in `v2`+, `0` eval leakage).
5. **AutoScientist:** Co-optimized LoRA SFT recipe on `{base_model}` (`<10B`).

## Quick Inference

```python
from bhashapolicy.inference import BhashaPolicyAssistant

assistant = BhashaPolicyAssistant(
    model_id="{base_model}",
    adapter_dir="./",
)
print(assistant.answer("How many days does a PIO have under RTI Act 2005?", language="en"))
```

## Responsible Use Disclaimer
This model provides statutory and procedural information for educational and civic-aid workflows. It is **not** a substitute for a licensed advocate or formal legal advice.
"""


def render_dataset_card(repo_name: str, train_count: int, eval_count: int) -> str:
    """Render a Hugging Face & Kaggle compatible Dataset Card (README.md)."""
    return f"""---
language:
- en
- hi
- ta
- bn
- mr
license: apache-2.0
task_categories:
- question-answering
- text-generation
tags:
- adaption
- adaptive-data
- legal-civic
- india
- multilingual
---

# {repo_name}

**BhashaPolicy Multilingual Statutory QA & Adversarial Refusal Dataset** built with **Adaption** (`Forge`, `Invent`, `Blueprint`, `242-Language Localize`, and `Visualize`) from public Indian statutory texts:
- Digital Personal Data Protection Act, 2023 (`DPDP Act 2023`)
- Right to Information Act, 2005 (`RTI Act 2005`)
- Consumer Protection Act, 2019 (`Consumer Protection Act 2019`)
- RBI Integrated Ombudsman Scheme, 2021 (`RBI Integrated Ombudsman Scheme 2021`)

## Splits & Schema
- `train.jsonl` ({train_count} rows): Schema-validated multilingual (`en`, `hi`, `ta`, `bn`, `mr`) instruction-response pairs (`prompt`, `completion`, `language`, `expected_status`, `source`) audited in Adaption Visualize with `0` JSON schema drift and `0` eval leakage.
- `eval_test.jsonl` ({eval_count} rows): Stratified, frozen contamination-free benchmark split (20 queries per language × 5 languages: 70% grounded statutory QA, 30% adversarial refusal traps).
"""


def prepare_dataset_bundle(
    train_jsonl: Path,
    eval_jsonl: Path,
    dataset_dir: Path,
    repo_name: str,
) -> Path:
    """Stage train/eval JSONL files and a Dataset Card into dataset_dir."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    train_dst = dataset_dir / "train.jsonl"
    eval_dst = dataset_dir / "eval_test.jsonl"
    shutil.copy2(train_jsonl, train_dst)
    shutil.copy2(eval_jsonl, eval_dst)
    train_count = sum(1 for ln in train_dst.read_text(encoding="utf-8").splitlines() if ln.strip())
    eval_count = sum(1 for ln in eval_dst.read_text(encoding="utf-8").splitlines() if ln.strip())
    (dataset_dir / "README.md").write_text(
        render_dataset_card(repo_name, train_count, eval_count),
        encoding="utf-8",
    )
    return dataset_dir


def publish_huggingface(model_dir: Path, repo_id: str, token: str) -> str:
    """Upload model weights & Model Card to Hugging Face Hub."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(model_dir), repo_id=repo_id, repo_type="model")
    return f"https://huggingface.co/{repo_id}"


def publish_huggingface_dataset(dataset_dir: Path, repo_id: str, token: str) -> str:
    """Upload staged dataset JSONLs & Dataset Card to Hugging Face Hub."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(folder_path=str(dataset_dir), repo_id=repo_id, repo_type="dataset")
    return f"https://huggingface.co/datasets/{repo_id}"


def _kaggle_slug(raw: str) -> str:
    """Normalize a string into a Kaggle-valid lowercase hyphenated slug."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")
    return re.sub(r"-{2,}", "-", cleaned)


def _kaggle_markdown(raw_md: str) -> str:
    """Strip Hugging Face YAML frontmatter and avoid angle-bracket HTML escaping on Kaggle."""
    stripped = re.sub(r"\A---\s*\n.*?\n---\s*\n+", "", raw_md, flags=re.DOTALL)
    return stripped.replace("`<10B`", "sub-10B").replace("<10B", "sub-10B").strip()


def build_kaggle_model_metadata(model_dir: Path, owner_slug: str, model_slug: str, base_model: str) -> tuple[dict, dict]:
    """Build Kaggle model-metadata.json and model-instance-metadata.json dicts."""
    raw_readme = (model_dir / "README.md").read_text(encoding="utf-8") if (model_dir / "README.md").exists() else model_slug
    readme_text = _kaggle_markdown(raw_readme)
    safe_model_slug = _kaggle_slug(model_slug)
    model_meta = {
        "ownerSlug": owner_slug,
        "title": f"BhashaPolicy {base_model.split('/')[-1]}",
        "slug": safe_model_slug,
        "subtitle": "Multilingual Indian regulatory & civic compliance specialist built with Adaption",
        "isPrivate": False,
        "description": readme_text,
        "provenanceSources": "Built using Adaption Adaptive Data, Visualize, and AutoScientist",
    }
    instance_meta = {
        "ownerSlug": owner_slug,
        "modelSlug": safe_model_slug,
        "instanceSlug": "qwen3-5-4b-lora" if "4b" in safe_model_slug else "qwen3-5-9b-lora",
        "framework": "Transformers",
        "overview": readme_text[:2000],
        "licenseName": "Apache 2.0",
        "fineTunable": True,
    }
    return model_meta, instance_meta


def _get_authenticated_kaggle_api():
    """Authenticate KaggleApi supporting both KGAT_ access tokens and legacy keys."""
    kaggle_key = os.getenv("KAGGLE_KEY", "").strip()
    if kaggle_key.startswith("KGAT_") and not os.getenv("KAGGLE_API_TOKEN"):
        os.environ["KAGGLE_API_TOKEN"] = kaggle_key
    import kaggle

    api = kaggle.KaggleApi()
    api.authenticate()
    return api


def publish_kaggle(
    model_dir: Path,
    owner_slug: str,
    model_slug: str,
    base_model: str = "Qwen/Qwen3.5-4B",
) -> str:
    """Publish model and variation to Kaggle Models using Kaggle API."""
    model_meta, instance_meta = build_kaggle_model_metadata(model_dir, owner_slug, model_slug, base_model)
    safe_model_slug = model_meta["slug"]
    (model_dir / "model-metadata.json").write_text(json.dumps(model_meta, indent=2), encoding="utf-8")
    (model_dir / "model-instance-metadata.json").write_text(json.dumps(instance_meta, indent=2), encoding="utf-8")

    api = _get_authenticated_kaggle_api()
    try:
        api.model_get(f"{owner_slug}/{safe_model_slug}")
        api.model_update(str(model_dir))
    except Exception:
        create_resp = api.model_create_new(str(model_dir))
        if getattr(create_resp, "error", None):
            raise RuntimeError(f"Kaggle model creation failed: {create_resp.error}")

    instance_handle = f"{owner_slug}/{safe_model_slug}/Transformers/{instance_meta['instanceSlug']}"
    try:
        api.model_instance_get(instance_handle)
        inst_resp = api.model_instance_version_create(
            instance_handle,
            str(model_dir),
            version_notes="Adaptive Intelligence Challenge open-weight release",
            dir_mode="zip",
        )
    except Exception:
        inst_resp = api.model_instance_create(str(model_dir), dir_mode="zip")
    if getattr(inst_resp, "error", None):
        raise RuntimeError(f"Kaggle model instance upload failed: {inst_resp.error}")
    return f"https://www.kaggle.com/models/{owner_slug}/{safe_model_slug}"


def publish_kaggle_dataset(
    dataset_dir: Path,
    owner_slug: str,
    dataset_slug: str,
    license_name: str = "apache-2.0",
) -> str:
    """Publish or update dataset bundle on Kaggle Datasets."""
    readme_text = (dataset_dir / "README.md").read_text(encoding="utf-8") if (dataset_dir / "README.md").exists() else dataset_slug
    dataset_meta = {
        "title": "BhashaPolicy Multilingual Civic QA Dataset",
        "id": f"{owner_slug}/{dataset_slug}",
        "subtitle": "5-language Indian statutory QA & refusal corpus built with Adaption",
        "description": readme_text,
        "licenses": [{"name": license_name}],
    }
    (dataset_dir / "dataset-metadata.json").write_text(json.dumps(dataset_meta, indent=2), encoding="utf-8")

    api = _get_authenticated_kaggle_api()
    try:
        api.dataset_status(f"{owner_slug}/{dataset_slug}")
        ds_resp = api.dataset_create_version(
            str(dataset_dir),
            version_notes="Updated BhashaPolicy dataset release",
            convert_to_csv=False,
        )
    except Exception:
        ds_resp = api.dataset_create_new(str(dataset_dir), public=True, convert_to_csv=False)
    if getattr(ds_resp, "error", None):
        raise RuntimeError(f"Kaggle dataset upload failed: {ds_resp.error}")
    return f"https://www.kaggle.com/datasets/{owner_slug}/{dataset_slug}"


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Package & publish BhashaPolicy to Hugging Face and Kaggle")
    parser.add_argument("--archive", type=Path, default=None, help="Path to best-checkpoint.tgz")
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/release_bundle"), help="Output bundle dir")
    parser.add_argument("--base-model", type=str, default=os.getenv("ADAPTION_BASE_MODEL", "Qwen/Qwen3.5-4B"))
    parser.add_argument("--repo-name", type=str, default="bhashapolicy-qwen3.5-4b")
    parser.add_argument("--metrics-json", type=Path, default=Path("artifacts/benchmark_results.json"))
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/interim/bhashapolicy_v4_master.jsonl"))
    parser.add_argument("--eval-jsonl", type=Path, default=Path("data/eval_frozen/test.jsonl"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("artifacts/dataset_release"))
    parser.add_argument("--dataset-repo-name", type=str, default="bhashapolicy-multilingual-civic-qa")
    parser.add_argument("--push-hf", action="store_true", help="Upload bundle to Hugging Face Hub")
    parser.add_argument("--push-kaggle", action="store_true", help="Upload bundle to Kaggle Models")
    parser.add_argument("--push-hf-dataset", action="store_true", help="Upload dataset to Hugging Face Datasets")
    parser.add_argument("--push-kaggle-dataset", action="store_true", help="Upload dataset to Kaggle Datasets")
    args = parser.parse_args()

    if args.archive is not None:
        safe_unpack_tgz(args.archive, args.model_dir)
    else:
        args.model_dir.mkdir(parents=True, exist_ok=True)

    adapter_cfg_path = args.model_dir / "adapter_config.json"
    if adapter_cfg_path.exists():
        adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
        if adapter_cfg.get("base_model_name_or_path") != args.base_model:
            adapter_cfg["base_model_name_or_path"] = args.base_model
            adapter_cfg_path.write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")

    card = render_model_card(args.repo_name, args.base_model, args.metrics_json)
    (args.model_dir / "README.md").write_text(card, encoding="utf-8")
    print(f"Wrote Model Card: {args.model_dir / 'README.md'}")

    if args.push_hf:
        hf_token = os.environ["HF_TOKEN"]
        hf_user = os.environ["HF_USERNAME"]
        url = publish_huggingface(args.model_dir, f"{hf_user}/{args.repo_name}", hf_token)
        print(f"Published Hugging Face Model: {url}")

    if args.push_kaggle:
        kaggle_user = os.environ["KAGGLE_USERNAME"]
        url = publish_kaggle(args.model_dir, kaggle_user, args.repo_name, base_model=args.base_model)
        print(f"Published Kaggle Model: {url}")

    if args.push_hf_dataset or args.push_kaggle_dataset:
        prepare_dataset_bundle(args.train_jsonl, args.eval_jsonl, args.dataset_dir, args.dataset_repo_name)
        print(f"Staged Dataset Card: {args.dataset_dir / 'README.md'}")

    if args.push_hf_dataset:
        hf_token = os.environ["HF_TOKEN"]
        hf_user = os.environ["HF_USERNAME"]
        d_url = publish_huggingface_dataset(args.dataset_dir, f"{hf_user}/{args.dataset_repo_name}", hf_token)
        print(f"Published Hugging Face Dataset: {d_url}")

    if args.push_kaggle_dataset:
        kaggle_user = os.environ["KAGGLE_USERNAME"]
        d_url = publish_kaggle_dataset(args.dataset_dir, kaggle_user, args.dataset_repo_name)
        print(f"Published Kaggle Dataset: {d_url}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
