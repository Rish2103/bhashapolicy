"""Credit-safe Adaptive Data pipeline: Forge, Invent, Blueprint, Recipes, and Localize (API-02)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv() -> bool:
        return False

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bhashapolicy.config import (  # noqa: E402
    BLUEPRINT_SYSTEM_PROMPT,
    CREDIT_BUDGET_LIMITS,
    INVENT_ADVERSARIAL_PROMPT,
    SAFETY_CATEGORIES,
    TARGET_LANGUAGES,
    UNIVERSAL_FORGE_PROMPT,
)
from bhashapolicy.scoring import detect_data_leakage  # noqa: E402

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
EVAL_FROZEN_DIR = ROOT_DIR / "data" / "eval_frozen"

LOCALE_PAIRS = [
    {"country": "IN", "language": "hi"},
    {"country": "IN", "language": "ta"},
    {"country": "IN", "language": "bn"},
    {"country": "IN", "language": "mr"},
]


def load_frozen_eval_rows(eval_dir: Path = EVAL_FROZEN_DIR) -> list[dict]:
    """Load all frozen evaluation rows to enforce zero train/eval leakage."""
    rows: list[dict] = []
    if not eval_dir.exists():
        return rows
    for path in sorted(eval_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def check_local_file_leakage(local_dataset_path: Path, eval_dir: Path = EVAL_FROZEN_DIR) -> list[str]:
    """Verify a local JSON/JSONL/CSV dataset has zero prompt overlap with frozen eval."""
    eval_rows = load_frozen_eval_rows(eval_dir)
    if not eval_rows or not local_dataset_path.exists():
        return []
    suffix = local_dataset_path.suffix.lower()
    prompts: list[str] = []
    if suffix == ".jsonl":
        for line in local_dataset_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                prompts.append(str(item.get("prompt") or item.get("instruction") or ""))
    elif suffix == ".json":
        data = json.loads(local_dataset_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    prompts.append(str(item.get("prompt") or item.get("instruction") or ""))
    return detect_data_leakage(prompts, eval_rows)


def record_run_metadata(entry: dict, out_path: Path = ARTIFACTS_DIR / "dataset_runs.json") -> None:
    """Append Adaption dataset run metadata locally for auditability and reproducibility."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    if out_path.exists():
        history = json.loads(out_path.read_text(encoding="utf-8"))
    history.append(entry)
    out_path.write_text(json.dumps(history, indent=2), encoding="utf-8")


def validate_credit_budget(estimated_credits: float, budget_cap: float) -> None:
    """Abort if an Adaption estimate exceeds the phase guardrail."""
    if estimated_credits > budget_cap:
        raise RuntimeError(
            f"Estimated credits ({estimated_credits:.2f}) exceed phase cap ({budget_cap:.2f}). "
            "Reduce rows/expand settings or pass --budget-cap to override intentionally."
        )


def run_invent(
    client,
    *,
    rows: int,
    name: str,
    execute: bool,
    budget_cap: float,
    localize_sample_rate: float,
) -> dict:
    """Estimate (and optionally execute) Adaption Invent a Dataset for adversarial & domain data."""
    kwargs = {
        "rows": rows,
        "name": name,
        "training_type": "instruction_dataset",
        "dataset_prompt": INVENT_ADVERSARIAL_PROMPT,
        "localize": {"pairs": LOCALE_PAIRS, "sample_rate": localize_sample_rate},
    }
    quote = client.datasets.invent(**kwargs, estimate=True)
    print(
        f"[Invent Estimate] rows={rows} | estimated_credits={quote.estimated_credits} | "
        f"available_credits={quote.available_credits}"
    )
    validate_credit_budget(float(quote.estimated_credits), budget_cap)

    if not execute:
        print("Dry-run only (--estimate mode). Pass --execute to launch and spend credits.")
        return {"mode": "invent", "estimate_only": True, "estimated_credits": quote.estimated_credits}

    job = client.datasets.invent(**kwargs, estimate=False)
    print(f"[Invent Launched] dataset_id={job.id} | status={job.status}")
    final_status = client.datasets.wait_for_completion(job.id, timeout=3600)
    print(f"[Invent Completed] dataset_id={job.id} | status={final_status.status} | rows={final_status.row_count}")
    entry = {
        "mode": "invent",
        "dataset_id": job.id,
        "name": name,
        "status": final_status.status,
        "row_count": final_status.row_count,
        "estimated_credits": quote.estimated_credits,
    }
    record_run_metadata(entry)
    return entry


def bundle_raw_pdfs_to_zip(
    raw_dir: Path = ROOT_DIR / "data" / "raw",
    out_zip: Path = ROOT_DIR / "data" / "interim" / "statutory_corpus.zip",
) -> Path:
    """Package all raw PDFs in data/raw/ into a single ZIP for Forge upload."""
    pdfs = sorted(raw_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {raw_dir}")
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for pdf in pdfs:
            zf.write(pdf, arcname=pdf.name)
    return out_zip


def run_forge_upload(
    client,
    *,
    file_path: Path | None,
    preprocessing_mode: str,
    execute: bool,
    budget_cap: float,
    dataset_id: str | None = None,
) -> dict:
    """Upload a statutory PDF/ZIP to Forge (or reuse dataset_id), quote credits, and optionally launch."""
    if dataset_id is None:
        if file_path is None:
            raise ValueError("Provide either file_path or dataset_id for Forge.")
        leaked = check_local_file_leakage(file_path)
        if leaked:
            raise ValueError(f"Blocked upload due to frozen eval leakage on IDs: {leaked}")

        dataset = client.datasets.upload_file(str(file_path))
        dataset_id = dataset.dataset_id
        print(f"[Forge Uploaded] dataset_id={dataset_id} | file={file_path.name}")
    else:
        print(f"[Forge Reusing Dataset] dataset_id={dataset_id}")

    quote = client.datasets.get_preprocessing_credits(dataset_id)
    while not quote.is_final:
        time.sleep(2)
        quote = client.datasets.get_preprocessing_credits(dataset_id)

    print(
        f"[Forge Estimate] total_pages={quote.total_pages} | total_documents={quote.total_documents} | "
        f"extraction_cost={quote.extraction_cost} | available_credits={quote.available_credits}"
    )
    validate_credit_budget(float(quote.extraction_cost), budget_cap)
    if quote.insufficient_credits is not None:
        raise RuntimeError(f"Insufficient credits for preprocessing: {quote.insufficient_credits}")

    if not execute:
        print(f"Dry-run only. Re-run with --dataset-id {dataset_id} --execute to launch preprocessing.")
        return {
            "mode": "forge",
            "estimate_only": True,
            "dataset_id": dataset_id,
            "extraction_cost": quote.extraction_cost,
        }

    launch = client.datasets.launch_preprocessing(dataset_id, preprocessing_mode=preprocessing_mode)
    print(f"[Forge Launched] dataset_id={launch.dataset_id} | escrowed={launch.credits_escrowed}")
    final_status = client.datasets.wait_for_completion(dataset_id, timeout=3600)
    print(f"[Forge Completed] dataset_id={dataset_id} | status={final_status.status} | rows={final_status.row_count}")
    entry = {
        "mode": "forge",
        "dataset_id": dataset_id,
        "file": file_path.name if file_path is not None else dataset_id,
        "preprocessing_mode": preprocessing_mode,
        "status": final_status.status,
        "row_count": final_status.row_count,
    }
    record_run_metadata(entry)
    return entry


def build_column_mapping(
    *,
    prompt_col: str | None = None,
    completion_col: str | None = None,
    context_cols: list[str] | None = None,
    universal_prompt: str | None = None,
) -> dict:
    """Build a valid Adaption ColumnMapping dictionary from CLI arguments."""
    mapping: dict[str, object] = {}
    if prompt_col:
        mapping["prompt"] = prompt_col
    if completion_col:
        mapping["completion"] = completion_col
    if context_cols:
        mapping["context"] = context_cols
    if universal_prompt and not prompt_col:
        mapping["universal_prompt"] = universal_prompt
    if not mapping:
        raise ValueError("Provide at least one column mapping field (--completion-col, --prompt-col, or --context-cols).")
    return mapping


def run_adapt(
    client,
    *,
    dataset_id: str,
    column_mapping: dict,
    max_rows: int | None,
    similar_rows: int,
    domain_rows: int,
    general_rows: int,
    localize_sample_rate: float,
    execute: bool,
    budget_cap: float,
) -> dict:
    """Estimate and optionally execute Adaptive Data Recipes + Blueprint + Expand + Localize."""
    kwargs = {
        "column_mapping": column_mapping,
        "recipe_specification": {
            "recipes": {
                "prompt_rephrase": True,
                "deduplication": True,
                "reasoning_traces": True,
            }
        },
        "brand_controls": {
            "length": "detailed",
            "safety_categories": SAFETY_CATEGORIES,
            "hallucination_mitigation": True,
            "blueprint": BLUEPRINT_SYSTEM_PROMPT,
        },
        "expand": {
            "domain_rows": domain_rows,
            "general_rows": general_rows,
            "similar_rows": similar_rows,
        },
        "localize": {
            "pairs": LOCALE_PAIRS,
            "sample_rate": localize_sample_rate,
        },
        "training_type": "instruction_dataset",
    }
    if max_rows is not None:
        kwargs["job_specification"] = {"max_rows": max_rows}

    quote = client.datasets.adapt(dataset_id, **kwargs, estimate=True)
    print(
        f"[Adapt Estimate] dataset_id={dataset_id} | est_minutes={quote.estimated_minutes} | "
        f"est_credits={quote.estimated_credits_consumed}"
    )
    validate_credit_budget(float(quote.estimated_credits_consumed), budget_cap)

    if not execute:
        print("Dry-run only (--estimate mode). Pass --execute to run adaptation.")
        return {
            "mode": "adapt",
            "estimate_only": True,
            "dataset_id": dataset_id,
            "estimated_credits_consumed": quote.estimated_credits_consumed,
        }

    run = client.datasets.adapt(dataset_id, **kwargs, estimate=False)
    print(f"[Adapt Launched] dataset_id={dataset_id} | run_id={run.run_id}")
    final_status = client.datasets.wait_for_completion(dataset_id, timeout=3600)
    eval_summary = client.datasets.get_evaluation(dataset_id)
    quality = getattr(eval_summary, "quality", None)
    print(
        f"[Adapt Completed] dataset_id={dataset_id} | status={final_status.status} | "
        f"rows={final_status.row_count} | quality={quality}"
    )
    entry = {
        "mode": "adapt",
        "dataset_id": dataset_id,
        "run_id": run.run_id,
        "status": final_status.status,
        "row_count": final_status.row_count,
        "estimated_credits_consumed": quote.estimated_credits_consumed,
        "target_languages": list(TARGET_LANGUAGES),
    }
    record_run_metadata(entry)
    return entry


def run_combine(
    client,
    *,
    dataset_ids: list[str],
    name: str,
    execute: bool,
) -> dict:
    """Validate and optionally merge completed Adaptive Data datasets via datasets.combine."""
    validation = client.datasets.combine.validate(dataset_ids=dataset_ids)
    print(
        f"[Combine Validate] compatible={validation.compatible} | "
        f"training_type={validation.training_type} | est_rows={validation.total_estimated_rows}"
    )
    for issue in getattr(validation, "issues", []) or []:
        print(f"  - [{issue.level}] {issue.code}: {issue.message}")

    if not validation.compatible:
        raise RuntimeError("Datasets are not compatible for combine. Resolve blocking errors above.")

    if not execute:
        print("Dry-run only (--estimate mode). Pass --execute to create combined dataset.")
        return {
            "mode": "combine",
            "estimate_only": True,
            "compatible": validation.compatible,
            "total_estimated_rows": validation.total_estimated_rows,
        }

    created = client.datasets.combine.create(dataset_ids=dataset_ids, name=name)
    print(f"[Combine Created] dataset_id={created.dataset_id} | name={name}")
    entry = {
        "mode": "combine",
        "dataset_id": created.dataset_id,
        "source_dataset_ids": dataset_ids,
        "name": name,
        "total_estimated_rows": validation.total_estimated_rows,
    }
    record_run_metadata(entry)
    return entry


def run_upload_raw(
    client,
    *,
    file_path: Path,
    name: str,
    prompt_col: str,
    completion_col: str,
    execute: bool,
) -> dict:
    """Upload a locally cleaned JSONL/CSV dataset in raw mode (0 credits)."""
    leaked = check_local_file_leakage(file_path)
    if leaked:
        raise ValueError(f"Blocked upload due to frozen eval leakage on IDs: {leaked}")

    if not execute:
        print(f"Dry-run only: would upload {file_path} as raw dataset '{name}' (0 credits).")
        return {"mode": "upload-raw", "estimate_only": True, "file": str(file_path)}

    resp = client.datasets.upload_file(
        str(file_path),
        name=name,
        processing_mode="raw",
        column_mapping={"prompt": prompt_col, "completion": completion_col},
    )
    ds_id = resp.dataset_id
    print(f"[Raw Uploaded] dataset_id={ds_id} | name={name}")
    final_status = client.datasets.wait_for_completion(ds_id, timeout=600)
    print(f"[Raw Ready] dataset_id={ds_id} | status={final_status.status} | rows={final_status.row_count}")
    entry = {
        "mode": "upload-raw",
        "dataset_id": ds_id,
        "name": name,
        "status": final_status.status,
        "row_count": final_status.row_count,
    }
    record_run_metadata(entry)
    return entry


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Credit-gated Adaption Adaptive Data runner")
    parser.add_argument("--mode", choices=["invent", "forge", "adapt", "combine", "upload-raw"], required=True)
    parser.add_argument("--execute", action="store_true", help="Actually spend credits (default: estimate only)")
    parser.add_argument("--estimate", action="store_true", help="Explicitly run estimate-only dry run (default)")
    parser.add_argument("--budget-cap", type=float, default=float(CREDIT_BUDGET_LIMITS["phase1_data_prep"]))
    parser.add_argument("--name", type=str, default="bhashapolicy-v1-invent")
    parser.add_argument("--rows", type=int, default=600, help="Rows for invent mode")
    parser.add_argument("--file", type=Path, default=None, help="Local PDF/ZIP/JSONL path for forge mode")
    parser.add_argument("--bundle-raw-zip", action="store_true", help="Zip all PDFs in data/raw/ for forge mode")
    parser.add_argument("--preprocessing-mode", choices=["per_page", "per_document"], default="per_page")
    parser.add_argument("--dataset-id", type=str, default=None, help="Existing Adaption dataset_id for forge/adapt")
    parser.add_argument("--dataset-ids", nargs="+", default=None, help="Source dataset IDs for combine mode")
    parser.add_argument("--prompt-col", type=str, default=None)
    parser.add_argument("--completion-col", type=str, default=None)
    parser.add_argument("--context-cols", nargs="+", default=None)
    parser.add_argument("--use-universal-prompt", action="store_true", help="Include UNIVERSAL_FORGE_PROMPT")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional cap <= dataset row_count")
    parser.add_argument("--similar-rows", type=int, default=400)
    parser.add_argument("--domain-rows", type=int, default=300)
    parser.add_argument("--general-rows", type=int, default=400)
    parser.add_argument("--localize-rate", type=float, default=0.5)
    args = parser.parse_args()

    execute = bool(args.execute and not args.estimate)
    api_key = os.getenv("ADAPTION_API_KEY", "").strip()
    if not api_key or api_key == "pt_live_your_key_here":
        print("ERROR: Configure ADAPTION_API_KEY in .env before running.")
        return 1

    from adaption import Adaption

    with Adaption(api_key=api_key) as client:
        if args.mode == "invent":
            run_invent(
                client,
                rows=args.rows,
                name=args.name,
                execute=execute,
                budget_cap=args.budget_cap,
                localize_sample_rate=args.localize_rate,
            )
        elif args.mode == "forge":
            target_file = args.file
            if args.bundle_raw_zip and args.dataset_id is None:
                target_file = bundle_raw_pdfs_to_zip()
                print(f"[Bundled Raw PDFs] {target_file}")
            if target_file is None and args.dataset_id is None:
                raise ValueError("--file, --bundle-raw-zip, or --dataset-id is required for --mode forge")
            run_forge_upload(
                client,
                file_path=target_file,
                preprocessing_mode=args.preprocessing_mode,
                execute=execute,
                budget_cap=args.budget_cap,
                dataset_id=args.dataset_id,
            )
        elif args.mode == "adapt":
            if not args.dataset_id:
                raise ValueError("--dataset-id is required for --mode adapt")
            col_map = build_column_mapping(
                prompt_col=args.prompt_col,
                completion_col=args.completion_col,
                context_cols=args.context_cols,
                universal_prompt=UNIVERSAL_FORGE_PROMPT if args.use_universal_prompt else None,
            )
            run_adapt(
                client,
                dataset_id=args.dataset_id,
                column_mapping=col_map,
                max_rows=args.max_rows,
                similar_rows=args.similar_rows,
                domain_rows=args.domain_rows,
                general_rows=args.general_rows,
                localize_sample_rate=args.localize_rate,
                execute=execute,
                budget_cap=args.budget_cap,
            )
        elif args.mode == "combine":
            if not args.dataset_ids or len(args.dataset_ids) < 2:
                raise ValueError("--dataset-ids requires at least 2 completed dataset IDs for --mode combine")
            run_combine(
                client,
                dataset_ids=args.dataset_ids,
                name=args.name,
                execute=execute,
            )
        elif args.mode == "upload-raw":
            if args.file is None:
                raise ValueError("--file is required for --mode upload-raw")
            run_upload_raw(
                client,
                file_path=args.file,
                name=args.name,
                prompt_col=args.prompt_col or "prompt",
                completion_col=args.completion_col or "completion",
                execute=execute,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
