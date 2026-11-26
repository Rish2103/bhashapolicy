"""Launch Adaption AutoScientist (<10B), monitor win-rate, and download best-checkpoint.tgz (API-03)."""

from __future__ import annotations

import argparse
import json
import os
import sys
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

from bhashapolicy.config import DEFAULT_BASE_MODEL  # noqa: E402

MIN_ROWS_STANDARD_SFT = 1000
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"


def validate_autoscientist_inputs(
    dataset_row_count: int | None,
    augmentation_domain_rows: int,
    augmentation_general_rows: int,
    max_iterations: int,
    target_win_rate: float,
) -> int:
    """Validate Adaption AutoScientist row minimums and parameter bounds before launch."""
    base_rows = dataset_row_count or 0
    effective_rows = base_rows + augmentation_domain_rows + augmentation_general_rows
    if effective_rows < MIN_ROWS_STANDARD_SFT:
        raise ValueError(
            f"Effective rows ({effective_rows}) < {MIN_ROWS_STANDARD_SFT} minimum for AutoScientist SFT."
        )
    if not (1 <= max_iterations <= 5):
        raise ValueError(f"max_iterations must be in [1, 5], got {max_iterations}")
    if not (0.5 <= target_win_rate <= 1.0):
        raise ValueError(f"target_win_rate must be in [0.5, 1.0], got {target_win_rate}")
    return effective_rows


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run Adaption AutoScientist for BhashaPolicy")
    parser.add_argument("--dataset-id", type=str, required=True, help="Completed Adaptive Data dataset_id")
    parser.add_argument("--model", type=str, default=os.getenv("ADAPTION_BASE_MODEL", DEFAULT_BASE_MODEL))
    parser.add_argument("--aug-domain-rows", type=int, default=0, help="0..40000")
    parser.add_argument("--aug-general-rows", type=int, default=0, help="0..50000")
    parser.add_argument("--data-format", choices=["chat", "instruction"], default=None, help="Raw dataset format")
    parser.add_argument("--prompt-col", type=str, default=None, help="Prompt column name for column_mapping")
    parser.add_argument("--completion-col", type=str, default=None, help="Completion column name for column_mapping")
    parser.add_argument("--voucher", type=str, default=None, help="Optional Adaption voucher code (e.g. AdaptYourWorld)")
    parser.add_argument("--max-iterations", type=int, default=3, help="1..5")
    parser.add_argument("--target-win-rate", type=float, default=0.75, help="0.5..1.0")
    parser.add_argument("--n-epochs", type=float, default=None, help="Optional override for initial n_epochs")
    parser.add_argument("--lora-r", type=float, default=None, help="Optional override for initial lora_r")
    parser.add_argument("--lora-alpha", type=float, default=None, help="Optional override for initial lora_alpha")
    parser.add_argument("--learning-rate", type=float, default=None, help="Optional override for initial learning_rate")
    parser.add_argument("--execute", action="store_true", help="Launch training (default: recommend hyperparams only)")
    parser.add_argument("--out-archive", type=Path, default=CHECKPOINTS_DIR / "best-checkpoint.tgz")
    args = parser.parse_args()

    api_key = os.getenv("ADAPTION_API_KEY", "").strip()
    if not api_key or api_key == "pt_live_your_key_here":
        print("ERROR: Configure ADAPTION_API_KEY in .env before running.")
        return 1

    from adaption import Adaption

    with Adaption(api_key=api_key) as client:
        ds = client.datasets.get(args.dataset_id)
        if ds.status != "succeeded":
            raise RuntimeError(f"Dataset {args.dataset_id} status is '{ds.status}', expected 'succeeded'.")

        effective_rows = validate_autoscientist_inputs(
            ds.row_count,
            args.aug_domain_rows,
            args.aug_general_rows,
            args.max_iterations,
            args.target_win_rate,
        )
        print(
            f"[Dataset Ready] id={ds.dataset_id} | base_rows={ds.row_count} | "
            f"effective_rows={effective_rows} | model={args.model}"
        )

        rec = client.autoscientist.recommend_hyperparams(
            dataset_id=args.dataset_id,
            model=args.model,
            augmentation_domain_rows=args.aug_domain_rows,
            augmentation_general_rows=args.aug_general_rows,
        )
        print(f"[Recommended Hyperparams] model={rec.model}\n{rec.hyperparams}")

        if not args.execute:
            print("Dry-run only (hyperparameter recommendation). Pass --execute to start AutoScientist.")
            return 0

        hyperparams_payload = (
            rec.hyperparams.model_dump(exclude_none=True)
            if hasattr(rec.hyperparams, "model_dump")
            else dict(rec.hyperparams)
        )
        if args.n_epochs is not None:
            hyperparams_payload["n_epochs"] = args.n_epochs
        if args.lora_r is not None:
            hyperparams_payload["lora_r"] = args.lora_r
        if args.lora_alpha is not None:
            hyperparams_payload["lora_alpha"] = args.lora_alpha
        if args.learning_rate is not None:
            hyperparams_payload["learning_rate"] = args.learning_rate
        create_kwargs: dict = {
            "dataset_id": args.dataset_id,
            "model": args.model,
            "training_method": "instruction",
            "hyperparams": hyperparams_payload,
            "augmentation_domain_rows": args.aug_domain_rows,
            "augmentation_general_rows": args.aug_general_rows,
            "max_iterations": args.max_iterations,
            "target_win_rate": args.target_win_rate,
        }
        if args.data_format:
            create_kwargs["data_format"] = args.data_format
        if args.prompt_col or args.completion_col:
            col_map: dict[str, str] = {}
            if args.prompt_col:
                col_map["prompt"] = args.prompt_col
            if args.completion_col:
                col_map["completion"] = args.completion_col
            create_kwargs["column_mapping"] = col_map
        if args.voucher:
            create_kwargs["voucher"] = args.voucher

        run = client.autoscientist.create(**create_kwargs)
        print(f"[AutoScientist Launched] run_id={run.id} | status={run.status}")

        completed = client.autoscientist.wait_for_completion(run.id)
        print(
            f"[AutoScientist Finished] run_id={completed.id} | status={completed.status} | "
            f"iterations={completed.iterations_completed}/{completed.max_iterations} | "
            f"best_win_rate={completed.best_win_rate}"
        )

        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        run_record = {
            "run_id": completed.id,
            "dataset_id": completed.dataset_id,
            "model": completed.model,
            "status": completed.status,
            "iterations_completed": completed.iterations_completed,
            "best_win_rate": completed.best_win_rate,
            "download_available": completed.download_available,
            "error": completed.error,
        }
        (ARTIFACTS_DIR / f"autoscientist_{completed.id}.json").write_text(
            json.dumps(run_record, indent=2), encoding="utf-8"
        )

        if completed.status == "succeeded" and completed.download_available:
            args.out_archive.parent.mkdir(parents=True, exist_ok=True)
            with client.autoscientist.with_streaming_response.download(completed.id) as resp:
                resp.stream_to_file(str(args.out_archive))
            print(f"[Downloaded Checkpoint] {args.out_archive}")
        elif completed.error:
            print(f"ERROR: AutoScientist failed: {completed.error}")
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
