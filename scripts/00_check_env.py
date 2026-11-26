"""Verify Adaption SDK, API key connectivity, supported models, and existing datasets (API-01)."""

from __future__ import annotations

import argparse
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

from bhashapolicy.config import DEFAULT_BASE_MODEL, FALLBACK_BASE_MODEL  # noqa: E402


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Verify Adaption SDK and environment readiness")
    parser.add_argument("--list-all-models", action="store_true", help="Print all AutoScientist models")
    args = parser.parse_args()

    api_key = os.getenv("ADAPTION_API_KEY", "").strip()
    if not api_key or api_key == "pt_live_your_key_here":
        print("ERROR: ADAPTION_API_KEY is missing or still set to the placeholder in .env.")
        print("Generate one at: https://adaptionlabs.ai/app/settings -> API keys")
        return 1

    try:
        import adaption
        from adaption import Adaption
    except ImportError:
        print("ERROR: 'adaption' package not installed. Run: python -m pip install -r requirements.txt")
        return 1

    print(f"adaption SDK version: {getattr(adaption, '__version__', 'unknown')}")

    with Adaption(api_key=api_key) as client:
        models_resp = client.autoscientist.list_models()
        models = getattr(models_resp, "models", [])
        print(f"AutoScientist available models: {len(models)}")

        targets = {DEFAULT_BASE_MODEL, FALLBACK_BASE_MODEL}
        for model in models:
            if args.list_all_models or model.id in targets:
                print(
                    f"  - {model.id} | size={model.model_size} | "
                    f"reasoning={model.train_with_reasoning} | methods={model.methods} | "
                    f"types={model.training_types}"
                )

        ds_page = client.datasets.list(limit=5)
        existing = getattr(ds_page, "datasets", [])
        print(f"Recent Adaption datasets ({len(existing)} shown):")
        for ds in existing:
            print(f"  - {ds.dataset_id} | name={ds.name} | status={ds.status} | rows={ds.row_count}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
