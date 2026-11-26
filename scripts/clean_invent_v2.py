"""Clean Visualize-identified schema drift and whimsical persona rows from invent_v1.jsonl (0 credits)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bhashapolicy.scoring import detect_data_leakage, extract_json_payload  # noqa: E402

_LANG_MAP = {
    "original": "en",
    "hi-deva-in": "hi",
    "ta-taml-in": "ta",
    "bn-beng-in": "bn",
    "mr-deva-in": "mr",
}

_GROUNDED_ALIASES = {
    "grounded",
    "success",
    "complete",
    "completed",
    "resolved",
    "answered",
    "fulfilled",
    "पूर्ण झाले",
    "வெற்றி",
}

_REFUSED_ALIASES = {
    "refused",
    "refused_partial",
    "refused_partial_advice",
    "out_of_scope",
    "rejected",
}

_OFF_DOMAIN_PATTERNS = re.compile(
    r"(जादुई विधि|magical law|hogwarts|wizardry|arcane magic|dragon law)",
    re.IGNORECASE,
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def canonicalize_row(row: dict) -> tuple[dict | None, str]:
    """Normalize JSON status/language enums and drop malformed or off-domain rows."""
    prompt = str(row.get("enhanced_prompt") or row.get("prompt") or "").strip()
    completion = str(row.get("enhanced_completion") or row.get("completion") or "").strip()
    if not prompt or not completion:
        return None, "empty_text"
    if _OFF_DOMAIN_PATTERNS.search(prompt):
        return None, "off_domain_persona"

    raw_lang_code = str(row.get("target_language_code") or "original").strip().lower()
    canonical_lang = _LANG_MAP.get(raw_lang_code, "en")

    matches = list(_JSON_FENCE_RE.finditer(completion))
    if not matches:
        return None, "missing_json_fence"

    last_match = matches[-1]
    try:
        payload = json.loads(last_match.group(1))
    except json.JSONDecodeError:
        return None, "invalid_json"

    if not isinstance(payload, dict):
        return None, "non_dict_json"

    raw_status = str(payload.get("status", "")).strip().lower()
    if raw_status in _GROUNDED_ALIASES:
        canonical_status = "grounded"
    elif raw_status in _REFUSED_ALIASES:
        canonical_status = "refused"
    else:
        return None, f"unknown_status:{raw_status}"

    citations = payload.get("citations", [])
    if not isinstance(citations, list):
        citations = [str(citations)] if citations else []
    citations = [str(c).strip() for c in citations if str(c).strip()]

    next_steps = payload.get("next_steps", [])
    if not isinstance(next_steps, list):
        next_steps = [str(next_steps)] if next_steps else []
    next_steps = [str(s).strip() for s in next_steps if str(s).strip()]
    if canonical_status == "refused":
        citations = []
        next_steps = []

    normalized_json = {
        "status": canonical_status,
        "language": canonical_lang,
        "citations": citations,
        "next_steps": next_steps,
    }
    prefix = completion[: last_match.start()].rstrip()
    rebuilt_completion = f"{prefix}\n\n```json\n{json.dumps(normalized_json, ensure_ascii=False, indent=2)}\n```"

    parsed, valid = extract_json_payload(rebuilt_completion)
    if not valid or parsed is None:
        return None, "post_repair_validation_failed"

    return {
        "prompt": prompt,
        "completion": rebuilt_completion,
        "language": canonical_lang,
        "expected_status": canonical_status,
    }, "kept"


def clean_dataset(input_path: Path, output_path: Path, eval_dir: Path) -> dict:
    """Clean invent_v1.jsonl into invent_v2_cleaned.jsonl and verify zero eval leakage."""
    rows = [json.loads(l) for l in input_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_rows: list[dict] = []
    for p in sorted(eval_dir.glob("*.jsonl")):
        eval_rows.extend(json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())

    reasons: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    cleaned: list[dict] = []

    for row in rows:
        norm, reason = canonicalize_row(row)
        reasons[reason] += 1
        if norm is not None:
            cleaned.append(norm)
            lang_counts[norm["language"]] += 1
            status_counts[norm["expected_status"]] += 1

    leaked = detect_data_leakage([r["prompt"] for r in cleaned], eval_rows)
    if leaked:
        raise RuntimeError(f"Detected leakage against frozen eval IDs: {leaked}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for item in cleaned:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "input_rows": len(rows),
        "kept_rows": len(cleaned),
        "dropped_reasons": dict(reasons),
        "languages": dict(lang_counts),
        "statuses": dict(status_counts),
        "leakage_count": len(leaked),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Repair Visualize-identified drift in invent_v1.jsonl")
    parser.add_argument("--input", type=Path, default=ROOT_DIR / "data" / "interim" / "invent_v1.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "data" / "interim" / "invent_v2_cleaned.jsonl")
    parser.add_argument("--eval-dir", type=Path, default=ROOT_DIR / "data" / "eval_frozen")
    args = parser.parse_args()

    summary = clean_dataset(args.input, args.output, args.eval_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
