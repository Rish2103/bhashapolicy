"""Merge Visualize-cleaned Invent rows and pure Forge PDF-grounded rows into bhashapolicy_v2_master.jsonl."""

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
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def normalize_forge_row(row: dict) -> tuple[dict | None, str]:
    """Keep only pure Forge PDF/similar rows (dropping unrelated pool noise) and canonicalize JSON."""
    src = row.get("expand_row_source")
    if src not in (None, "similar"):
        return None, f"filtered_pool:{src}"

    prompt = str(row.get("enhanced_prompt") or "").strip()
    completion = str(row.get("enhanced_completion") or "").strip()
    if not prompt or not completion:
        return None, "empty_text"

    parsed, valid = extract_json_payload(completion)
    if not valid or parsed is None:
        return None, "invalid_schema"

    raw_lang = str(row.get("target_language_code") or "original").strip().lower()
    canonical_lang = _LANG_MAP.get(raw_lang, parsed.language)

    matches = list(_JSON_FENCE_RE.finditer(completion))
    if not matches:
        return None, "missing_json_fence"

    last_match = matches[-1]
    canonical_json = {
        "status": parsed.status,
        "language": canonical_lang,
        "citations": parsed.citations if parsed.status == "grounded" else [],
        "next_steps": parsed.next_steps if parsed.status == "grounded" else [],
    }
    prefix = completion[: last_match.start()].rstrip()
    rebuilt = f"{prefix}\n\n```json\n{json.dumps(canonical_json, ensure_ascii=False, indent=2)}\n```"

    reasoning = str(row.get("reasoning_trace") or "").strip()
    item = {
        "prompt": prompt,
        "completion": rebuilt,
        "language": canonical_lang,
        "expected_status": parsed.status,
        "source": f"forge_{src or 'pdf'}",
    }
    if reasoning:
        item["reasoning_trace"] = reasoning
    return item, "kept"


def build_master_dataset(
    invent_clean_path: Path,
    forge_path: Path,
    out_path: Path,
    eval_dir: Path,
) -> dict:
    """Combine cleaned Invent v2 + filtered Forge PDF rows and verify zero eval leakage."""
    invent_rows = [json.loads(l) for l in invent_clean_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    forge_rows = [json.loads(l) for l in forge_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    eval_rows: list[dict] = []
    for p in sorted(eval_dir.glob("*.jsonl")):
        eval_rows.extend(json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())

    reasons: Counter[str] = Counter()
    langs: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    seen_prompts: set[str] = set()
    master: list[dict] = []

    for r in invent_rows:
        norm_p = re.sub(r"\s+", " ", r["prompt"].strip().lower())
        if norm_p in seen_prompts:
            reasons["duplicate_prompt"] += 1
            continue
        seen_prompts.add(norm_p)
        item = {
            "prompt": r["prompt"],
            "completion": r["completion"],
            "language": r["language"],
            "expected_status": r["expected_status"],
            "source": "invent_v2_clean",
        }
        master.append(item)
        reasons["kept_invent"] += 1
        langs[item["language"]] += 1
        statuses[item["expected_status"]] += 1
        sources[item["source"]] += 1

    for r in forge_rows:
        item, reason = normalize_forge_row(r)
        if item is None:
            reasons[reason] += 1
            continue
        norm_p = re.sub(r"\s+", " ", item["prompt"].strip().lower())
        if norm_p in seen_prompts:
            reasons["duplicate_prompt"] += 1
            continue
        seen_prompts.add(norm_p)
        master.append(item)
        reasons["kept_forge"] += 1
        langs[item["language"]] += 1
        statuses[item["expected_status"]] += 1
        sources[item["source"]] += 1

    leaked = detect_data_leakage([m["prompt"] for m in master], eval_rows)
    if leaked:
        raise RuntimeError(f"Detected leakage against frozen eval IDs: {leaked}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for item in master:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "total_rows": len(master),
        "sources": dict(sources),
        "languages": dict(langs),
        "statuses": dict(statuses),
        "reasons": dict(reasons),
        "leakage_count": len(leaked),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build BhashaPolicy v2 master dataset")
    parser.add_argument("--invent", type=Path, default=ROOT_DIR / "data" / "interim" / "invent_v2_cleaned.jsonl")
    parser.add_argument("--forge", type=Path, default=ROOT_DIR / "data" / "interim" / "forge_dcd3e2b4.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "data" / "interim" / "bhashapolicy_v2_master.jsonl")
    parser.add_argument("--eval-dir", type=Path, default=ROOT_DIR / "data" / "eval_frozen")
    args = parser.parse_args()

    summary = build_master_dataset(args.invent, args.forge, args.output, args.eval_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
