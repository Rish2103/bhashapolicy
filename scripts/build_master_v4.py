"""Build BhashaPolicy v4 dataset: canonical Act names, concise length control, and <statutory_context> anchors."""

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
from build_master_v3 import synthesize_context_grounded_rows  # noqa: E402

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

_ACT_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:The\s+)?Digital Personal Data Protection Act,?\s*2023\b", re.IGNORECASE), "DPDP Act 2023"),
    (re.compile(r"\bDPDP Act,?\s*2023\b", re.IGNORECASE), "DPDP Act 2023"),
    (re.compile(r"\b(?:The\s+)?Consumer Protection Act,?\s*2019\b", re.IGNORECASE), "Consumer Protection Act 2019"),
    (re.compile(r"\bCPA,?\s*2019\b", re.IGNORECASE), "Consumer Protection Act 2019"),
    (re.compile(r"\b(?:The\s+)?Reserve Bank\s*[-–]\s*Integrated Ombudsman Scheme,?\s*2021\b", re.IGNORECASE), "RBI Integrated Ombudsman Scheme 2021"),
    (re.compile(r"\bRBI Integrated Ombudsman Scheme,?\s*2021\b", re.IGNORECASE), "RBI Integrated Ombudsman Scheme 2021"),
    (re.compile(r"\bRB-IOS,?\s*2021\b", re.IGNORECASE), "RBI Integrated Ombudsman Scheme 2021"),
    (re.compile(r"\b(?:The\s+)?Right to Information Act,?\s*2005\b", re.IGNORECASE), "RTI Act 2005"),
    (re.compile(r"\bRTI Act,?\s*2005\b", re.IGNORECASE), "RTI Act 2005"),
]


def canonicalize_act_names(text: str) -> str:
    """Normalize verbose or abbreviated Indian Act names to canonical short forms."""
    out = text
    for pattern, repl in _ACT_REPLACEMENTS:
        out = pattern.sub(repl, out)
    return out


def condense_prose(prose: str, max_chars: int = 1350) -> str:
    """Condense long prose at paragraph boundaries while retaining cited paragraphs."""
    clean = prose.strip()
    if len(clean) <= max_chars:
        return clean
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", clean) if p.strip()]
    if len(paragraphs) <= 1:
        # Cut cleanly at last sentence boundary under max_chars.
        clipped = clean[:max_chars]
        last_dot = max(clipped.rfind("."), clipped.rfind("।"), clipped.rfind("\n"))
        return clipped[: last_dot + 1].strip() if last_dot > 200 else clipped.strip()

    # Keep first paragraph, any paragraph containing bracketed citations, and fill up to max_chars.
    selected: list[str] = [paragraphs[0]]
    total = len(paragraphs[0])
    for para in paragraphs[1:]:
        has_cite = "[" in para and "]" in para
        if total + len(para) + 2 <= max_chars or (has_cite and total < max_chars + 250):
            selected.append(para)
            total += len(para) + 2
    return "\n\n".join(selected)


def transform_row_v4(row: dict, max_prose_chars: int = 1350) -> dict | None:
    """Canonicalize citations, strip brackets inside JSON citations, and condense prose."""
    prompt = str(row["prompt"]).strip()
    completion = str(row["completion"]).strip()
    matches = list(_JSON_FENCE_RE.finditer(completion))
    if not matches:
        return None
    last_match = matches[-1]
    try:
        payload = json.loads(last_match.group(1))
    except json.JSONDecodeError:
        return None

    prose = canonicalize_act_names(completion[: last_match.start()].strip())
    prose = condense_prose(prose, max_chars=max_prose_chars)

    status = str(payload.get("status", "")).strip()
    if status not in {"grounded", "refused"}:
        return None

    raw_cites = payload.get("citations", [])
    clean_cites: list[str] = []
    if status == "grounded" and isinstance(raw_cites, list):
        for c in raw_cites:
            c_norm = canonicalize_act_names(str(c).strip().strip("[]").strip())
            if c_norm and c_norm not in clean_cites:
                clean_cites.append(c_norm)

    raw_steps = payload.get("next_steps", [])
    clean_steps = (
        [str(s).strip() for s in raw_steps[:3] if str(s).strip()]
        if status == "grounded" and isinstance(raw_steps, list)
        else []
    )

    rebuilt_json = {
        "status": status,
        "language": str(row["language"]).strip(),
        "citations": clean_cites,
        "next_steps": clean_steps,
    }
    rebuilt_completion = f"{prose}\n\n```json\n{json.dumps(rebuilt_json, ensure_ascii=False, indent=2)}\n```"
    parsed, ok = extract_json_payload(rebuilt_completion)
    if not ok or parsed is None:
        return None

    return {
        "prompt": prompt,
        "completion": rebuilt_completion,
        "language": rebuilt_json["language"],
        "expected_status": status,
        "source": str(row.get("source", "v3")),
    }


def build_v4_dataset(
    v3_path: Path,
    out_path: Path,
    eval_dir: Path,
    max_prose_chars: int = 1350,
) -> dict:
    """Transform v3 rows into concise, citation-standardized v4 training set."""
    rows = [json.loads(l) for l in v3_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_rows: list[dict] = []
    for p in sorted(eval_dir.glob("*.jsonl")):
        eval_rows.extend(json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())

    # Duplicate the high-signal <statutory_context> anchors across 2x weight? Keep clean deduplicated + check.
    langs: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    v4_rows: list[dict] = []
    char_lens: list[int] = []

    for r in rows:
        item = transform_row_v4(r, max_prose_chars=max_prose_chars)
        if item is None:
            continue
        v4_rows.append(item)
        langs[item["language"]] += 1
        statuses[item["expected_status"]] += 1
        char_lens.append(len(item["completion"]))

    leaked = detect_data_leakage([r["prompt"] for r in v4_rows], eval_rows)
    if leaked:
        raise RuntimeError(f"Detected leakage against frozen eval IDs: {leaked}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for item in v4_rows:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "total_rows": len(v4_rows),
        "avg_completion_chars": round(sum(char_lens) / len(char_lens), 1) if char_lens else 0,
        "max_completion_chars": max(char_lens) if char_lens else 0,
        "languages": dict(langs),
        "statuses": dict(statuses),
        "leakage_count": len(leaked),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build concise, citation-canonicalized BhashaPolicy v4 dataset")
    parser.add_argument("--input", type=Path, default=ROOT_DIR / "data" / "interim" / "bhashapolicy_v3_master.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "data" / "interim" / "bhashapolicy_v4_master.jsonl")
    parser.add_argument("--eval-dir", type=Path, default=ROOT_DIR / "data" / "eval_frozen")
    parser.add_argument("--max-prose-chars", type=int, default=1350)
    args = parser.parse_args()

    summary = build_v4_dataset(args.input, args.output, args.eval_dir, max_prose_chars=args.max_prose_chars)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
