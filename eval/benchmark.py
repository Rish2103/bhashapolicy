"""Benchmark harness comparing Base vs. BhashaPolicy on frozen multilingual test cases."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running directly as `python eval/benchmark.py` without editable install.
ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bhashapolicy.config import BLUEPRINT_SYSTEM_PROMPT  # noqa: E402
from bhashapolicy.scoring import aggregate_scores, score_sample  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    """Load non-empty JSONL lines from disk."""
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def generate_predictions_hf(
    gold_rows: list[dict],
    model_id: str,
    adapter_dir: Path | None,
    max_new_tokens: int = 1024,
    load_in_4bit: bool = False,
    enable_thinking: bool = False,
    repetition_penalty: float = 1.05,
    no_repeat_ngram_size: int = 0,
    single_gpu: bool = False,
) -> dict[str, str]:
    """Run deterministic local/Colab inference via Transformers (+ optional PEFT adapter)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    dev_map = {"": 0} if (single_gpu and torch.cuda.is_available()) else ("auto" if torch.cuda.is_available() else None)
    model_kwargs: dict = {
        "torch_dtype": dtype,
        "device_map": dev_map,
    }
    if load_in_4bit and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
            llm_int8_enable_fp32_cpu_offload=True,
        )

    try:
        use_image_text = False
        if adapter_dir is not None and (adapter_dir / "config.json").exists():
            cfg = json.loads((adapter_dir / "config.json").read_text(encoding="utf-8"))
            if any("ConditionalGeneration" in arch for arch in cfg.get("architectures", [])):
                use_image_text = True
        if use_image_text:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    except ValueError:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs)

    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    preds: dict[str, str] = {}
    total = len(gold_rows)
    for idx, row in enumerate(gold_rows, start=1):
        user_msg = row["prompt"]
        if row.get("context"):
            user_msg = f"<statutory_context>\n{row['context']}\n</statutory_context>\n\nQuestion ({row['language']}): {row['prompt']}"
        messages = [
            {"role": "system", "content": BLUEPRINT_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        try:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        gen_kwargs: dict = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "repetition_penalty": repetition_penalty,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if no_repeat_ngram_size > 0:
            gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size
        with torch.no_grad():
            out_ids = model.generate(**inputs, **gen_kwargs)
        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        preds[str(row["id"])] = tokenizer.decode(gen_ids, skip_special_tokens=True)
        if idx % 10 == 0 or idx == total:
            print(f"[Eval Progress] {idx}/{total} completed", flush=True)
    return preds


def evaluate_predictions(gold_rows: list[dict], pred_map: dict[str, str]) -> dict:
    """Score a `{sample_id: response_text}` mapping against frozen gold samples."""
    scored = [score_sample(row, pred_map.get(str(row["id"]), "")) for row in gold_rows]
    return aggregate_scores(scored)


def format_markdown_report(results: dict[str, dict]) -> str:
    """Format multi-model benchmark results as a GitHub-flavored Markdown report."""
    lines = [
        "# BhashaPolicy Benchmark Report",
        "",
        "| Model | Samples | Grounded Citation F1 | Status/Refusal Acc | Refusal Recall | JSON Validity | Multilingual Parity |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in results.items():
        lines.append(
            f"| {name} | {metrics['total_samples']} | "
            f"{metrics['grounded_citation_f1']:.2%} | "
            f"{metrics['status_accuracy']:.2%} | "
            f"{metrics['refusal_recall']:.2%} | "
            f"{metrics['json_validity_rate']:.2%} | "
            f"{metrics['multilingual_parity']:.2f} |"
        )

    lines.extend(["", "## Per-Language Breakdown", ""])
    for name, metrics in results.items():
        lines.append(f"### {name}")
        lines.append("| Language | Count | Citation F1 | Status Acc | JSON Validity |")
        lines.append("|---|---:|---:|---:|---:|")
        for lang, lang_m in metrics["per_language"].items():
            lines.append(
                f"| `{lang}` | {lang_m['count']} | "
                f"{lang_m['citation_f1']:.2%} | "
                f"{lang_m['status_accuracy']:.2%} | "
                f"{lang_m['json_validity_rate']:.2%} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="BhashaPolicy deterministic benchmark runner")
    parser.add_argument("--gold", type=Path, required=True, help="Path to frozen gold JSONL")
    parser.add_argument(
        "--preds",
        nargs="*",
        default=[],
        help="Offline prediction files as label=path.jsonl (e.g., base=artifacts/base.jsonl)",
    )
    parser.add_argument("--model-id", type=str, default=None, help="Optional HF model ID for live eval")
    parser.add_argument("--adapter-dir", type=Path, default=None, help="Optional PEFT adapter directory")
    parser.add_argument("--load-in-4bit", action="store_true", help="Use NF4 4-bit quantization for 8GB GPUs")
    parser.add_argument("--single-gpu", action="store_true", help="Pin all layers to cuda:0 without CPU offload")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0)
    parser.add_argument("--label", type=str, default="bhashapolicy", help="Label for live model eval")
    parser.add_argument("--save-preds", type=Path, default=None, help="Optional path to save live predictions JSONL")
    parser.add_argument("--out-json", type=Path, default=None, help="Write aggregate metrics JSON")
    parser.add_argument("--out-md", type=Path, default=None, help="Write Markdown report")
    args = parser.parse_args()

    gold_rows = load_jsonl(args.gold)
    results: dict[str, dict] = {}

    for item in args.preds:
        if "=" not in item:
            raise ValueError(f"Expected label=path.jsonl format, got: {item}")
        label, path_str = item.split("=", 1)
        pred_rows = load_jsonl(Path(path_str))
        pred_map = {str(r["id"]): str(r["response"]) for r in pred_rows}
        results[label] = evaluate_predictions(gold_rows, pred_map)

    if args.model_id:
        pred_map = generate_predictions_hf(
            gold_rows,
            args.model_id,
            args.adapter_dir,
            max_new_tokens=args.max_new_tokens,
            load_in_4bit=args.load_in_4bit,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            single_gpu=args.single_gpu,
        )
        if args.save_preds:
            args.save_preds.parent.mkdir(parents=True, exist_ok=True)
            with args.save_preds.open("w", encoding="utf-8") as handle:
                for sample_id, response in pred_map.items():
                    handle.write(json.dumps({"id": sample_id, "response": response}, ensure_ascii=False) + "\n")
        results[args.label] = evaluate_predictions(gold_rows, pred_map)

    if not results:
        raise ValueError("Provide at least one --preds label=path.jsonl or --model-id.")

    report_md = format_markdown_report(results)
    print(report_md)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(report_md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
