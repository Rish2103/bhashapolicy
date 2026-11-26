"""Interactive CLI & optional Gradio Web Demo for BhashaPolicy (multilingual civic regulatory QA)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bhashapolicy.config import DEFAULT_BASE_MODEL, TARGET_LANGUAGES  # noqa: E402
from bhashapolicy.scoring import extract_json_payload  # noqa: E402


def load_assistant(
    model_id: str,
    adapter_dir: str | None,
    load_in_4bit: bool = False,
):
    """Load BhashaPolicyAssistant (supports local bundle or Hugging Face Hub adapter)."""
    import json
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    from bhashapolicy.inference import BhashaPolicyAssistant

    if not load_in_4bit:
        return BhashaPolicyAssistant(model_id=model_id, adapter_dir=adapter_dir)

    assistant = BhashaPolicyAssistant.__new__(BhashaPolicyAssistant)
    assistant.tokenizer = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    from transformers import BitsAndBytesConfig

    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_quant_type="nf4",
        llm_int8_enable_fp32_cpu_offload=True,
    )
    use_vl = False
    if adapter_dir and (Path(adapter_dir) / "config.json").exists():
        cfg = json.loads((Path(adapter_dir) / "config.json").read_text(encoding="utf-8"))
        use_vl = any("ConditionalGeneration" in a for a in cfg.get("architectures", []))
    cls = AutoModelForImageTextToText if use_vl else AutoModelForCausalLM
    try:
        model = cls.from_pretrained(model_id, torch_dtype=dtype, device_map="auto", quantization_config=qcfg)
    except ValueError:
        model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype, device_map="auto", quantization_config=qcfg)
    if adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    assistant.model = model
    return assistant


def launch_gradio_ui(assistant) -> None:
    """Launch an interactive Gradio civic-aid UI when gradio is installed."""
    import gradio as gr

    def _ask(question: str, language: str, context: str) -> tuple[str, str]:
        resp = assistant.answer(question, language=language, statutory_context=context or None)
        parsed, valid = extract_json_payload(resp)
        meta = parsed.model_dump_json(indent=2) if (valid and parsed) else "Invalid/missing JSON block"
        return resp, meta

    demo = gr.Interface(
        fn=_ask,
        inputs=[
            gr.Textbox(label="Civic / Regulatory Question", lines=3, placeholder="Ask about DPDP Act 2023, RTI Act 2005, Consumer Protection Act 2019, or RBI Ombudsman 2021..."),
            gr.Dropdown(choices=list(TARGET_LANGUAGES), value="en", label="Response Language"),
            gr.Textbox(label="Optional Statutory Excerpt (<statutory_context>)", lines=4),
        ],
        outputs=[
            gr.Textbox(label="BhashaPolicy Response", lines=12),
            gr.Code(label="Validated JSON Payload", language="json"),
        ],
        title="BhashaPolicy — Multilingual Indian Regulatory & Civic Assistant (<10B)",
        description="Educational/civic-aid statutory information grounded via Adaption Adaptive Data + AutoScientist. Not formal legal advice.",
        examples=[
            ["How many days does a PIO have to reply under the RTI Act 2005 if life or liberty is at risk?", "en", "Section 7(1) mandates 30 days normally and 48 hours for life or liberty."],
            ["डेटा प्रिंसिपल बच्चों के व्यक्तिगत डेटा के प्रसंस्करण से पहले क्या सुरक्षा है?", "hi", "DPDP Act 2023 Section 9(1) requires verifiable parental consent before processing children's data."],
            ["What is the administrative fine cap under EU GDPR Article 83(5)?", "en", "Provided Indian statutory context covers DPDP Act 2023 only."],
        ],
    )
    demo.launch(share=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Interactive BhashaPolicy CLI / Gradio Demo")
    parser.add_argument("--model-id", type=str, default=os.getenv("ADAPTION_BASE_MODEL", DEFAULT_BASE_MODEL))
    parser.add_argument("--adapter-dir", type=str, default="artifacts/release_bundle")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--question", type=str, default=None)
    parser.add_argument("--language", choices=list(TARGET_LANGUAGES), default="en")
    parser.add_argument("--context", type=str, default=None)
    parser.add_argument("--ui", action="store_true", help="Launch Gradio web UI")
    args = parser.parse_args()

    assistant = load_assistant(args.model_id, args.adapter_dir, load_in_4bit=args.load_in_4bit)
    if args.ui:
        launch_gradio_ui(assistant)
        return 0
    if args.question:
        print(assistant.answer(args.question, language=args.language, statutory_context=args.context))
        return 0

    print("BhashaPolicy Interactive CLI (type 'quit' to exit)")
    while True:
        q = input(f"\nQuestion [{args.language}]: ").strip()
        if not q or q.lower() in {"quit", "exit"}:
            break
        print("\n" + assistant.answer(q, language=args.language, statutory_context=args.context))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
