"""Reusable inference wrapper for BhashaPolicy (API-06)."""

from __future__ import annotations

from pathlib import Path

from .config import BLUEPRINT_SYSTEM_PROMPT, DEFAULT_BASE_MODEL


class BhashaPolicyAssistant:
    """Loads base + optional PEFT LoRA adapter for grounded multilingual statutory QA."""

    def __init__(
        self,
        model_id: str = DEFAULT_BASE_MODEL,
        adapter_dir: str | Path | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        use_image_text = False
        if adapter_dir is not None:
            import json

            cfg_path = Path(adapter_dir) / "config.json"
            if cfg_path.exists():
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                if any("ConditionalGeneration" in arch for arch in cfg.get("architectures", [])):
                    use_image_text = True
        try:
            if use_image_text:
                from transformers import AutoModelForImageTextToText

                model = AutoModelForImageTextToText.from_pretrained(
                    model_id,
                    torch_dtype=dtype,
                    device_map="auto" if torch.cuda.is_available() else None,
                )
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    torch_dtype=dtype,
                    device_map="auto" if torch.cuda.is_available() else None,
                )
        except ValueError:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                torch_dtype=dtype,
                device_map="auto" if torch.cuda.is_available() else None,
            )
        if adapter_dir is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter_dir))
        model.eval()
        self.model = model

    def answer(
        self,
        question: str,
        language: str = "en",
        statutory_context: str | None = None,
        max_new_tokens: int = 1024,
        enable_thinking: bool = False,
        repetition_penalty: float = 1.05,
        no_repeat_ngram_size: int = 0,
    ) -> str:
        """Generate a grounded, citation-tagged response + JSON summary."""
        import torch

        user_content = question
        if statutory_context:
            user_content = (
                f"<statutory_context>\n{statutory_context}\n</statutory_context>\n\n"
                f"Question ({language}): {question}"
            )
        messages = [
            {"role": "system", "content": BLUEPRINT_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        gen_kwargs: dict = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "repetition_penalty": repetition_penalty,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if no_repeat_ngram_size > 0:
            gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size
        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kwargs)
        gen = out[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(gen, skip_special_tokens=True)
