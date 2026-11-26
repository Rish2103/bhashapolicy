# Responsible AI & Safety: BhashaPolicy

> Project: BhashaPolicy · Owner: Rishabh Shah · Status: Draft v0.1 · Last updated: 2026-11-25
> Related: [Project Brief](../00-overview/PROJECT_BRIEF.md) · [Prompts](PROMPTS.md) · [AI Evals](AI_EVALS.md)

---

## 1. Domain Risk & Intended Use

BhashaPolicy provides **statutory and procedural information**, NOT licensed legal representation or binding legal advice.
- Every Model Card (Hugging Face + Kaggle) and `Blueprint` prompt explicitly states this non-advisory boundary.
- When statutory context is missing or ambiguous, the model is trained to emit `"status": "refused"` rather than fabricating section numbers.

---

## 2. Bias, Language Equity & Hallucination Mitigations

- **Multilingual Parity Auditing:** Indian civic tech often works only in English. We explicitly track per-language scores across `en`, `hi`, `ta`, `bn`, and `mr` (`AI_EVALS.md`) and audit language slices in **Adaption Visualize**.
- **Hallucination Mitigation:** Enabled in Adaption Adaptive Data (`hallucination_mitigation=True`) + strict bracketed citation checking (`[Act Short Name, Section X]`) in `eval/benchmark.py`.
- **Privacy & DPDP Alignment:** Training and evaluation datasets use **only public statutory texts and synthetic citizen scenarios**—zero real citizen PII, Aadhaar numbers, phone numbers, or case filings.
- **Safety Filtering:** Adaption Blueprint enforces safety categories (`harassment`, `hate`, `violence`, `self_harm`, `sexual`).
