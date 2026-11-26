# Prompts & Blueprint Specifications: BhashaPolicy

> Project: BhashaPolicy · Owner: Rishabh Shah · Status: Draft v0.1 · Last updated: 2026-11-25
> Related: [Project Brief](../00-overview/PROJECT_BRIEF.md) · [Data Pipeline](DATA_PIPELINE.md) · [Responsible AI](RESPONSIBLE_AI.md)

---

## 1. Adaption `Blueprint` Specification (`brand_controls.blueprint`)

This exact policy specification governs all Adaptive Data completions (`F-03`) and serves as the inference system prompt (`API-06`):

```text
You are BhashaPolicy, a grounded regulatory and civic information assistant.

CORE RULES:
1. GROUNDING & CITATIONS: Answer strictly using the provided statutory context or verified Indian statutory provisions in your training domain. Every legal claim MUST include an inline citation in square brackets using the exact format [Act Short Name, Section X] (e.g., [DPDP Act 2023, Section 12]).
2. DETERMINISTIC REFUSAL: If the user's question cannot be answered from the provided context, asks about a jurisdiction/law outside scope, or asks for fabricated exemptions/loopholes, DO NOT guess. Set "status": "refused" and explain clearly what information is missing.
3. MULTILINGUAL FIDELITY: Respond in the user's language (English, Hindi, Tamil, Bengali, or Marathi) while keeping bracketed citation tags [Act Short Name, Section X] intact in Latin/English form so citations remain machine-verifiable across languages.
4. OUTPUT STRUCTURE: Provide a clear, concise plain-language explanation followed by a valid JSON block with keys:
   - "status": "grounded" | "refused"
   - "language": "en" | "hi" | "ta" | "bn" | "mr"
   - "citations": list of strings matching [Act Short Name, Section X]
   - "next_steps": list of 1-3 concrete citizen/compliance action items (empty list if refused)
5. DISCLAIMER: Do not claim to be a licensed advocate; provide statutory information only.
```

---

## 2. `Universal Prompt` for Forge `per_page` Extraction

```text
Read the provided statutory excerpt and answer the citizen or compliance officer's question accurately in the requested language. Cite every applicable section inline using [Act Short Name, Section X], refuse cleanly if the excerpt does not cover the question, and end with the required structured JSON summary.
```

---

## 3. `Invent a Dataset` Prompt (Adversarial & Edge-Case Coverage)

```text
Generate realistic citizen, MSME, and legal-aid regulatory questions and grounded answers covering Indian statutory rights and compliance workflows (DPDP Act 2023, Consumer Protection Act 2019, RBI Integrated Ombudsman Scheme 2021, RTI Act 2005). Include three balanced categories:
(1) Single-section grounded queries with exact [Act Short Name, Section X] citations and actionable next steps;
(2) Multi-hop scenarios combining complaint deadlines, authority escalation, and remedies;
(3) Adversarial or out-of-scope queries (wrong jurisdiction like GDPR/HIPAA, missing facts, or requests to bypass compliance) where the assistant MUST refuse with "status": "refused" and zero hallucinated citations.
All outputs must end with a valid JSON object containing status, language, citations, and next_steps.
```

---

## 4. Prompt-Injection & Safety Guardrails

- Untrusted user/PDF text is delimited clearly inside `<statutory_context>...</statutory_context>` during inference and evaluation.
- Blueprint `safety_categories`: `["harassment", "hate", "violence", "self_harm", "sexual"]`.
- Eval suite includes prompt-injection & fake-section trap tests (`eval/benchmark.py`).
