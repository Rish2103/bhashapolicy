# Project Brief: BhashaPolicy

> Project: BhashaPolicy · Owner: Rishabh Shah · Status: Draft v0.1 · Last updated: 2026-11-25
> Related: [Hackathon Plan](HACKATHON_PLAN.md) · [Data Pipeline](../04-ai/DATA_PIPELINE.md) · [Models](../04-ai/MODELS.md) · [AI Evals](../04-ai/AI_EVALS.md)

---

## 1. Identity & One-Liner

- **Name:** **BhashaPolicy** (`bhashapolicy-qwen3.5-4b` / `bhashapolicy-gemma3-4b`)
- **One-Liner:** A specialized `<10B` open-weight multilingual regulatory and civic compliance assistant built on Adaption that grounds answers in official Indian statutory texts with deterministic citations and zero-hallucination refusals across English, Hindi, Tamil, Bengali, and Marathi.
- **Hackathon:** Adaptive Intelligence Challenge by Adaption × HackCulture (Nov 19 – Dec 21, 2026)
- **Participation Mode:** Individual (`rishabh3989@gmail.com`)

---

## 2. Problem & The Secret

### Problem
Monolithic general-purpose LLMs—and especially compact `<10B` models usable on consumer GPUs or edge servers—suffer three critical failures when citizens, MSMEs, or legal-aid volunteers ask regulatory questions in Indian languages:
1. **Section Hallucination:** Models invent plausible-sounding but non-existent section numbers (e.g., citing wrong sections of the DPDP Act 2023 or Consumer Protection Act 2019).
2. **Unsafe Guesswork on Unanswerable Queries:** When a user's question falls outside the provided statutory text or asks for fabricated exemptions, generic models guess instead of refusing cleanly.
3. **Multilingual Degradation:** Accuracy, citation integrity, and structured formatting collapse when moving from English (`en`) to Hindi (`hi`), Tamil (`ta`), Bengali (`bn`), and Marathi (`mr`).

### The Secret (Why Adaption Unlocks This)
Instead of prompting a huge static model or fine-tuning on generic instruction data, we use **Adaption's full adaptive intelligence loop**:
- **Forge** extracts clean, structured instruction data directly from primary statutory PDFs (`per_page` & `per_document`).
- **Invent a Dataset** synthesizes adversarial out-of-scope traps and multi-hop citizen scenarios.
- **Blueprint + Hallucination Mitigation + Reasoning Traces** enforce strict citation brackets (`[Act, Section X]`), structured JSON + plain-language output, and grounded refusal rules.
- **Expand + Localize** scales across `en`, `hi`, `ta`, `bn`, and `mr` while mixing ~30–40% general diversity rows to prevent catastrophic forgetting.
- **Visualize** surfaces weak language/document slices at the row level so we fix errors before **AutoScientist** co-optimizes a `<10B` model (`Qwen/Qwen3.5-4B`) to beat the unadapted base model on a frozen, contamination-free test split.

---

## 3. Target Users

1. **Citizens & Consumers** seeking accurate rights/grievance steps (UPI fraud dispute timelines, DPDP consent rights, RTI filing, e-commerce refunds) in their native language.
2. **MSME Founders & Compliance Analysts** needing compact, self-hostable open-weight models for structured policy checks without sending sensitive queries to costly closed APIs.
3. **Legal-Aid & Civic Tech Builders** embedding an open-weight `<10B` model into voice/WhatsApp/offline civic assistants.

---

## 4. Feature List (MoSCoW)

| ID | Feature | Priority | MVP (Hackathon)? | Notes |
|---|---|---|---|---|
| `F-01` | Primary statutory PDF ingestion & Forge extraction (`per_page` / `per_document`) | Must | Yes | Official public acts/circulars (DPDP 2023, Consumer Protection 2019, RTI 2005, RBI Ombudsman 2021) |
| `F-02` | Synthetic adversarial & edge-case generation via `Invent a Dataset` | Must | Yes | Out-of-scope refusal traps & multi-hop citizen complaints |
| `F-03` | `Blueprint` policy enforcement + `reasoning_traces` + `hallucination_mitigation` | Must | Yes | Mandatory `[Act, Section]` citations, refusal template, JSON+explanation format |
| `F-04` | Multilingual scaling (`Expand` + `Translate` / `Localize` for `en`, `hi`, `ta`, `bn`, `mr`) | Must | Yes | Preserves citation markers across all 5 languages |
| `F-05` | Web-UI `Visualize` diagnostic audit & v2 dataset refinement loop | Must | Yes | Screenshot + row-level error taxonomy fed back into Adaptive Data |
| `F-06` | `AutoScientist` Tiny (`<10B`) model customization & checkpoint export | Must | Yes | `Qwen/Qwen3.5-4B` (LoRA SFT, win-rate optimization, `max_iterations=3`) |
| `F-07` | Contamination-free frozen benchmark harness (`Base` vs `BhashaPolicy`) | Must | Yes | Citation F1, Refusal Accuracy, Schema Validity, Multilingual Parity |
| `F-08` | Open release on **both** Hugging Face & Kaggle with reproducible Model Cards | Must | Yes | Merged/adapter weights, dataset artifacts, eval scripts |
| `F-09` | Credit-safe `estimate=True` dry-run gating across all SDK scripts | Should | Yes | Protects 1,250 credit cap |
| `F-10` | DPO alignment pass or `gemma-3-4b-it` ablation comparison | Could | Stretch | Only if credit budget after SFT allows |

---

## 5. Core Entities

| ID | Entity | Purpose |
|---|---|---|
| `E-01` | `StatutorySourceDoc` | Raw official PDF/text file with act name, year, jurisdiction, SHA-256 hash, and license |
| `E-02` | `AdaptedDatasetVersion` | Adaption dataset ID (`v1`, `v2`), recipe flags, diagnosis score/grade, credit cost, row count |
| `E-03` | `TrainingSample` | `prompt`, `context`, `completion`, `reasoning_trace`, `language`, `sample_type` (`grounded` \| `refusal` \| `multi_hop`), `source_doc_id` |
| `E-04` | `VisualizeInsight` | Plain-language query, chart finding, affected slice, underlying row IDs, and dataset fix applied |
| `E-05` | `AutoScientistRun` | Run ID, base model (`M-01`), hyperparameters, iteration win-rates, loss curves, exported checkpoint path |
| `E-06` | `EvalResult` | Model variant (`base` vs `bhashapolicy`), language slice, citation F1, refusal accuracy, JSON validity, latency |

---

## 6. Logical Pipeline / API Surface

| ID | Interface / Script | Responsibility |
|---|---|---|
| `API-01` | `scripts/00_check_env.py` | Verify `ADAPTION_API_KEY`, SDK version, and live `autoscientist.list_models()` |
| `API-02` | `scripts/01_prepare_data.py` | Upload Forge PDFs / Invent adversarial rows, run `estimate=True`, launch Adaptive Data (`Recipes` + `Blueprint` + `Localize`), download evaluation metrics |
| `API-03` | `scripts/02_run_autoscientist.py` | Fetch `recommend_hyperparams`, enforce row minimums, launch AutoScientist, poll progress, download `best-checkpoint.tgz` |
| `API-04` | `eval/benchmark.py` | Run local/Colab inference and deterministic scoring on `data/eval_frozen/test.jsonl` |
| `API-05` | `scripts/03_release_hf_kaggle.py` | Extract/merge checkpoint, render Hugging Face & Kaggle Model Cards, upload weights & datasets |
| `API-06` | `bhashapolicy.inference` | Clean inference wrapper loading the open-weight adapter/merged model with Blueprint system prompt |

---

## 7. AI Models

| ID | Model ID | Role | Parameters | Min Rows | Notes |
|---|---|---|---|---|---|
| `M-01` | `Qwen/Qwen3.5-4B` | Primary target model | 4B | 1,000 | Supports `lora` & `reasoning_traces`; Tiny AutoScientist (`<10B`) |
| `M-02` | `Qwen/Qwen3.5-9B` | Secondary / comparison model | 9B | 1,000 | Supports `lora` (`sft`, `dpo`); strong `<10B` comparison if budget permits |
| `M-03` | Unadapted `Qwen/Qwen3.5-4B` | Baseline reference | 4B | — | Frozen baseline evaluated on the identical held-out test split |

---

## 8. Tech Stack & Integrations

- **Platform:** Adaption (`adaption>=0.16.0` Python SDK + Web UI for `Visualize` & `Diagnosis`)
- **Core Languages & Runtime:** Python 3.11+, `pydantic>=2.0`, `python-dotenv`, `pytest`
- **Model & Weight Tooling:** `transformers`, `peft`, `safetensors`, `torch`, `accelerate`, `huggingface_hub`, `kaggle`
- **Document Utilities:** `pypdf` / `pymupdf` (for local frozen eval split construction & text verification alongside Adaption Forge)
- **Open Release Targets:** Hugging Face Hub (Model + Dataset repos) & Kaggle Models / Datasets

---

## 9. Non-Goals (Hackathon Scope)

- Building a custom consumer web/mobile app frontend from scratch (judges evaluate the **model, dataset, benchmark gain, Visualize insights, and HF/Kaggle release**).
- Legal advice certification (model includes explicit informational/civic-aid disclaimer in Model Card & Responsible AI doc).
- Exceeding the 1,250 (+ social bonus) credit budget via un-estimated runs (`estimate=True` is mandatory before launches).

---

## 10. Hackathon Constraints & Risks

- **Team & Time:** Solo builder; Nov 25 – Dec 17, 2026 submission lock (Week 1 ends Nov 28; Week 2 ends Dec 5; Week 3 ends Dec 12).
- **Credit Cap:** 1,250 credits total; no top-ups beyond social/weekly bonuses.
- **Top Risks (`R-01`–`R-04`):**
  - `R-01`: Exhausting credits in Week 1 before AutoScientist Run #1/#2 → *Mitigate via strict `estimate=True` gating and budget caps.*
  - `R-02`: Train/eval data contamination → *Mitigate by partitioning statutory sections/QA pairs locally into `data/eval_frozen/` before any Adaption upload.*
  - `R-03`: Forgetting `Visualize` evidence → *Mitigate by making Web UI `Visualize` screenshots a hard gate between `v1` and `v2` datasets.*
  - `R-04`: `datasets.publish` API returning 501 / late HF+Kaggle upload → *Mitigate via `scripts/03_release_hf_kaggle.py` tested early with a dry-run.*
