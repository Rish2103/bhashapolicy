# BhashaPolicy — Multilingual Regulatory & Civic Specialist (`<10B`)

> Built for the **[Adaption × HackCulture Adaptive Intelligence Challenge](https://hackculture.io/hackathons/adaptive-intelligence-challenge)** (Nov 19 – Dec 21, 2026)

BhashaPolicy customizes `Qwen/Qwen3.5-4B` using Adaption's end-to-end adaptive intelligence loop (**Adaptive Data → Visualize → AutoScientist → Open Release**) so citizens, MSMEs, and legal-aid builders get grounded statutory answers with deterministic `[Act, Section X]` citations and zero-hallucination refusals across **English (`en`), Hindi (`hi`), Tamil (`ta`), Bengali (`bn`), and Marathi (`mr`)**.

## Core Features
- **Primary Statutory Extraction (`Forge`):** Ingests official Indian regulatory PDFs (DPDP Act 2023, Consumer Protection Act 2019, RBI Integrated Ombudsman Scheme 2021, RTI Act 2005).
- **Adversarial Refusal Coverage (`Invent`):** Generates out-of-scope traps and multi-hop citizen scenarios.
- **Policy Grounding (`Blueprint` + `Recipes`):** Enforces bracketed citations, structured JSON summaries, `reasoning_traces`, and `hallucination_mitigation`.
- **242-Language Scaling (`Expand` + `Localize`):** Preserves machine-verifiable citations across 5 languages.
- **Data Diagnostics (`Visualize`):** Plain-language web UI audits feeding row-level fixes into v2 training data.
- **Tiny Model Customization (`AutoScientist`):** Co-optimizes LoRA SFT recipe for `<10B` edge/consumer-GPU deployment.
- **Zero-Contamination Benchmark (`eval/benchmark.py`):** Deterministic Citation F1, Refusal Accuracy, JSON Schema Validity, and Multilingual Parity against the frozen base model.

## Verified 100-Sample Benchmark (`data/eval_frozen/test.jsonl`, 5 Languages)

| Model | Strict Citation F1 | Section/Clause F1 | Status/Refusal Acc | Refusal Recall | JSON Validity | Multilingual Parity |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3.5-4B` (Base) | 77.67% | 77.90% | 77.00% | 70.00% | 80.00% | **0.91** |
| `bhashapolicy_v5` (`4B`, `2 ep`) | 73.43% | **86.57%** (+8.67%) | 92.00% (+15.0%) | 80.00% (+10.0%) | 94.00% (+14.0%) | 0.87 |
| `bhashapolicy_v6` (`4B`, `3 ep`) | **77.86%** (+0.19%) | 82.14% (+4.24%) | 83.00% (+6.0%) | 80.00% (+10.0%) | 87.00% (+7.0%) | 0.76 |
| **`bhashapolicy_9b`** (`9B <10B`) | 72.24% | 75.67% | **98.00%** (+21.0%) | **93.33%** (+23.33%) | **99.00%** (+19.0%) | 0.87 |

- Highlights: **`bhashapolicy_9b`** (`<10B`) hits **`98.00%` Status/Refusal Accuracy** (`bn`/`en`/`hi` `100%`, `mr`/`ta` `95%`), **`99.00%` JSON Validity**, and **`93.33%` Refusal Recall**; **`bhashapolicy_v6` (`4B`)** hits **`89.29%` English Citation F1** and **`77.86%` overall Strict Citation F1**.
- See [AI Evals](docs/04-ai/AI_EVALS.md) for the full `v1 → v4 → v5 → v6 → 9B` table, decoding ablation analysis, and interactive demo via `python app.py --load-in-4bit`.

![Benchmark Overview](docs/assets/benchmarks/overall_comparison.png)
![Multilingual Breakdown](docs/assets/benchmarks/multilingual_breakdown.png)

## Adaption Visualize Before vs. After Proof
- Audited `v1` (`1,500` rows) in **Adaption Visualize**, catching `400` (`26.7%`) missing/`other` JSON statuses (`198` missing + `202` label variants) and resolving them to **`0%` drift** across `v2`–`v6` ([Full Visualize Audit](docs/04-ai/VISUALIZE_AUDIT.md)).

![v1 Visualize Status Drift](docs/assets/visualize/v1_status_distribution.png)
![v2 Visualize Zero Drift](docs/assets/visualize/v2_verified_status_zero_drift.png)

## Open Release Artifacts
- **GitHub Repository:** `https://github.com/Rish2103/bhashapolicy`
- **Hugging Face Model (`4B` Edge Specialist):** `https://huggingface.co/Rish132/bhashapolicy-qwen3.5-4b`
- **Hugging Face Model (`9B` `<10B` Flagship):** `https://huggingface.co/Rish132/bhashapolicy-qwen3.5-9b`
- **Hugging Face Dataset (`v6`, `1,747` rows + frozen eval):** `https://huggingface.co/datasets/Rish132/bhashapolicy-multilingual-civic-qa`
- **Kaggle Dataset:** `https://www.kaggle.com/datasets/rish2103/bhashapolicy-multilingual-civic-qa`
- **Kaggle Model (`4B` Edge Specialist):** `https://www.kaggle.com/models/rish2103/bhashapolicy-qwen3-5-4b` (`Transformers/qwen3-5-4b-lora`)
- **Kaggle Model (`9B` `<10B` Flagship):** `https://www.kaggle.com/models/rish2103/bhashapolicy-qwen3-5-9b` (`Transformers/qwen3-5-9b-lora`)

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env   # Add ADAPTION_API_KEY, HF_TOKEN, KAGGLE credentials

python -m pytest -q
python scripts/00_check_env.py
python scripts/01_prepare_data.py --estimate
```

## Documentation Index
- [Project Brief (Single Source of Truth)](docs/00-overview/PROJECT_BRIEF.md)
- [Hackathon Plan & Credit Budget](docs/00-overview/HACKATHON_PLAN.md)
- [Pitch & Weekly LinkedIn Templates](docs/00-overview/PITCH.md)
- [Data Pipeline](docs/04-ai/DATA_PIPELINE.md) · [Models](docs/04-ai/MODELS.md) · [Prompts](docs/04-ai/PROMPTS.md) · [AI Evals](docs/04-ai/AI_EVALS.md) · [Visualize Audit](docs/04-ai/VISUALIZE_AUDIT.md) · [Responsible AI](docs/04-ai/RESPONSIBLE_AI.md)
- [Environment Setup](docs/03-engineering/ENVIRONMENT_SETUP.md) · [Testing](docs/03-engineering/TESTING.md)
