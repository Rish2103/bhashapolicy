# Repository Map: BhashaPolicy

> Project: BhashaPolicy · Owner: Rishabh Shah · Status: Complete (v5 Released on HF/Kaggle Dataset; v6 4B/9B Ablation Active) · Last updated: 2026-11-25

---

## 1. Directory Tree

```text
d:\Adaption Hackathon/
├── .env.example                    # Template for ADAPTION_API_KEY, HF_TOKEN, KAGGLE credentials
├── .gitignore                      # Ignores .env, venv, checkpoints, and large artifacts
├── AGENTS.md                       # AI agent entry rule pointing to CLAUDE.md & PROJECT_BRIEF.md
├── CLAUDE.md                       # Agent conventions, commands, and credit/leakage guardrails
├── MAP.md                          # This navigation index
├── README.md                       # Project overview, benchmark tables, charts & quick start
├── app.py                          # Interactive CLI + optional Gradio civic-aid demo
├── requirements.txt                # Python dependencies (adaption>=0.16.0, HF, Kaggle, PyTorch, matplotlib, pytest)
├── data/
│   ├── eval_frozen/
│   │   ├── sample_test.jsonl       # 15-item 5-language starter frozen eval set (zero leakage)
│   │   └── test.jsonl              # 100-item stratified frozen eval set (20/lang x 5 langs)
│   └── raw/
│       └── README.md               # Instructions for official public Indian statutory PDFs
├── notebooks/
│   └── benchmark_and_demo.ipynb    # Reproducible Kaggle/Colab T4 evaluation & demo notebook
├── docs/
│   ├── 00-overview/
│   │   ├── PROJECT_BRIEF.md        # Single source of truth (F-xx, E-xx, API-xx, M-xx, R-xx)
│   │   ├── HACKATHON_PLAN.md       # Week 1-3 roadmap, Dec 10-17 submission plan, credit budget
│   │   └── PITCH.md                # 30s pitch, HackCulture submission template, LinkedIn post drafts
│   ├── 03-engineering/
│   │   ├── ENVIRONMENT_SETUP.md    # Windows PowerShell setup & GPU/Colab notes
│   │   └── TESTING.md              # Unit test, compile, dry-run & leakage verification gates
│   ├── 04-ai/
│   │   ├── DATA_PIPELINE.md        # Forge + Invent + Recipes + Blueprint + Localize + Visualize loop
│   │   ├── MODELS.md               # Qwen/Qwen3.5-4B & Qwen/Qwen3.5-9B (<10B) AutoScientist configs
│   │   ├── PROMPTS.md              # Exact Blueprint, Universal Forge, and Invent prompts
│   │   ├── AI_EVALS.md             # Citation F1, Refusal Accuracy, JSON Validity, Multilingual Parity
│   │   ├── VISUALIZE_AUDIT.md      # Visualize queries, Measure metrics & v2–v6 repair provenance
│   │   └── RESPONSIBLE_AI.md       # Non-advisory boundary, DPDP/no-PII, safety categories
│   └── assets/
│       ├── benchmarks/             # Generated PNG comparison, multilingual & progression charts
│       └── visualize/              # Save Adaption Web UI Diagnosis & Visualize screenshots here
├── eval/
│   └── benchmark.py                # Base vs. BhashaPolicy deterministic & live benchmark runner
├── scripts/
│   ├── 00_check_env.py             # Verify ADAPTION_API_KEY, SDK version, & AutoScientist models
│   ├── 01_prepare_data.py          # Credit-gated Adaptive Data runner (invent/forge/adapt/combine/upload-raw)
│   ├── 02_run_autoscientist.py     # Recommend hyperparams, validate >=1,000 rows, train & download .tgz
│   ├── 03_release_hf_kaggle.py     # Unpack .tgz, render Model/Dataset Cards, publish to HF & Kaggle
│   ├── build_frozen_eval.py        # Generate 100-item contamination-free test.jsonl
│   ├── build_master_v2.py          # Merge Invent v2 + filtered Forge PDFs into 1,953-row master
│   ├── build_master_v3.py          # Drop questionless forge_pdf rows + add context-grounded pairs
│   ├── build_master_v4.py          # Canonicalize Act names & condense verbose prose
│   ├── build_master_v5.py          # Eliminate CPA/RBI aliases & harden compliance-bypass refusals
│   ├── build_master_v6.py          # Add 55 disjoint <statutory_context> anchors & JSON refusal fences
│   ├── clean_invent_v2.py          # Repair Visualize-caught schema drift into invent_v2_cleaned.jsonl
│   └── generate_charts.py          # Render high-DPI benchmark charts from benchmark_final.json
├── src/
│   └── bhashapolicy/
│       ├── __init__.py
│       ├── config.py               # Model IDs, 5 languages, Blueprint & Invent prompts, credit caps
│       ├── inference.py            # BhashaPolicyAssistant inference wrapper
│       └── scoring.py              # Citation normalizer, JSON schema parser, F1/parity & leakage checks
└── tests/
    ├── test_clean_v2.py            # Data cleaning & v2–v6 builder tests
    ├── test_eval_scoring.py        # Scoring, JSON parsing, leakage & test.jsonl validation
    ├── test_release_and_config.py  # Model/dataset card rendering, Kaggle metadata & tar safety tests
    └── test_scripts_safety.py      # Credit budget cap, upload leakage gate & row-minimum tests
```

---

## 2. Where Do I Find…?

| Question | File |
|---|---|
| What are the canonical feature, model, and risk IDs? | [docs/00-overview/PROJECT_BRIEF.md](docs/00-overview/PROJECT_BRIEF.md) |
| What is the Week 1–3 schedule and 1,250-credit budget? | [docs/00-overview/HACKATHON_PLAN.md](docs/00-overview/HACKATHON_PLAN.md) |
| What exact prompts go into Blueprint, Forge, and Invent? | [docs/04-ai/PROMPTS.md](docs/04-ai/PROMPTS.md) / [src/bhashapolicy/config.py](src/bhashapolicy/config.py) |
| How do I run an estimate-only dry run before spending credits? | [scripts/01_prepare_data.py](scripts/01_prepare_data.py) |
| Where do I save Visualize screenshots from `adaptionlabs.ai/app`? | [docs/assets/visualize/](docs/assets/visualize/) |
| How are Base vs. BhashaPolicy benchmarks scored? | [eval/benchmark.py](eval/benchmark.py) / [src/bhashapolicy/scoring.py](src/bhashapolicy/scoring.py) |
| How do I publish weights to Hugging Face and Kaggle? | [scripts/03_release_hf_kaggle.py](scripts/03_release_hf_kaggle.py) |

---

## 3. Reading Order
1. **Builder / AI Agent:** `PROJECT_BRIEF.md` → `HACKATHON_PLAN.md` → `ENVIRONMENT_SETUP.md` → `DATA_PIPELINE.md` → `PROMPTS.md`
2. **Judge / Reviewer:** `README.md` → `PROJECT_BRIEF.md` → `AI_EVALS.md` → `MODELS.md` → `PITCH.md`
