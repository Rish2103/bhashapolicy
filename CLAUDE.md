# CLAUDE.md — AI Coding Agent Instructions

## Project Summary
**BhashaPolicy** is a `<10B` open-weight multilingual regulatory and civic assistant built for the **Adaption × HackCulture Adaptive Intelligence Challenge** (Nov 19 – Dec 21, 2026). It adapts `Qwen/Qwen3.5-4B` across English, Hindi, Tamil, Bengali, and Marathi using Adaption (`Adaptive Data` + `AutoScientist` + `Visualize`) and releases open weights to Hugging Face and Kaggle.

## Key Commands
```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python -m compileall -q src eval scripts tests
python scripts/00_check_env.py
python scripts/01_prepare_data.py --estimate
python eval/benchmark.py --gold data/eval_frozen/sample_test.jsonl --preds ...
```

## Architecture & Conventions
- `docs/00-overview/PROJECT_BRIEF.md` is the **single source of truth** for IDs (`F-xx`, `E-xx`, `API-xx`, `M-xx`, `R-xx`). Keep all docs and scripts aligned with it.
- `src/bhashapolicy/` holds config, prompts, deterministic scoring, and inference wrapper.
- `scripts/` holds numbered Adaption SDK + release scripts (`00_check_env.py` .. `03_release_hf_kaggle.py`).
- `data/eval_frozen/` holds strictly held-out test sets. **Never upload anything from `data/eval_frozen/` to Adaption training.**

## Do / Don't Rules
- **ALWAYS** run Adaptive Data calls with `estimate=True` first to protect the 1,250-credit budget.
- **NEVER** commit `.env`, API keys, `kaggle.json`, or large `.tgz` / `.safetensors` artifacts.
- **NEVER** use real citizen PII in training or test sets.
- **ALWAYS** run `python -m pytest -q` after changing `src/` or `eval/`.
