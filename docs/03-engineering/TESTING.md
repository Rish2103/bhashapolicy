# Testing & Quality Gates: BhashaPolicy

> Project: BhashaPolicy · Owner: Rishabh Shah · Status: Draft v0.1 · Last updated: 2026-11-25
> Related: [AI Evals](../04-ai/AI_EVALS.md) · [Environment Setup](ENVIRONMENT_SETUP.md)

---

## 1. Automated Test Layers

| Layer | Command | What It Verifies |
|---|---|---|
| **Unit Tests** | `python -m pytest -q` | Citation regex extraction, JSON schema parser, F1/Refusal/Parity scoring math, train/eval leakage detector, credit-estimate guardrails |
| **Syntax & Compile Check** | `python -m compileall -q src eval scripts tests` | Zero syntax errors across all Python modules |
| **SDK Environment Check** | `python scripts/00_check_env.py` | Valid `ADAPTION_API_KEY`, SDK version (`>=0.16.0`), available AutoScientist models |
| **Dry-Run Credit Gate** | `python scripts/01_prepare_data.py --estimate` | Prints exact credit estimate from Adaption without spending credits |

---

## 2. Contamination & Reproducibility Checks

- `tests/test_eval_scoring.py` includes a dedicated leakage check ensuring zero prompt/ID overlap between any training manifest and `data/eval_frozen/*.jsonl`.
- No real PII or API keys are committed (`.env` and `kaggle.json` are gitignored).
