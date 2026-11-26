# Environment Setup: BhashaPolicy

> Project: BhashaPolicy · Owner: Rishabh Shah · Status: Draft v0.1 · Last updated: 2026-11-25
> Related: [Testing](TESTING.md) · [Hackathon Plan](../00-overview/HACKATHON_PLAN.md)

---

## 1. Prerequisites

- Python **3.11+** (verified: `3.11.3` on workspace host)
- Git **2.40+**
- Adaption account signed up via HackCulture referral (`1,250` credits claimed)
- Hugging Face account + Write Access Token (`HF_TOKEN`)
- Kaggle account + API token (`KAGGLE_USERNAME`, `KAGGLE_KEY`)

---

## 2. Local Setup (Windows PowerShell)

> [!NOTE]
> If Windows Application Control blocks `pip.exe` directly, invoke `python -m pip` inside a virtual environment or system Python.

```powershell
# 1. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. Configure secrets
Copy-Item .env.example .env
# Edit .env and add ADAPTION_API_KEY, HF_TOKEN, HF_USERNAME, KAGGLE_USERNAME, KAGGLE_KEY

# 4. Verify environment, Adaption API connectivity, and unit tests
python scripts/00_check_env.py
python -m pytest -q
```

---

## 3. GPU / Inference Note

Training happens on **Adaption's cloud infrastructure** via `AutoScientist` (no local GPU required for training).
For running `eval/benchmark.py` locally on a 4B model (`Qwen/Qwen3.5-4B`), use either:
- Local NVIDIA GPU (≥ 10 GB VRAM in FP16/BF16, or 4-bit quantized), **OR**
- A free Kaggle / Google Colab T4 notebook executing our exact `eval/benchmark.py` script.
